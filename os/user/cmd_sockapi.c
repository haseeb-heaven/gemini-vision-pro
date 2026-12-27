/* ReUnix project code; not part of original AT&T Unix. */
/*
 * Guest socket API validation over the real network stack: socket options,
 * receive timeouts, O_NONBLOCK, nonblocking connect/accept, poll and select,
 * and TCP half-close. Requires host endpoints provided by the test script.
 *
 * usage: sockapi <host-ip> <udp-echo-port> <tcp-echo-port>
 *                <tcp-halfclose-port> <local-ip> <accept-port>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <poll.h>
#include <sys/select.h>
#include <sys/time.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>

static int failures;

static void check(int cond, const char *what)
{
    if (cond) {
        printf("SOCKAPI_STEP_OK %s\n", what);
    } else {
        printf("SOCKAPI_STEP_FAIL %s errno=%d\n", what, errno);
        failures++;
    }
}

static int mkaddr(struct sockaddr_in *sa, const char *ip, int port)
{
    memset(sa, 0, sizeof(*sa));
    sa->sin_family = AF_INET;
    sa->sin_port = htons((unsigned short)port);
    sa->sin_addr.s_addr = inet_addr(ip);
    return sa->sin_addr.s_addr == (in_addr_t)-1 ? -1 : 0;
}

int main(int argc, char **argv)
{
    const char *host_ip;
    const char *local_ip;
    int udp_port;
    int tcp_port;
    int half_port;
    int accept_port;
    struct sockaddr_in udp_addr;
    struct sockaddr_in tcp_addr;
    struct sockaddr_in half_addr;
    struct sockaddr_in local_addr;
    struct sockaddr_in bind_addr;
    char buf[64];
    int fd;
    int r;
    int one = 1;
    int fl;

    if (argc < 7) {
        printf("usage: sockapi <host-ip> <udp-port> <tcp-port> <half-port> <local-ip> <accept-port>\n");
        return 1;
    }
    host_ip = argv[1];
    udp_port = atoi(argv[2]);
    tcp_port = atoi(argv[3]);
    half_port = atoi(argv[4]);
    local_ip = argv[5];
    accept_port = atoi(argv[6]);
    if (mkaddr(&udp_addr, host_ip, udp_port) < 0 ||
        mkaddr(&tcp_addr, host_ip, tcp_port) < 0 ||
        mkaddr(&half_addr, host_ip, half_port) < 0 ||
        mkaddr(&local_addr, local_ip, 0) < 0 ||
        mkaddr(&bind_addr, local_ip, accept_port) < 0) {
        printf("SOCKAPI_BAD_ARGS\n");
        return 1;
    }

    fd = socket(AF_INET, SOCK_DGRAM, 0);
    check(fd >= 0, "udp socket");
    if (fd < 0)
        return 1;
    check(setsockopt(fd, SOL_SOCKET, SO_BROADCAST, &one, sizeof(one)) == 0,
        "setsockopt SO_BROADCAST");
    check(setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)) == 0,
        "setsockopt SO_REUSEADDR");
    check(setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one)) == 0,
        "setsockopt SO_KEEPALIVE");
    errno = 0;
    check(setsockopt(fd, SOL_SOCKET, 0x7fff, &one, sizeof(one)) == -1 &&
        errno == ENOPROTOOPT, "unknown socket option rejected");
    local_addr.sin_port = 0;
    check(bind(fd, (const struct sockaddr *)&local_addr,
        sizeof(local_addr)) == 0, "udp bind");

    {
        struct timeval tv;
        tv.tv_sec = 0;
        tv.tv_usec = 300000;
        check(setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) == 0,
            "setsockopt SO_RCVTIMEO");
        errno = 0;
        r = (int)recvfrom(fd, buf, sizeof(buf), 0, NULL, NULL);
        check(r == -1 && errno == EAGAIN, "SO_RCVTIMEO recvfrom EAGAIN");
    }

    fl = fcntl(fd, F_GETFL, 0);
    check(fl >= 0 && fcntl(fd, F_SETFL, fl | O_NONBLOCK) == 0,
        "fcntl O_NONBLOCK set");
    fl = fcntl(fd, F_GETFL, 0);
    check(fl >= 0 && (fl & O_NONBLOCK) != 0, "fcntl F_GETFL reports O_NONBLOCK");
    errno = 0;
    r = (int)recvfrom(fd, buf, sizeof(buf), 0, NULL, NULL);
    check(r == -1 && errno == EAGAIN, "nonblocking recvfrom EAGAIN");

    check(sendto(fd, "PING", 4, 0, (const struct sockaddr *)&udp_addr,
        sizeof(udp_addr)) == 4, "udp sendto");
    {
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        r = poll(&pfd, 1, 3000);
        check(r == 1 && (pfd.revents & POLLIN) != 0, "poll POLLIN after udp reply");
    }
    memset(buf, 0, sizeof(buf));
    r = (int)recvfrom(fd, buf, sizeof(buf) - 1, 0, NULL, NULL);
    check(r == 4 && memcmp(buf, "PONG", 4) == 0, "udp recvfrom PONG");

    check(sendto(fd, "PING", 4, 0, (const struct sockaddr *)&udp_addr,
        sizeof(udp_addr)) == 4, "udp sendto for select");
    {
        fd_set rfds;
        struct timeval tv;
        FD_ZERO(&rfds);
        FD_SET(fd, &rfds);
        tv.tv_sec = 3;
        tv.tv_usec = 0;
        r = select(fd + 1, &rfds, NULL, NULL, &tv);
        check(r == 1 && FD_ISSET(fd, &rfds) != 0, "select readable");
    }
    memset(buf, 0, sizeof(buf));
    r = (int)recvfrom(fd, buf, sizeof(buf) - 1, 0, NULL, NULL);
    check(r == 4 && memcmp(buf, "PONG", 4) == 0, "select recvfrom PONG");

    {
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        r = poll(&pfd, 1, 200);
        check(r == 0, "poll timeout returns 0");
    }
    close(fd);

    fd = socket(AF_INET, SOCK_STREAM, 0);
    check(fd >= 0, "tcp socket");
    fl = fcntl(fd, F_GETFL, 0);
    check(fl >= 0 && fcntl(fd, F_SETFL, fl | O_NONBLOCK) == 0,
        "tcp fcntl O_NONBLOCK");
    errno = 0;
    r = connect(fd, (const struct sockaddr *)&tcp_addr, sizeof(tcp_addr));
    check(r == -1 && errno == EINPROGRESS, "nonblocking connect EINPROGRESS");
    {
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = POLLOUT;
        pfd.revents = 0;
        r = poll(&pfd, 1, 4000);
        check(r == 1 && (pfd.revents & POLLOUT) != 0,
            "poll POLLOUT after nonblocking connect");
    }
    check(send(fd, "PING", 4, 0) == 4, "tcp send");
    {
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        r = poll(&pfd, 1, 3000);
        check(r == 1 && (pfd.revents & POLLIN) != 0, "poll POLLIN for tcp reply");
    }
    memset(buf, 0, sizeof(buf));
    r = (int)recv(fd, buf, sizeof(buf) - 1, 0);
    check(r == 4 && memcmp(buf, "PONG", 4) == 0, "tcp recv PONG");
    close(fd);

    fd = socket(AF_INET, SOCK_STREAM, 0);
    check(fd >= 0, "half-close socket");
    check(connect(fd, (const struct sockaddr *)&half_addr,
        sizeof(half_addr)) == 0, "blocking connect half-close");
    check(send(fd, "HELLO", 5, 0) == 5, "half-close send");
    check(shutdown(fd, SHUT_WR) == 0, "shutdown SHUT_WR");
    memset(buf, 0, sizeof(buf));
    r = (int)recv(fd, buf, sizeof(buf) - 1, 0);
    check(r == 3 && memcmp(buf, "BYE", 3) == 0,
        "recv after half-close gets server BYE");
    close(fd);

    fd = socket(AF_INET, SOCK_STREAM, 0);
    check(fd >= 0, "listener socket");
    check(setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)) == 0,
        "listener SO_REUSEADDR");
    check(bind(fd, (const struct sockaddr *)&bind_addr,
        sizeof(bind_addr)) == 0, "listener bind");
    check(listen(fd, 4) == 0, "listener listen");
    fl = fcntl(fd, F_GETFL, 0);
    check(fl >= 0 && fcntl(fd, F_SETFL, fl | O_NONBLOCK) == 0,
        "listener O_NONBLOCK");
    errno = 0;
    r = accept(fd, NULL, NULL);
    check(r == -1 && errno == EAGAIN, "nonblocking accept EAGAIN");
    close(fd);

    if (failures != 0) {
        printf("SOCKAPI_FAILURES %d\n", failures);
        return 1;
    }
    printf("REUNIX_SOCKAPI_OK\n");
    return 0;
}
