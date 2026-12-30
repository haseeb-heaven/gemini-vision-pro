/* ReUnix project code; host-side test helper for QEMU user-net tests.
 * Not part of the OS implementation. */
#include <arpa/inet.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

static int serve_tcp(int port)
{
    int sfd, cfd, n;
    struct sockaddr_in sa;
    char buf[64];

    sfd = socket(AF_INET, SOCK_STREAM, 0);
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons((unsigned short)port);
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    {
        int one = 1;
        setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    }
    if (bind(sfd, (struct sockaddr *)&sa, sizeof(sa)) < 0 ||
        listen(sfd, 1) < 0) {
        perror("tcp server bind/listen");
        return 1;
    }
    printf("HOST_TCP_SERVER_READY %d\n", port);
    fflush(stdout);
    cfd = accept(sfd, NULL, NULL);
    if (cfd < 0)
        return 1;
    n = (int)recv(cfd, buf, sizeof(buf) - 1, 0);
    if (n <= 0) {
        printf("HOST_TCP_SERVER_BAD recv=%d\n", n);
        return 1;
    }
    buf[n] = '\0';
    printf("HOST_TCP_SERVER_GOT '%s'\n", buf);
    if (send(cfd, "PONG", 4, 0) != 4)
        return 1;
    close(cfd);
    close(sfd);
    printf("HOST_TCP_SERVER_OK\n");
    return 0;
}

static int serve_udp(int port)
{
    int fd, n;
    struct sockaddr_in sa, from;
    socklen_t flen = sizeof(from);
    char buf[64];

    fd = socket(AF_INET, SOCK_DGRAM, 0);
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons((unsigned short)port);
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(fd, (struct sockaddr *)&sa, sizeof(sa)) < 0) {
        perror("udp bind");
        return 1;
    }
    printf("HOST_UDP_SERVER_READY %d\n", port);
    fflush(stdout);
    n = (int)recvfrom(fd, buf, sizeof(buf) - 1, 0, (struct sockaddr *)&from, &flen);
    if (n <= 0) {
        printf("HOST_UDP_SERVER_BAD recv=%d\n", n);
        return 1;
    }
    buf[n] = '\0';
    printf("HOST_UDP_SERVER_GOT '%s'\n", buf);
    if (sendto(fd, "PONG", 4, 0, (struct sockaddr *)&from, flen) != 4)
        return 1;
    close(fd);
    printf("HOST_UDP_SERVER_OK\n");
    return 0;
}

static int serve_udp_echo(int port)
{
    int fd;
    struct sockaddr_in sa;

    fd = socket(AF_INET, SOCK_DGRAM, 0);
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons((unsigned short)port);
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(fd, (struct sockaddr *)&sa, sizeof(sa)) < 0) {
        perror("udp echo bind");
        return 1;
    }
    printf("HOST_UDP_ECHO_READY %d\n", port);
    fflush(stdout);
    for (;;) {
        struct sockaddr_in from;
        socklen_t flen = sizeof(from);
        char buf[64];
        int n = (int)recvfrom(fd, buf, sizeof(buf) - 1, 0,
            (struct sockaddr *)&from, &flen);

        if (n <= 0)
            continue;
        buf[n] = '\0';
        printf("HOST_UDP_ECHO_GOT '%s'\n", buf);
        fflush(stdout);
        (void)sendto(fd, "PONG", 4, 0, (struct sockaddr *)&from, flen);
    }
}

static int serve_tcp_echo(int port)
{
    int sfd, cfd, n;
    struct sockaddr_in sa;
    char buf[64];

    sfd = socket(AF_INET, SOCK_STREAM, 0);
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons((unsigned short)port);
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    {
        int one = 1;
        setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    }
    if (bind(sfd, (struct sockaddr *)&sa, sizeof(sa)) < 0 ||
        listen(sfd, 4) < 0) {
        perror("tcp echo bind/listen");
        return 1;
    }
    printf("HOST_TCP_ECHO_READY %d\n", port);
    fflush(stdout);
    for (;;) {
        cfd = accept(sfd, NULL, NULL);
        if (cfd < 0)
            break;
        n = (int)recv(cfd, buf, sizeof(buf) - 1, 0);
        if (n > 0) {
            buf[n] = '\0';
            printf("HOST_TCP_ECHO_GOT '%s'\n", buf);
            fflush(stdout);
            (void)send(cfd, "PONG", 4, 0);
        }
        close(cfd);
    }
    close(sfd);
    printf("HOST_TCP_ECHO_OK\n");
    return 0;
}

static int serve_tcp_halfclose(int port)
{
    int sfd, cfd, n;
    struct sockaddr_in sa;
    char buf[64];

    sfd = socket(AF_INET, SOCK_STREAM, 0);
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons((unsigned short)port);
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    {
        int one = 1;
        setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    }
    if (bind(sfd, (struct sockaddr *)&sa, sizeof(sa)) < 0 ||
        listen(sfd, 1) < 0) {
        perror("halfclose bind/listen");
        return 1;
    }
    printf("HOST_TCP_HALFCLOSE_READY %d\n", port);
    fflush(stdout);
    cfd = accept(sfd, NULL, NULL);
    if (cfd < 0)
        return 1;
    for (;;) {
        n = (int)recv(cfd, buf, sizeof(buf), 0);
        if (n <= 0)
            break;
    }
    if (send(cfd, "BYE", 3, 0) != 3)
        return 1;
    close(cfd);
    close(sfd);
    printf("HOST_TCP_HALFCLOSE_OK\n");
    return 0;
}

static int serve_tcp_stall(int port)
{
    int sfd, cfd;
    struct sockaddr_in sa;
    int one = 1;
    int small = 4096;

    sfd = socket(AF_INET, SOCK_STREAM, 0);
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons((unsigned short)port);
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    setsockopt(sfd, SOL_SOCKET, SO_RCVBUF, &small, sizeof(small));
    if (bind(sfd, (struct sockaddr *)&sa, sizeof(sa)) < 0 ||
        listen(sfd, 1) < 0) {
        perror("tcp stall bind/listen");
        return 1;
    }
    printf("HOST_TCP_STALL_READY %d\n", port);
    fflush(stdout);
    cfd = accept(sfd, NULL, NULL);
    if (cfd < 0)
        return 1;
    sleep(10);
    close(cfd);
    close(sfd);
    printf("HOST_TCP_STALL_OK\n");
    return 0;
}

static int client_tcp(int port)
{
    int fd, n;
    struct sockaddr_in sa;
    char buf[64];

    fd = socket(AF_INET, SOCK_STREAM, 0);
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons((unsigned short)port);
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, (struct sockaddr *)&sa, sizeof(sa)) < 0) {
        perror("tcp client connect");
        return 1;
    }
    if (send(fd, "PING", 4, 0) != 4)
        return 1;
    n = (int)recv(fd, buf, sizeof(buf) - 1, 0);
    if (n <= 0)
        return 1;
    buf[n] = '\0';
    printf("HOST_TCP_CLIENT_GOT '%s'\n", buf);
    close(fd);
    if (strcmp(buf, "PONG") != 0)
        return 1;
    printf("HOST_TCP_CLIENT_OK\n");
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        printf("usage: host_endpoint tcp-server|udp-server|tcp-client|udp-echo-server|tcp-echo-server|tcp-halfclose-server <port>\n");
        return 1;
    }
    if (strcmp(argv[1], "tcp-server") == 0)
        return serve_tcp(atoi(argv[2]));
    if (strcmp(argv[1], "udp-server") == 0)
        return serve_udp(atoi(argv[2]));
    if (strcmp(argv[1], "tcp-client") == 0)
        return client_tcp(atoi(argv[2]));
    if (strcmp(argv[1], "udp-echo-server") == 0)
        return serve_udp_echo(atoi(argv[2]));
    if (strcmp(argv[1], "tcp-echo-server") == 0)
        return serve_tcp_echo(atoi(argv[2]));
    if (strcmp(argv[1], "tcp-halfclose-server") == 0)
        return serve_tcp_halfclose(atoi(argv[2]));
    if (strcmp(argv[1], "tcp-stall-server") == 0)
        return serve_tcp_stall(atoi(argv[2]));
    return 1;
}
