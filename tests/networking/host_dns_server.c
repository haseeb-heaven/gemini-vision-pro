/* ReUnix project code; host-side DNS responder for QEMU user-net tests.
 * Not part of the OS implementation.
 *
 * usage: host_dns_server <port> <answer-ip> [truncate]
 * Binds 127.0.0.1:<port> on UDP and TCP, answers every A/IN query with
 * <answer-ip>. With "truncate", UDP replies set the TC bit and carry no
 * answers so clients must retry over TCP.
 */
#include <arpa/inet.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

static int skip_name(const unsigned char *msg, int len, int pos)
{
    int guard = 0;

    while (pos >= 0 && pos < len) {
        unsigned char c = msg[pos];

        if (c == 0)
            return pos + 1;
        if ((c & 0xc0) == 0xc0)
            return pos + 2 <= len ? pos + 2 : -1;
        if ((c & 0xc0) != 0 || c > 63)
            return -1;
        pos += 1 + c;
        if (++guard > 128)
            return -1;
    }
    return -1;
}

static int build_reply(const unsigned char *buf, int n,
    const unsigned char answer_ip[4], int truncate, unsigned char *reply,
    char *name, int namecap, int *qtype_out)
{
    int qend;
    int qtype;
    int npos = 0;
    int p;
    int rlen;

    if (n < 12)
        return -1;
    qend = skip_name(buf, n, 12);
    if (qend < 0 || qend + 4 > n)
        return -1;
    qtype = ((unsigned char)buf[qend] << 8) | (unsigned char)buf[qend + 1];
    p = 12;
    while (p < qend - 1) {
        unsigned char c = (unsigned char)buf[p++];

        if (c == 0)
            break;
        if (npos > 0 && npos < namecap - 1)
            name[npos++] = '.';
        while (c-- > 0 && p < qend - 1 && npos < namecap - 1)
            name[npos++] = (char)buf[p++];
    }
    name[npos] = '\0';
    *qtype_out = qtype;
    if (qtype != 1)
        return 0;
    memset(reply, 0, 512);
    memcpy(reply, buf, (size_t)qend + 4);
    reply[2] = (unsigned char)(0x81 | ((unsigned char)buf[2] & 0x01));
    reply[3] = 0x80;
    reply[4] = 0;
    if (truncate) {
        reply[5] = 0;
        reply[2] |= 0x02;
        reply[6] = 0;
        reply[7] = 0;
        return qend + 4;
    }
    reply[5] = 1;
    reply[6] = 0;
    reply[7] = 1;
    rlen = qend + 4;
    reply[rlen++] = 0xc0;
    reply[rlen++] = 0x0c;
    reply[rlen++] = 0;
    reply[rlen++] = 1;
    reply[rlen++] = 0;
    reply[rlen++] = 1;
    reply[rlen++] = 0;
    reply[rlen++] = 0;
    reply[rlen++] = 0;
    reply[rlen++] = 60;
    reply[rlen++] = 0;
    reply[rlen++] = 4;
    reply[rlen++] = answer_ip[0];
    reply[rlen++] = answer_ip[1];
    reply[rlen++] = answer_ip[2];
    reply[rlen++] = answer_ip[3];
    return rlen;
}

static int read_full(int fd, unsigned char *buf, int len)
{
    int got = 0;

    while (got < len) {
        int r = (int)read(fd, buf + got, (size_t)(len - got));

        if (r <= 0)
            return -1;
        got += r;
    }
    return got;
}

static int write_full(int fd, const unsigned char *buf, int len)
{
    int sent = 0;

    while (sent < len) {
        int r = (int)write(fd, buf + sent, (size_t)(len - sent));

        if (r <= 0)
            return -1;
        sent += r;
    }
    return sent;
}

static void serve_tcp(int lfd, const unsigned char answer_ip[4])
{
    for (;;) {
        struct sockaddr_in from;
        socklen_t flen = sizeof(from);
        int cfd = accept(lfd, (struct sockaddr *)&from, &flen);
        unsigned char hdr[2];
        unsigned char buf[512];
        unsigned char reply[512];
        char name[256];
        int qtype = 0;
        int qlen;
        int rlen;

        if (cfd < 0)
            continue;
        if (read_full(cfd, hdr, 2) != 2) {
            close(cfd);
            continue;
        }
        qlen = ((int)hdr[0] << 8) | hdr[1];
        if (qlen <= 0 || qlen > (int)sizeof(buf)) {
            close(cfd);
            continue;
        }
        if (read_full(cfd, buf, qlen) != qlen) {
            close(cfd);
            continue;
        }
        rlen = build_reply(buf, qlen, answer_ip, 0, reply, name,
            (int)sizeof(name), &qtype);
        if (rlen > 0) {
            hdr[0] = (unsigned char)((rlen >> 8) & 0xff);
            hdr[1] = (unsigned char)(rlen & 0xff);
            if (write_full(cfd, hdr, 2) == 2)
                write_full(cfd, reply, rlen);
        }
        printf("HOST_DNS_SERVER_TCP_QUERY name=%s type=%d\n", name, qtype);
        fflush(stdout);
        close(cfd);
    }
}

int main(int argc, char **argv)
{
    int port;
    int truncate = 0;
    unsigned char answer_ip[4];
    int ufd;
    int tfd;
    int one = 1;
    struct sockaddr_in sa;
    unsigned char buf[512];
    pid_t pid;

    if (argc < 3) {
        printf("usage: host_dns_server <port> <answer-ip> [truncate]\n");
        return 1;
    }
    port = atoi(argv[1]);
    if (inet_pton(AF_INET, argv[2], answer_ip) != 1) {
        printf("bad answer ip: %s\n", argv[2]);
        return 1;
    }
    if (argc > 3 && strcmp(argv[3], "truncate") == 0)
        truncate = 1;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons((unsigned short)port);
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);

    ufd = socket(AF_INET, SOCK_DGRAM, 0);
    if (ufd < 0) {
        perror("dns socket");
        return 1;
    }
    setsockopt(ufd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    if (bind(ufd, (struct sockaddr *)&sa, sizeof(sa)) < 0) {
        perror("dns bind");
        return 1;
    }
    tfd = socket(AF_INET, SOCK_STREAM, 0);
    if (tfd < 0) {
        perror("dns tcp socket");
        return 1;
    }
    setsockopt(tfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    if (bind(tfd, (struct sockaddr *)&sa, sizeof(sa)) < 0) {
        perror("dns tcp bind");
        return 1;
    }
    if (listen(tfd, 4) < 0) {
        perror("dns tcp listen");
        return 1;
    }
    printf("HOST_DNS_SERVER_READY port=%d answer=%s truncate=%d\n",
        port, argv[2], truncate);
    fflush(stdout);
    pid = fork();
    if (pid < 0) {
        perror("fork");
        return 1;
    }
    if (pid == 0) {
        close(ufd);
        serve_tcp(tfd, answer_ip);
        _exit(0);
    }
    close(tfd);
    for (;;) {
        struct sockaddr_in from;
        socklen_t flen = sizeof(from);
        unsigned char reply[512];
        char name[256];
        int qtype = 0;
        int n = (int)recvfrom(ufd, buf, sizeof(buf), 0,
            (struct sockaddr *)&from, &flen);
        int rlen;

        if (n < 12)
            continue;
        rlen = build_reply(buf, n, answer_ip, truncate, reply, name,
            (int)sizeof(name), &qtype);
        if (rlen <= 0)
            continue;
        printf("HOST_DNS_SERVER_QUERY name=%s type=%d truncate=%d\n",
            name, qtype, truncate);
        fflush(stdout);
        (void)sendto(ufd, reply, (size_t)rlen, 0,
            (struct sockaddr *)&from, flen);
    }
}
