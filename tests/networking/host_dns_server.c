/* ReUnix project code; host-side DNS responder for QEMU user-net tests.
 * Not part of the OS implementation.
 *
 * usage: host_dns_server <port> <answer-ip>
 * Binds 127.0.0.1:<port>, answers every A/IN query with <answer-ip>.
 */
#include <arpa/inet.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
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

int main(int argc, char **argv)
{
    int port;
    unsigned char answer_ip[4];
    int fd;
    struct sockaddr_in sa;
    char buf[512];

    if (argc < 3) {
        printf("usage: host_dns_server <port> <answer-ip>\n");
        return 1;
    }
    port = atoi(argv[1]);
    if (inet_pton(AF_INET, argv[2], answer_ip) != 1) {
        printf("bad answer ip: %s\n", argv[2]);
        return 1;
    }
    fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0) {
        perror("dns socket");
        return 1;
    }
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons((unsigned short)port);
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(fd, (struct sockaddr *)&sa, sizeof(sa)) < 0) {
        perror("dns bind");
        return 1;
    }
    printf("HOST_DNS_SERVER_READY port=%d answer=%s\n", port, argv[2]);
    fflush(stdout);
    for (;;) {
        struct sockaddr_in from;
        socklen_t flen = sizeof(from);
        unsigned char reply[512];
        int n = (int)recvfrom(fd, buf, sizeof(buf), 0,
            (struct sockaddr *)&from, &flen);
        int qend;
        int qtype;
        char name[256];
        int npos = 0;
        int p;
        int rlen;

        if (n < 12)
            continue;
        qend = skip_name((const unsigned char *)buf, n, 12);
        if (qend < 0 || qend + 4 > n)
            continue;
        qtype = ((unsigned char)buf[qend] << 8) | (unsigned char)buf[qend + 1];
        p = 12;
        while (p < qend - 1) {
            unsigned char c = (unsigned char)buf[p++];
            if (c == 0)
                break;
            if (npos > 0 && npos < (int)sizeof(name) - 1)
                name[npos++] = '.';
            while (c-- > 0 && p < qend - 1 && npos < (int)sizeof(name) - 1)
                name[npos++] = buf[p++];
        }
        name[npos] = '\0';
        printf("HOST_DNS_SERVER_QUERY name=%s type=%d\n", name, qtype);
        fflush(stdout);
        if (qtype != 1)
            continue;
        memset(reply, 0, sizeof(reply));
        memcpy(reply, buf, (size_t)qend + 4);
        reply[2] = (unsigned char)(0x81 | ((unsigned char)buf[2] & 0x01));
        reply[3] = 0x80;
        reply[4] = 0;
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
        (void)sendto(fd, reply, (size_t)rlen, 0,
            (struct sockaddr *)&from, flen);
    }
}
