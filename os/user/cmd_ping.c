/* ReUnix project code; not part of original Research Unix V7. */
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#include <string.h>
#include <poll.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netdb.h>
#include <sys/socket.h>
#include <unistd.h>

static unsigned short csum(const unsigned char *p, int len)
{
    unsigned int sum = 0;
    int i;

    for (i = 0; i + 1 < len; i += 2)
        sum += (unsigned int)((p[i] << 8) | p[i + 1]);
    if (i < len)
        sum += (unsigned int)(p[i] << 8);
    while (sum >> 16)
        sum = (sum & 0xffff) + (sum >> 16);
    return (unsigned short)~sum;
}

int main(int argc, char **argv)
{
    struct sockaddr_in sa;
    struct sockaddr_in from;
    socklen_t flen;
    unsigned char pkt[64];
    unsigned char reply[128];
    int fd;
    int count = 1;
    int seq;
    int sent = 0, recvd = 0;

    if (argc < 2) {
        printf("usage: ping <ip> [count]\n");
        return 1;
    }
    if (argc >= 3)
        count = atoi(argv[2]);
    fd = socket(AF_INET, SOCK_RAW, IPPROTO_ICMP);
    if (fd < 0) {
        printf("ping: socket failed (%d)\n", errno);
        return 1;
    }
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    if (inet_addr(argv[1]) != (in_addr_t)-1) {
        sa.sin_addr.s_addr = inet_addr(argv[1]);
    } else {
        struct addrinfo hints;
        struct addrinfo *res = NULL;

        memset(&hints, 0, sizeof(hints));
        hints.ai_family = AF_INET;
        if (getaddrinfo(argv[1], NULL, &hints, &res) != 0 || res == NULL) {
            printf("ping: cannot resolve %s\n", argv[1]);
            return 1;
        }
        memcpy(&sa.sin_addr,
            &((struct sockaddr_in *)res->ai_addr)->sin_addr,
            sizeof(sa.sin_addr));
        freeaddrinfo(res);
    }
    for (seq = 1; seq <= count; seq++) {
        struct pollfd pfd;
        int n;

        memset(pkt, 0, sizeof(pkt));
        pkt[0] = 8;
        pkt[1] = 0;
        pkt[4] = 0x12;
        pkt[5] = 0x34;
        pkt[6] = (unsigned char)(seq >> 8);
        pkt[7] = (unsigned char)(seq & 0xff);
        memcpy(pkt + 8, "reunix-ping", 11);
        {
            unsigned short c = csum(pkt, 19);
            pkt[2] = (unsigned char)(c >> 8);
            pkt[3] = (unsigned char)(c & 0xff);
        }
        if (sendto(fd, pkt, 19, 0, (const struct sockaddr *)&sa, sizeof(sa)) < 0) {
            printf("ping: sendto failed (%d)\n", errno);
            close(fd);
            return 1;
        }
        sent++;
        pfd.fd = fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        if (poll(&pfd, 1, 4000) <= 0 || !(pfd.revents & POLLIN)) {
            printf("ping: timeout seq=%d\n", seq);
            continue;
        }
        flen = sizeof(from);
        n = recvfrom(fd, reply, sizeof(reply), 0, (struct sockaddr *)&from, &flen);
        if (n >= 8 && reply[0] == 0) {
            unsigned int a = ntohl(from.sin_addr.s_addr);
            printf("%d bytes from %u.%u.%u.%u: icmp_seq=%d\n", n,
                (a >> 24) & 0xff, (a >> 16) & 0xff, (a >> 8) & 0xff, a & 0xff,
                (reply[6] << 8) | reply[7]);
            recvd++;
        } else {
            printf("ping: unexpected reply n=%d type=%d\n", n, n > 0 ? reply[0] : -1);
        }
    }
    close(fd);
    printf("%d packets transmitted, %d received\n", sent, recvd);
    if (recvd > 0) {
        printf("REUNIX_PING_OK\n");
        return 0;
    }
    return 1;
}
