/* ReUnix project code; not part of original AT&T Unix. */
/*
 * /usr/bin/nslookup - resolve an IPv4 host name through /etc/hosts and the
 * kernel-backed DNS client. Prints the resolved address for scripting.
 */
#include <stdio.h>
#include <string.h>
#include <netdb.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>

int main(int argc, char **argv)
{
    struct addrinfo hints;
    struct addrinfo *res = NULL;
    struct sockaddr_in *sin;
    unsigned int a;
    int r;

    if (argc < 2) {
        printf("usage: nslookup <hostname>\n");
        return 1;
    }
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    r = getaddrinfo(argv[1], NULL, &hints, &res);
    if (r != 0 || res == NULL) {
        printf("NSLOOKUP_FAIL name=%s error=%s\n", argv[1], gai_strerror(r));
        return 1;
    }
    sin = (struct sockaddr_in *)res->ai_addr;
    a = ntohl(sin->sin_addr.s_addr);
    printf("NSLOOKUP_OK name=%s address=%u.%u.%u.%u\n", argv[1],
        (a >> 24) & 0xffU, (a >> 16) & 0xffU, (a >> 8) & 0xffU, a & 0xffU);
    freeaddrinfo(res);
    return 0;
}
