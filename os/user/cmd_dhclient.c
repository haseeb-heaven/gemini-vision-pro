/* ReUnix project code; not part of original AT&T Unix. */
/*
 * /usr/bin/dhclient - minimal RFC 2131 DHCPv4 client over the ReUnix UDP
 * socket API. Broadcasts DISCOVER, accepts an OFFER, sends REQUEST, applies
 * the ACK lease through the kernel netconf socketcall, and writes
 * /etc/resolv.conf.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <unistd.h>
#include <poll.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include "v7_sys.h"

#define DHCP_MAGIC0 99
#define DHCP_MAGIC1 130
#define DHCP_MAGIC2 83
#define DHCP_MAGIC3 99

struct dhcp_offer {
    unsigned char yiaddr[4];
    unsigned char mask[4];
    unsigned char gw[4];
    unsigned char dns[4];
    unsigned char server[4];
    int have_mask;
    int have_gw;
    int have_dns;
    int have_server;
    int msg_type;
    unsigned int lease_sec;
    unsigned int t1_sec;
    unsigned int t2_sec;
    int have_lease;
    int have_t1;
    int have_t2;
};

static unsigned int make_xid(void)
{
    static unsigned int state = 0x6d2b79f5U;

    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static int netconf_op(int set, struct v7_netconf *c)
{
    struct v7_sock_req req;

    memset(&req, 0, sizeof(req));
    req.op = V7_SOCKOP_NETCONF;
    req.a0 = set;
    req.a1 = (int)sizeof(*c);
    req.buf = c;
    return v7_socketcall(&req);
}

static unsigned char *put_opt(unsigned char *p, unsigned char code,
    unsigned char len, const unsigned char *data)
{
    *p++ = code;
    *p++ = len;
    memcpy(p, data, len);
    return p + len;
}

static int build_msg(unsigned char *pkt, unsigned int xid,
    const unsigned char mac[6], unsigned char msg_type,
    const struct dhcp_offer *offer, const unsigned char *ciaddr)
{
    unsigned char params[4] = { 1, 3, 6, 51 };
    unsigned char tmp[4];
    unsigned char *p;

    memset(pkt, 0, 300);
    pkt[0] = 1;
    pkt[1] = 1;
    pkt[2] = 6;
    pkt[4] = (unsigned char)(xid >> 24);
    pkt[5] = (unsigned char)(xid >> 16);
    pkt[6] = (unsigned char)(xid >> 8);
    pkt[7] = (unsigned char)xid;
    if (ciaddr != NULL) {
        memcpy(pkt + 12, ciaddr, 4);
    } else {
        pkt[10] = 0x80;
        pkt[11] = 0x00;
    }
    memcpy(pkt + 28, mac, 6);
    pkt[236] = DHCP_MAGIC0;
    pkt[237] = DHCP_MAGIC1;
    pkt[238] = DHCP_MAGIC2;
    pkt[239] = DHCP_MAGIC3;
    p = pkt + 240;
    tmp[0] = msg_type;
    p = put_opt(p, 53, 1, tmp);
    p = put_opt(p, 55, 3, params);
    if (msg_type == 3 && offer != NULL && ciaddr == NULL) {
        p = put_opt(p, 50, 4, offer->yiaddr);
        if (offer->have_server)
            p = put_opt(p, 54, 4, offer->server);
    }
    *p++ = 255;
    return (int)(p - pkt);
}

static int parse_msg(const unsigned char *pkt, int len, unsigned int xid,
    struct dhcp_offer *out)
{
    int pos;
    int msg_type = 0;

    memset(out, 0, sizeof(*out));
    if (len < 240 || pkt[0] != 2)
        return -1;
    if ((((unsigned int)pkt[4] << 24) | ((unsigned int)pkt[5] << 16) |
        ((unsigned int)pkt[6] << 8) | (unsigned int)pkt[7]) != xid)
        return -1;
    if (pkt[236] != DHCP_MAGIC0 || pkt[237] != DHCP_MAGIC1 ||
        pkt[238] != DHCP_MAGIC2 || pkt[239] != DHCP_MAGIC3)
        return -1;
    memcpy(out->yiaddr, pkt + 16, 4);
    pos = 240;
    while (pos < len) {
        unsigned char code = pkt[pos++];
        unsigned char olen;
        const unsigned char *data;

        if (code == 0)
            continue;
        if (code == 255)
            break;
        if (pos >= len)
            break;
        olen = pkt[pos++];
        if (pos + olen > len)
            break;
        data = pkt + pos;
        if (code == 53 && olen >= 1)
            msg_type = data[0];
        else if (code == 1 && olen >= 4) {
            memcpy(out->mask, data, 4);
            out->have_mask = 1;
        } else if (code == 3 && olen >= 4) {
            memcpy(out->gw, data, 4);
            out->have_gw = 1;
        } else if (code == 6 && olen >= 4) {
            memcpy(out->dns, data, 4);
            out->have_dns = 1;
        } else if (code == 54 && olen >= 4) {
            memcpy(out->server, data, 4);
            out->have_server = 1;
        } else if (code == 51 && olen >= 4) {
            out->lease_sec = ((unsigned int)data[0] << 24) |
                ((unsigned int)data[1] << 16) |
                ((unsigned int)data[2] << 8) | (unsigned int)data[3];
            out->have_lease = 1;
        } else if (code == 58 && olen >= 4) {
            out->t1_sec = ((unsigned int)data[0] << 24) |
                ((unsigned int)data[1] << 16) |
                ((unsigned int)data[2] << 8) | (unsigned int)data[3];
            out->have_t1 = 1;
        } else if (code == 59 && olen >= 4) {
            out->t2_sec = ((unsigned int)data[0] << 24) |
                ((unsigned int)data[1] << 16) |
                ((unsigned int)data[2] << 8) | (unsigned int)data[3];
            out->have_t2 = 1;
        }
        pos += olen;
    }
    out->msg_type = msg_type;
    return msg_type > 0 ? 0 : -1;
}

static int send_pkt(int fd, const unsigned char *pkt, int len)
{
    struct sockaddr_in dst;

    memset(&dst, 0, sizeof(dst));
    dst.sin_family = AF_INET;
    dst.sin_port = htons(67);
    dst.sin_addr.s_addr = htonl(0xffffffffU);
    return sendto(fd, pkt, (size_t)len, 0, (const struct sockaddr *)&dst,
        sizeof(dst)) == len ? 0 : -1;
}

static int recv_reply(int fd, unsigned int xid, int want_type,
    struct dhcp_offer *out, int timeout_ms)
{
    int waited = 0;

    while (waited < timeout_ms) {
        struct pollfd pfd;
        unsigned char buf[512];
        int r;

        pfd.fd = fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        r = poll(&pfd, 1, 500);
        waited += 500;
        if (r <= 0 || !(pfd.revents & POLLIN))
            continue;
        r = (int)recvfrom(fd, buf, sizeof(buf), 0, NULL, NULL);
        if (r < 240)
            continue;
        if (parse_msg(buf, r, xid, out) < 0)
            continue;
        if (out->msg_type == want_type)
            return 0;
        if (out->msg_type == 6)
            return -1;
    }
    return -1;
}

static void fmt_ip(char *buf, int cap, const unsigned char ip[4])
{
    snprintf(buf, (size_t)cap, "%u.%u.%u.%u", ip[0], ip[1], ip[2], ip[3]);
}

static int send_pkt_to(int fd, const unsigned char *pkt, int len,
    const unsigned char ip[4])
{
    struct sockaddr_in dst;

    memset(&dst, 0, sizeof(dst));
    dst.sin_family = AF_INET;
    dst.sin_port = htons(67);
    dst.sin_addr.s_addr = htonl(((unsigned int)ip[0] << 24) |
        ((unsigned int)ip[1] << 16) | ((unsigned int)ip[2] << 8) |
        (unsigned int)ip[3]);
    return sendto(fd, pkt, (size_t)len, 0, (const struct sockaddr *)&dst,
        sizeof(dst)) == len ? 0 : -1;
}

static int renew_lease(const unsigned char mac[6], const unsigned char ip[4],
    const unsigned char server[4], struct dhcp_offer *out)
{
    struct sockaddr_in local;
    unsigned int xid;
    unsigned char pkt[300];
    int fd;
    int len;
    int attempt;

    fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0)
        return -1;
    memset(&local, 0, sizeof(local));
    local.sin_family = AF_INET;
    local.sin_port = htons(68);
    memcpy(&local.sin_addr, ip, 4);
    if (bind(fd, (const struct sockaddr *)&local, sizeof(local)) < 0) {
        close(fd);
        return -1;
    }
    for (attempt = 0; attempt < 2; attempt++) {
        xid = make_xid();
        len = build_msg(pkt, xid, mac, 3, NULL, ip);
        if (send_pkt_to(fd, pkt, len, server) < 0)
            continue;
        if (recv_reply(fd, xid, 5, out, 4000) == 0) {
            close(fd);
            return 0;
        }
    }
    close(fd);
    return -1;
}

int main(int argc, char **argv)
{
    struct v7_netconf conf;
    struct dhcp_offer offer;
    struct dhcp_offer ack;
    struct dhcp_offer rack;
    struct sockaddr_in local;
    unsigned int xid;
    unsigned char pkt[300];
    unsigned char server_ip[4];
    char a[20], m[20], g[20], d[20], s[20];
    int fd;
    int len;
    int one = 1;
    int attempt;
    int renew = 0;
    int i;

    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--renew") == 0 || strcmp(argv[i], "-r") == 0)
            renew = 1;
    }
    memset(&conf, 0, sizeof(conf));
    if (netconf_op(0, &conf) < 0) {
        printf("DHCP_FAIL netconf read errno=%d\n", v7_errno);
        return 1;
    }
    if (conf.mac[0] == 0 && conf.mac[1] == 0 && conf.mac[2] == 0 &&
        conf.mac[3] == 0 && conf.mac[4] == 0 && conf.mac[5] == 0) {
        printf("DHCP_FAIL no MAC available\n");
        return 1;
    }
    fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0) {
        printf("DHCP_FAIL socket errno=%d\n", errno);
        return 1;
    }
    (void)setsockopt(fd, SOL_SOCKET, SO_BROADCAST, &one, sizeof(one));
    memset(&local, 0, sizeof(local));
    local.sin_family = AF_INET;
    local.sin_port = htons(68);
    memcpy(&local.sin_addr, conf.ip, 4);
    if (bind(fd, (const struct sockaddr *)&local, sizeof(local)) < 0) {
        printf("DHCP_FAIL bind errno=%d\n", errno);
        close(fd);
        return 1;
    }
    xid = make_xid();
    for (attempt = 0; attempt < 2; attempt++) {
        len = build_msg(pkt, xid, conf.mac, 1, NULL, NULL);
        if (send_pkt(fd, pkt, len) < 0) {
            printf("DHCP_FAIL send discover errno=%d\n", errno);
            close(fd);
            return 1;
        }
        if (recv_reply(fd, xid, 2, &offer, 4000) == 0)
            break;
        xid = make_xid();
    }
    if (attempt >= 2) {
        printf("DHCP_FAIL no offer\n");
        close(fd);
        return 1;
    }
    len = build_msg(pkt, xid, conf.mac, 3, &offer, NULL);
    if (send_pkt(fd, pkt, len) < 0) {
        printf("DHCP_FAIL send request errno=%d\n", errno);
        close(fd);
        return 1;
    }
    if (recv_reply(fd, xid, 5, &ack, 4000) < 0) {
        printf("DHCP_FAIL no ack\n");
        close(fd);
        return 1;
    }
    close(fd);

    memcpy(conf.ip, ack.yiaddr, 4);
    if (ack.have_mask)
        memcpy(conf.mask, ack.mask, 4);
    else {
        conf.mask[0] = 255;
        conf.mask[1] = 255;
        conf.mask[2] = 255;
        conf.mask[3] = 0;
    }
    if (ack.have_gw)
        memcpy(conf.gw, ack.gw, 4);
    else if (offer.have_gw)
        memcpy(conf.gw, offer.gw, 4);
    else {
        conf.gw[0] = conf.ip[0];
        conf.gw[1] = conf.ip[1];
        conf.gw[2] = conf.ip[2];
        conf.gw[3] = 1;
    }
    if (netconf_op(1, &conf) < 0) {
        printf("DHCP_FAIL netconf set errno=%d\n", v7_errno);
        return 1;
    }
    if (ack.have_dns) {
        FILE *f = fopen("/etc/resolv.conf", "w");

        fmt_ip(d, (int)sizeof(d), ack.dns);
        if (f != NULL) {
            fprintf(f, "nameserver %s\n", d);
            fclose(f);
        }
    } else {
        d[0] = '?';
        d[1] = '\0';
    }
    fmt_ip(a, (int)sizeof(a), conf.ip);
    fmt_ip(m, (int)sizeof(m), conf.mask);
    fmt_ip(g, (int)sizeof(g), conf.gw);
    if (ack.have_server)
        fmt_ip(s, (int)sizeof(s), ack.server);
    else if (offer.have_server)
        fmt_ip(s, (int)sizeof(s), offer.server);
    else {
        s[0] = '?';
        s[1] = '\0';
    }
    printf("DHCP_LEASE address=%s netmask=%s gateway=%s dns=%s server=%s lease=%u\n",
        a, m, g, d, s, ack.have_lease ? ack.lease_sec : 0U);
    printf("REUNIX_DHCP_OK\n");
    if (renew) {
        if (ack.have_server)
            memcpy(server_ip, ack.server, 4);
        else if (offer.have_server)
            memcpy(server_ip, offer.server, 4);
        else
            memcpy(server_ip, conf.gw, 4);
        if (renew_lease(conf.mac, conf.ip, server_ip, &rack) < 0) {
            printf("DHCP_FAIL renew\n");
            return 1;
        }
        if (rack.yiaddr[0] || rack.yiaddr[1] || rack.yiaddr[2] ||
            rack.yiaddr[3])
            memcpy(conf.ip, rack.yiaddr, 4);
        if (rack.have_mask)
            memcpy(conf.mask, rack.mask, 4);
        if (rack.have_gw)
            memcpy(conf.gw, rack.gw, 4);
        if (netconf_op(1, &conf) < 0) {
            printf("DHCP_FAIL renew netconf errno=%d\n", v7_errno);
            return 1;
        }
        fmt_ip(a, (int)sizeof(a), conf.ip);
        fmt_ip(m, (int)sizeof(m), conf.mask);
        fmt_ip(g, (int)sizeof(g), conf.gw);
        printf("DHCP_RENEW address=%s netmask=%s gateway=%s lease=%u\n",
            a, m, g, rack.have_lease ? rack.lease_sec : 0U);
        printf("REUNIX_DHCP_RENEW_OK\n");
    }
    return 0;
}
