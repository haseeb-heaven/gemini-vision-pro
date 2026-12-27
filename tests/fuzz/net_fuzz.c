/* ReUnix project code; not part of original Research Unix V7.
 * Host-side deterministic argument/input fuzzer for the portable network stack
 * (net_core.c, net_tcp.c) from issue #574. Build with ASan/UBSan; run under
 * CTest as `fuzz-net-stack`. */

#include "net_proto.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FUZZ_ITERATIONS 60000U

static uint32_t rng_state = 0x57464f4fU;

static uint32_t rng_next(void)
{
    uint32_t x = rng_state;

    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}

static int rng_range(int n)
{
    return (int)(rng_next() % (uint32_t)n);
}

struct tx_ctx {
    unsigned long frames;
    unsigned long bad_len;
    int max_len;
};

static int tx_send(void *ctx, const net_u8 *frame, int len)
{
    struct tx_ctx *t = (struct tx_ctx *)ctx;

    if (len < 14 || len > NET_FRAME_MAX)
        t->bad_len++;
    if (len > t->max_len)
        t->max_len = len;
    t->frames++;
    (void)frame;
    return len;
}

static void put_eth(net_u8 *f, net_u16 type)
{
    static const net_u8 dst[6] = { 0xff, 0xff, 0xff, 0xff, 0xff, 0xff };
    static const net_u8 src[6] = { 0x52, 0x54, 0x00, 0x12, 0x34, 0x56 };
    int i;

    for (i = 0; i < 6; i++) {
        f[i] = dst[i];
        f[6 + i] = src[i];
    }
    net_put16(f + 12, type);
}

static int build_ipv4(net_u8 *f, net_u8 proto, int payload_len, int options_len,
    int bad_csum)
{
    net_u8 *ip = f + 14;
    int ihl = 20 + options_len;
    int total = ihl + payload_len;
    int i;

    put_eth(f, NET_ETH_IPV4);
    memset(ip, (int)(rng_next() & 0xff), (size_t)total);
    ip[0] = (net_u8)(0x40 | (ihl / 4));
    ip[1] = (net_u8)rng_next();
    net_put16(ip + 2, (net_u16)total);
    net_put16(ip + 4, (net_u16)rng_next());
    ip[6] = 0;
    ip[7] = 0;
    ip[8] = 64;
    ip[9] = proto;
    net_put16(ip + 10, 0);
    ip[12] = 10;
    ip[13] = 0;
    ip[14] = 2;
    ip[15] = (net_u8)(2 + rng_range(3));
    ip[16] = 10;
    ip[17] = 0;
    ip[18] = 2;
    ip[19] = (net_u8)(rng_range(3) == 0 ? 255 : 15);
    if (options_len > 0) {
        for (i = 0; i < options_len; i++)
            ip[20 + i] = (net_u8)rng_next();
    }
    net_put16(ip + 10, net_csum(ip, ihl));
    if (bad_csum) {
        ip[10] = (net_u8)(ip[10] ^ 0x55U);
        if (rng_range(4) != 0)
            net_put16(ip + 10, net_csum(ip, ihl));
    }
    return 14 + total;
}

static int build_arp(net_u8 *f)
{
    net_u8 *arp = f + 14;
    int len = 28 + rng_range(20);
    int i;

    put_eth(f, NET_ETH_ARP);
    for (i = 0; i < len; i++)
        arp[i] = (net_u8)rng_next();
    if (rng_range(2) != 0) {
        net_put16(arp, 1);
        net_put16(arp + 2, NET_ETH_IPV4);
        arp[4] = 6;
        arp[5] = 4;
        net_put16(arp + 6, (net_u16)(1 + rng_range(2)));
        arp[14] = 10;
        arp[15] = 0;
        arp[16] = 2;
        arp[17] = (net_u8)(2 + rng_range(3));
        arp[24] = 10;
        arp[25] = 0;
        arp[26] = 2;
        arp[27] = (net_u8)(rng_range(3) == 0 ? 255 : 15);
    }
    return 14 + len;
}

static int build_udp(net_u8 *f)
{
    int plen = rng_range(600);
    int len = build_ipv4(f, NET_IPPROTO_UDP, 8 + plen, 0, rng_range(5) == 0);
    net_u8 *udp = f + 34;
    static const unsigned short ports[] = { 1234, 40000, 0, 53, 65535 };
    net_u16 ulen = (net_u16)(8 + plen);
    int i;

    for (i = 0; i < plen; i++)
        udp[8 + i] = (net_u8)rng_next();
    net_put16(udp, ports[rng_range(5)]);
    net_put16(udp + 2, ports[rng_range(5)]);
    if (rng_range(4) != 0)
        net_put16(udp + 4, ulen);
    else
        net_put16(udp + 4, (net_u16)rng_next());
    net_put16(udp + 6, 0);
    if (rng_range(3) != 0) {
        net_u8 ph[12];
        net_u16 s;

        memcpy(ph, f + 26, 4);
        memcpy(ph + 4, f + 30, 4);
        ph[8] = 0;
        ph[9] = NET_IPPROTO_UDP;
        net_put16(ph + 10, (net_u16)(8 + plen));
        s = net_csum_add(0, ph, 12);
        s = net_csum_add(s, udp, 8 + plen);
        s = net_csum_finish(s);
        if (s == 0)
            s = 0xffff;
        net_put16(udp + 6, s);
    }
    return len;
}

static int build_icmp(net_u8 *f)
{
    int plen = 8 + rng_range(200);
    int len = build_ipv4(f, NET_IPPROTO_ICMP, plen, 0, rng_range(5) == 0);
    net_u8 *icmp = f + 34;
    int i;

    for (i = 0; i < plen; i++)
        icmp[i] = (net_u8)rng_next();
    if (rng_range(3) != 0) {
        icmp[0] = (net_u8)(rng_range(2) ? 8 : 0);
        icmp[1] = 0;
        net_put16(icmp + 2, 0);
        net_put16(icmp + 2, net_csum(icmp, plen));
    }
    return len;
}

static void put_tcp_csum(net_u8 *f, net_u8 *tcp, int seglen)
{
    net_u8 ph[12];
    net_u16 s;

    memcpy(ph, f + 26, 4);
    memcpy(ph + 4, f + 30, 4);
    ph[8] = 0;
    ph[9] = NET_IPPROTO_TCP;
    net_put16(ph + 10, (net_u16)seglen);
    net_put16(tcp + 16, 0);
    s = net_csum_add(0, ph, 12);
    s = net_csum_add(s, tcp, seglen);
    s = net_csum_finish(s);
    net_put16(tcp + 16, s);
}

static int build_tcp(net_u8 *f, net_u16 sport, net_u16 dport, net_u32 seq,
    net_u32 ack, net_u8 flags, const net_u8 *data, int dlen, int options)
{
    int hlen = 20 + options;
    int len = build_ipv4(f, NET_IPPROTO_TCP, hlen + dlen, 0, 0);
    net_u8 *tcp = f + 34;
    static const net_u8 optbytes[40] = {
        2, 4, 5, 0xb4, 1, 1, 1, 8, 10, 0, 0, 0, 1, 0, 0, 0, 0,
        4, 2, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1
    };
    int i;

    for (i = 0; i < hlen + dlen; i++)
        tcp[i] = (net_u8)rng_next();
    if (hlen > 20) {
        for (i = 0; i < options && i < 40; i++)
            tcp[20 + i] = optbytes[i];
    }
    net_put16(tcp, sport);
    net_put16(tcp + 2, dport);
    net_put32(tcp + 4, seq);
    net_put32(tcp + 8, ack);
    tcp[12] = (net_u8)((hlen / 4) << 4);
    tcp[13] = flags;
    net_put16(tcp + 14, (net_u16)(rng_next() & 0xffffU));
    if (dlen > 0)
        memcpy(tcp + hlen, data, (size_t)dlen);
    if (rng_range(8) != 0)
        put_tcp_csum(f, tcp, hlen + dlen);
    return len;
}

static int build_tcp_fixed(net_u8 *f, net_u8 src_last, net_u8 dst_last,
    net_u16 sport, net_u16 dport, net_u32 seq, net_u32 ack, net_u8 flags)
{
    int len = build_tcp(f, sport, dport, seq, ack, flags, NULL, 0, 0);
    net_u8 *ip = f + 14;
    net_u8 *tcp = f + 34;

    ip[15] = src_last;
    ip[19] = dst_last;
    net_put16(ip + 10, 0);
    net_put16(ip + 10, net_csum(ip, 20));
    put_tcp_csum(f, tcp, 20);
    return len;
}

static int test_tcp_accept_backlog(void)
{
    struct net_stack *st;
    net_u8 frame[NET_FRAME_MAX];
    int i;
    int in_use = 0;
    int listener;
    int len;

    st = (struct net_stack *)calloc(1, sizeof(*st));
    if (st == NULL)
        return 1;
    net_stack_init(st, NULL);
    net_set_addr(st, (const net_u8 *)"\x0a\x00\x02\x0f",
        (const net_u8 *)"\xff\xff\xff\x00",
        (const net_u8 *)"\x0a\x00\x02\x02");
    listener = net_tcp_alloc(st);
    if (listener < 0) {
        free(st);
        return 1;
    }
    (void)net_tcp_bind(st, listener, st->ip, 8080);
    (void)net_tcp_listen(st, listener);

    /* Flood the listener with distinct SYNs beyond its 4-slot backlog. */
    for (i = 0; i < 12; i++) {
        len = build_tcp_fixed(frame, 2, 15, (net_u16)(3000 + i), 8080,
            (net_u32)(1000 + i), 0, 0x02);
        (void)net_stack_input(st, frame, len, 100U + (net_u32)i);
    }
    for (i = 0; i < NET_TCP_PCBS; i++)
        if (st->tcp[i].in_use)
            in_use++;
    if (st->tcp[listener].accept_count != 4) {
        fprintf(stderr, "net_fuzz: backlog accepted %d syns, expected 4\n",
            st->tcp[listener].accept_count);
        free(st);
        return 1;
    }
    /* One listener plus at most four queued children; no orphaned PCBs. */
    if (in_use > 5) {
        fprintf(stderr, "net_fuzz: listener leaked pcb slots: in_use=%d\n",
            in_use);
        free(st);
        return 1;
    }
    for (i = 0; i < 4; i++) {
        int c = net_tcp_accept(st, listener);

        if (c >= 0)
            (void)net_tcp_close(st, c, 1000U);
    }
    free(st);
    return 0;
}

static net_u32 tcp_ack_for(const struct net_stack *st, int idx)
{
    if (idx < 0 || idx >= NET_TCP_PCBS)
        return 0;
    return st->tcp[idx].snd_nxt;
}

static void check_stack(const struct net_stack *st)
{
    int i;

    for (i = 0; i < NET_TCP_PCBS; i++) {
        const struct net_tcp_pcb *p = &st->tcp[i];

        if (p->rx_len > NET_TCP_RCVWND || p->rx_len > NET_TCP_RXBUF ||
            p->rx_head >= NET_TCP_RXBUF || p->rx_tail >= NET_TCP_RXBUF ||
            p->snd_len > NET_TCP_SNDBUF || p->accept_count > 4 ||
            p->accept_count < 0 || p->rx_len < 0 || p->snd_len < 0) {
            fprintf(stderr, "net_fuzz: tcp pcb invariant broken at %d\n", i);
            abort();
        }
    }
    for (i = 0; i < NET_UDP_PCBS; i++) {
        const struct net_udp_pcb *u = &st->udp[i];

        if (u->qcount < 0 || u->qcount > NET_UDP_QLEN ||
            u->qhead < 0 || u->qhead >= NET_UDP_QLEN) {
            fprintf(stderr, "net_fuzz: udp pcb invariant broken at %d\n", i);
            abort();
        }
    }
    for (i = 0; i < NET_RAW_PCBS; i++) {
        const struct net_raw_pcb *r = &st->raw[i];

        if (r->qcount < 0 || r->qcount > NET_RAW_QLEN ||
            r->qhead < 0 || r->qhead >= NET_RAW_QLEN) {
            fprintf(stderr, "net_fuzz: raw pcb invariant broken at %d\n", i);
            abort();
        }
    }
}

int main(void)
{
    struct net_stack *st;
    struct tx_ctx tx;
    net_u8 frame[NET_FRAME_MAX + 64];
    net_u8 out[NET_UDP_QMAX];
    unsigned int iter;
    unsigned int accepted = 0;
    unsigned int tcp_sends = 0;
    unsigned int udp_rx = 0;
    int srv_idx;
    int cli_idx;

    if (test_tcp_accept_backlog() != 0)
        return 1;
    st = (struct net_stack *)calloc(1, sizeof(*st));
    if (st == NULL)
        return 1;
    srv_idx = -1;
    cli_idx = -1;
    memset(&tx, 0, sizeof(tx));
    net_stack_init(st, NULL);
    net_if_set(st, tx_send, &tx, NULL);
    net_set_addr(st, (const net_u8 *)"\x0a\x00\x02\x0f",
        (const net_u8 *)"\xff\xff\xff\x00",
        (const net_u8 *)"\x0a\x00\x02\x02");

    /* Seed every subsystem with a live endpoint the parser can reach. */
    {
        int udp = net_udp_alloc(st);
        int raw = net_raw_alloc(st, NET_IPPROTO_ICMP);
        int srv = net_tcp_alloc(st);
        int cli = net_tcp_alloc(st);

        if (udp < 0 || raw < 0 || srv < 0 || cli < 0)
            return 1;
        (void)net_udp_bind(st, udp, 1234);
        srv_idx = srv;
        cli_idx = cli;
        (void)net_tcp_bind(st, srv, st->ip, 80);
        (void)net_tcp_listen(st, srv);
        (void)net_tcp_bind(st, cli, st->ip, 5555);
        (void)net_tcp_connect(st, cli, (const net_u8 *)"\x0a\x00\x02\x02",
            80, 0);
    }

    for (iter = 0; iter < FUZZ_ITERATIONS; iter++) {
        int mode = rng_range(10);
        int len;

        if (mode <= 2) {
            len = rng_range(NET_FRAME_MAX + 1);
            for (int i = 0; i < len; i++)
                frame[i] = (net_u8)rng_next();
            (void)net_stack_input(st, frame, len,
                (net_u32)iter * 7U);
        } else if (mode == 3) {
            len = build_arp(frame);
            (void)net_stack_input(st, frame, len, (net_u32)iter * 7U);
        } else if (mode == 4) {
            len = build_udp(frame);
            (void)net_stack_input(st, frame, len, (net_u32)iter * 7U);
        } else if (mode == 5) {
            len = build_icmp(frame);
            (void)net_stack_input(st, frame, len, (net_u32)iter * 7U);
        } else if (mode == 6) {
            static const net_u16 sports[] = { 80, 5555, 40000, 1234, 1 };
            net_u8 dflags = 0;
            int dlen = rng_range(NET_TCP_MSS + 64);
            net_u8 data[NET_TCP_MSS + 64];
            int idx;

            for (int i = 0; i < dlen; i++)
                data[i] = (net_u8)rng_next();
            if (rng_range(2))
                dflags |= 0x08;
            if (rng_range(3) == 0)
                dflags |= 0x10;
            if (rng_range(8) == 0)
                dflags |= 0x01;
            if (rng_range(12) == 0)
                dflags |= 0x02;
            if (rng_range(16) == 0)
                dflags |= 0x04;
            idx = 1 + rng_range(NET_TCP_PCBS - 1);
            len = build_tcp(frame,
                sports[rng_range(5)],
                (net_u16)(rng_range(2) ? 80 : 5555),
                st->tcp[idx].rcv_nxt,
                tcp_ack_for(st, idx),
                dflags, data, dlen,
                rng_range(4) == 0 ? 4 * rng_range(9) : 0);
            if (rng_range(2) != 0) {
                len = build_tcp_fixed(frame, 2, 15,
                    (net_u16)(rng_range(2) ? 80 : 5555),
                    (net_u16)(rng_range(2) ? 5555 : 80),
                    st->tcp[cli_idx].rcv_nxt,
                    tcp_ack_for(st, cli_idx),
                    dflags);
                if (dlen > 0)
                    memcpy(frame + 34 + 20, data,
                        (size_t)(dlen > NET_TCP_MSS ? NET_TCP_MSS : dlen));
                len = 14 + 20 + 20 + (dlen > NET_TCP_MSS ? NET_TCP_MSS : dlen);
                net_put16(frame + 14 + 2, (net_u16)(len - 14));
                net_put16(frame + 14 + 10, 0);
                net_put16(frame + 14 + 10, net_csum(frame + 14, 20));
                put_tcp_csum(frame, frame + 34, 20 +
                    (dlen > NET_TCP_MSS ? NET_TCP_MSS : dlen));
            }
            (void)net_stack_input(st, frame, len, (net_u32)iter * 7U);
        } else if (mode == 7) {
            /* Deliver a well-formed SYN-ACK to the connecting client, then
             * feed a matching ACK so payload parsing is exercised. */
            struct net_tcp_pcb *cli = &st->tcp[cli_idx];
            net_u8 data[8];

            memset(data, 0, sizeof(data));
            len = build_tcp_fixed(frame, 2, 15, 80, 5555,
                (net_u32)rng_next(), cli->snd_nxt, 0x12);
            (void)net_stack_input(st, frame, len, (net_u32)iter * 3U);
            len = build_tcp_fixed(frame, 2, 15, 80, 5555,
                cli->rcv_nxt, cli->snd_nxt, 0x10);
            (void)net_stack_input(st, frame, len, (net_u32)iter * 3U);
            len = build_tcp_fixed(frame, 2, 15, 80, 5555,
                cli->rcv_nxt, cli->snd_nxt, 0x18);
            (void)net_stack_input(st, frame, len, (net_u32)iter * 3U);
        } else {
            /* Malformed API calls with hostile lengths. */
            int idx = rng_range(NET_TCP_PCBS);
            int r = net_tcp_send(st, idx, (const net_u8 *)out,
                rng_range(3) == 0 ? -1 : rng_range((int)sizeof(out)),
                (net_u32)iter);
            if (r > 0)
                tcp_sends++;
            (void)net_tcp_recv(st, idx, out, rng_range(3) == 0 ? -5 :
                rng_range((int)sizeof(out)));
            if (rng_range(6) == 0)
                (void)net_tcp_close(st, idx, (net_u32)iter);
            if (rng_range(4) == 0) {
                int c = net_tcp_accept(st, srv_idx);

                if (c >= 0)
                    accepted++;
            }
            if (rng_range(4) == 0) {
                int u = rng_range(NET_UDP_PCBS);
                int r2 = net_udp_recv(st, u, NULL, NULL, out,
                    rng_range((int)sizeof(out)));

                if (r2 > 0)
                    udp_rx++;
                (void)net_udp_send(st, u, 1234,
                    (const net_u8 *)"\x0a\x00\x02\x02", 53, out,
                    rng_range((int)sizeof(out)), (net_u32)iter);
            }
            if (rng_range(4) == 0)
                (void)net_raw_recv(st, 0, NULL, out,
                    rng_range((int)sizeof(out)));
            if (rng_range(3) == 0)
                net_stack_tick(st, (net_u32)iter * 11U);
        }
        if ((iter & 63U) == 0)
            check_stack(st);
    }
    check_stack(st);

    /* Run the monotonic clock far forward to expire retransmissions. */
    for (iter = 0; iter < 2000U; iter++)
        net_stack_tick(st, 1000000U + iter * 5000U);
    check_stack(st);

    if (tx.bad_len != 0) {
        fprintf(stderr, "net_fuzz: emitted %lu malformed frames\n",
            tx.bad_len);
        free(st);
        return 1;
    }
    printf("NET FUZZ PASS iterations=%u tx_frames=%lu max_frame=%d "
           "tcp_sends=%u accepted=%u udp_rx=%u\n",
        FUZZ_ITERATIONS, tx.frames, tx.max_len, tcp_sends, accepted, udp_rx);
    free(st);
    return 0;
}
