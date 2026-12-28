/* ReUnix project code; not part of original Research Unix V7. */
/*
 * Portable Ethernet / ARP / IPv4 / ICMP / UDP / raw-IP implementation.
 * Fragmentation is intentionally not supported: fragmented datagrams are
 * dropped and counted. Packet buffers are caller-owned or live in
 * struct net_stack; no heap allocation is used.
 */
#include "net_proto.h"

/* ---- checksum (RFC 1071) ---- */

net_u16 net_csum_add(net_u16 sum, const void *data, int len)
{
	const net_u8 *p = (const net_u8 *)data;
	net_u32 acc = sum;
	int i;

	for (i = 0; i + 1 < len; i += 2) {
		acc += (net_u16)(((net_u16)p[i] << 8) | p[i + 1]);
		acc = (acc & 0xffffU) + (acc >> 16);
	}
	if (i < len) {
		acc += (net_u16)((net_u16)p[i] << 8);
		acc = (acc & 0xffffU) + (acc >> 16);
	}
	return (net_u16)acc;
}

net_u16 net_csum_finish(net_u16 sum)
{
	while (sum >> 16)
		sum = (net_u16)((sum & 0xffffU) + (sum >> 16));
	return (net_u16)(~sum);
}

net_u16 net_csum(const void *data, int len)
{
	return net_csum_finish(net_csum_add(0, data, len));
}

static net_u16 csum_pseudo(const net_u8 *src, const net_u8 *dst, net_u8 proto,
    int len)
{
	net_u8 ph[12];
	net_u16 sum;

	net_memcpy(ph, src, 4);
	net_memcpy(ph + 4, dst, 4);
	ph[8] = 0;
	ph[9] = proto;
	net_put16(ph + 10, (net_u16)len);
	sum = net_csum_add(0, ph, 12);
	return sum;
}

/* ---- routing ---- */

static int prefix_len(const net_u8 *mask)
{
	int bits = 0;
	int i;

	for (i = 0; i < 4; i++) {
		net_u8 b = mask[i];
		while (b & 0x80) {
			bits++;
			b = (net_u8)(b << 1);
		}
	}
	return bits;
}

void net_route_clear(struct net_stack *st)
{
	int i;

	for (i = 0; i < NET_ROUTES; i++)
		st->routes[i].valid = 0;
}

int net_route_add(struct net_stack *st, const net_u8 *dst,
    const net_u8 *mask, const net_u8 *gw)
{
	int i;

	for (i = 0; i < NET_ROUTES; i++) {
		if (st->routes[i].valid &&
		    net_memcmp(st->routes[i].dst, dst, 4) == 0 &&
		    net_memcmp(st->routes[i].mask, mask, 4) == 0) {
			net_memcpy(st->routes[i].gw, gw, 4);
			return 0;
		}
	}
	for (i = 0; i < NET_ROUTES; i++) {
		if (!st->routes[i].valid) {
			st->routes[i].valid = 1;
			net_memcpy(st->routes[i].dst, dst, 4);
			net_memcpy(st->routes[i].mask, mask, 4);
			net_memcpy(st->routes[i].gw, gw, 4);
			return 0;
		}
	}
	return -1;
}

/* Returns 1 if a route matched and fills nexthop; 0 otherwise. */
int net_route_lookup(struct net_stack *st, const net_u8 *dst, net_u8 *nexthop)
{
	int i;
	int best = -1;
	int best_bits = -1;

	for (i = 0; i < NET_ROUTES; i++) {
		struct net_route *r = &st->routes[i];
		int j;
		int ok = 1;

		if (!r->valid)
			continue;
		for (j = 0; j < 4; j++) {
			if ((dst[j] & r->mask[j]) != (r->dst[j] & r->mask[j])) {
				ok = 0;
				break;
			}
		}
		if (ok) {
			int bits = prefix_len(r->mask);
			if (bits > best_bits) {
				best_bits = bits;
				best = i;
			}
		}
	}
	if (best < 0)
		return 0;
	if (st->routes[best].gw[0] == 0 && st->routes[best].gw[1] == 0 &&
	    st->routes[best].gw[2] == 0 && st->routes[best].gw[3] == 0)
		net_memcpy(nexthop, dst, 4);
	else
		net_memcpy(nexthop, st->routes[best].gw, 4);
	return 1;
}

/* ---- stack setup ---- */

void net_stack_init(struct net_stack *st, const net_u8 *mac)
{
	int i;

	net_memset((net_u8 *)st, 0, (int)sizeof(*st));
	for (i = 0; i < 6; i++)
		st->mac[i] = mac ? mac[i] : (net_u8)(0x52 + i);
	net_memcpy(st->nif.mac, st->mac, 6);
	st->ip_id = 1;
	st->next_port = 40000;
}

void net_if_set(struct net_stack *st, net_send_fn send, void *ctx,
    const net_u8 *mac)
{
	st->nif.up = send != 0;
	st->nif.send = send;
	st->nif.ctx = ctx;
	if (mac) {
		net_memcpy(st->nif.mac, mac, 6);
		net_memcpy(st->mac, mac, 6);
	}
}

void net_set_addr(struct net_stack *st, const net_u8 *ip, const net_u8 *mask,
    const net_u8 *gw)
{
	net_memcpy(st->ip, ip, 4);
	net_memcpy(st->mask, mask, 4);
	if (gw) {
		net_memcpy(st->gw, gw, 4);
		if (gw[0] || gw[1] || gw[2] || gw[3])
			net_route_add(st, (const net_u8 *)"\0\0\0\0",
			    (const net_u8 *)"\0\0\0\0", gw);
	}
	net_route_add(st, st->ip, st->mask, (const net_u8 *)"\0\0\0\0");
}

/* ---- ethernet ---- */

static int eth_send(struct net_stack *st, const net_u8 *dst_mac,
    net_u16 type, const net_u8 *payload, int len)
{
	net_u8 *f = st->txbuf;

	if (!st->nif.up || st->nif.send == 0 || len < 0 ||
	    len > NET_FRAME_MAX - 14)
		return -1;
	net_memcpy(f, dst_mac, 6);
	net_memcpy(f + 6, st->nif.mac, 6);
	net_put16(f + 12, type);
	if (len > 0)
		net_memcpy(f + 14, payload, len);
	st->stats.tx_frames++;
	return st->nif.send(st->nif.ctx, f, len + 14);
}

/* ---- ARP ---- */

int net_arp_lookup(struct net_stack *st, const net_u8 *ip, net_u8 *mac)
{
	int i;

	for (i = 0; i < NET_ARP_TABLE; i++) {
		if (st->arp[i].valid && net_memcmp(st->arp[i].ip, ip, 4) == 0) {
			net_memcpy(mac, st->arp[i].mac, 6);
			return 1;
		}
	}
	return 0;
}

static void arp_learn(struct net_stack *st, const net_u8 *ip,
    const net_u8 *mac)
{
	int i;
	int slot = -1;

	for (i = 0; i < NET_ARP_TABLE; i++) {
		if (st->arp[i].valid && net_memcmp(st->arp[i].ip, ip, 4) == 0) {
			net_memcpy(st->arp[i].mac, mac, 6);
			return;
		}
		if (!st->arp[i].valid && slot < 0)
			slot = i;
	}
	if (slot < 0)
		slot = 0;
	st->arp[slot].valid = 1;
	net_memcpy(st->arp[slot].ip, ip, 4);
	net_memcpy(st->arp[slot].mac, mac, 6);
}

static void arp_send(struct net_stack *st, net_u16 op, const net_u8 *dst_mac,
    const net_u8 *tha, const net_u8 *tip)
{
	net_u8 pkt[28];

	net_put16(pkt, 1);
	net_put16(pkt + 2, NET_ETH_IPV4);
	pkt[4] = 6;
	pkt[5] = 4;
	net_put16(pkt + 6, op);
	net_memcpy(pkt + 8, st->nif.mac, 6);
	net_memcpy(pkt + 14, st->ip, 4);
	net_memcpy(pkt + 18, tha, 6);
	net_memcpy(pkt + 24, tip, 4);
	if (op == 1)
		st->stats.arp_req_tx++;
	else
		st->stats.arp_rep_tx++;
	eth_send(st, dst_mac, NET_ETH_ARP, pkt, 28);
}

static void arp_flush_pending(struct net_stack *st, const net_u8 *ip,
    const net_u8 *mac)
{
	int i;

	for (i = 0; i < NET_ARP_PENDING; i++) {
		struct net_arp_pending *p = &st->pending[i];

		if (!p->valid || net_memcmp(p->next_hop, ip, 4) != 0)
			continue;
		eth_send(st, mac, NET_ETH_IPV4, p->frame, p->len);
		p->valid = 0;
	}
}

static void arp_input(struct net_stack *st, const net_u8 *pkt, int len)
{
	net_u8 sha[6];
	net_u8 spa[4];
	net_u8 tpa[4];

	if (len < 28)
		return;
	if (net_get16(pkt) != 1 || net_get16(pkt + 2) != NET_ETH_IPV4 ||
	    pkt[4] != 6 || pkt[5] != 4)
		return;
	net_memcpy(sha, pkt + 8, 6);
	net_memcpy(spa, pkt + 14, 4);
	net_memcpy(tpa, pkt + 24, 4);
	arp_learn(st, spa, sha);
	arp_flush_pending(st, spa, sha);
	if (net_get16(pkt + 6) == 1 && net_memcmp(tpa, st->ip, 4) == 0) {
		arp_send(st, 2, sha, sha, spa);
	}
}

static void arp_request(struct net_stack *st, const net_u8 *ip)
{
	static const net_u8 bcast[6] = { 0xff, 0xff, 0xff, 0xff, 0xff, 0xff };
	net_u8 zero[6] = { 0, 0, 0, 0, 0, 0 };

	arp_send(st, 1, bcast, zero, ip);
}

/* ---- IPv4 ---- */

static int is_broadcast(const struct net_stack *st, const net_u8 *dst)
{
	int i;
	int allff = 1;
	int subnet = 1;

	for (i = 0; i < 4; i++) {
		net_u8 bc = (net_u8)(st->ip[i] | (net_u8)~st->mask[i]);

		if (dst[i] != 0xff)
			allff = 0;
		if (dst[i] != bc)
			subnet = 0;
	}
	return allff || subnet;
}

static int ip_send_packet(struct net_stack *st, const net_u8 *dst,
    net_u8 proto, const net_u8 *payload, int len, net_u16 id, int frag_off,
    int more, net_u32 now_ms)
{
	static const net_u8 bcast_mac[6] = { 0xff, 0xff, 0xff, 0xff, 0xff, 0xff };
	net_u8 nexthop[4];
	net_u8 nexthop_mac[6];
	net_u8 *frame;
	net_u8 *iph;
	int total = 20 + len;
	net_u16 csum;
	int i;

	(void)now_ms;
	if (len < 0 || len > NET_MTU - 20)
		return -1;
	if (total > NET_FRAME_MAX - 14)
		return -1;
	/* Build IP packet directly in the tx buffer after the Ethernet header. */
	frame = st->txbuf;
	iph = frame + 14;
	iph[0] = 0x45;
	iph[1] = 0;
	net_put16(iph + 2, (net_u16)total);
	net_put16(iph + 4, id);
	net_put16(iph + 6, (net_u16)((more ? 0x2000U : 0U) |
	    (net_u16)((frag_off >> 3) & 0x1fff)));
	iph[8] = 64;
	iph[9] = proto;
	net_put16(iph + 10, 0);
	net_memcpy(iph + 12, st->ip, 4);
	net_memcpy(iph + 16, dst, 4);
	csum = net_csum(iph, 20);
	net_put16(iph + 10, csum);
	if (len > 0)
		net_memcpy(iph + 20, payload, len);
	st->stats.ip_tx++;

	if (is_broadcast(st, dst)) {
		net_memcpy(frame, bcast_mac, 6);
		net_memcpy(frame + 6, st->nif.mac, 6);
		net_put16(frame + 12, NET_ETH_IPV4);
		st->stats.tx_frames++;
		if (!st->nif.up || st->nif.send == 0)
			return -1;
		return st->nif.send(st->nif.ctx, frame, total + 14);
	}
	if (!net_route_lookup(st, dst, nexthop))
		return -1;
	if (net_arp_lookup(st, nexthop, nexthop_mac)) {
		net_memcpy(frame, nexthop_mac, 6);
		net_memcpy(frame + 6, st->nif.mac, 6);
		net_put16(frame + 12, NET_ETH_IPV4);
		st->stats.tx_frames++;
		if (!st->nif.up || st->nif.send == 0)
			return -1;
		return st->nif.send(st->nif.ctx, frame, total + 14);
	}
	/* Unknown next hop: queue the IP packet and issue an ARP request. */
	for (i = 0; i < NET_ARP_PENDING; i++) {
		if (!st->pending[i].valid) {
			net_memcpy(st->pending[i].next_hop, nexthop, 4);
			st->pending[i].len = (net_u16)total;
			net_memcpy(st->pending[i].frame, iph, total);
			st->pending[i].valid = 1;
			break;
		}
	}
	arp_request(st, nexthop);
	return 0;
}

int net_send_ip(struct net_stack *st, const net_u8 *dst, net_u8 proto,
    const net_u8 *payload, int len, net_u32 now_ms)
{
	int maxd = NET_MTU - 20;
	net_u16 id;
	int off = 0;

	if (len < 0 || len > NET_IP_MAX_SEND)
		return -1;
	id = (net_u16)st->ip_id++;
	if (len <= maxd)
		return ip_send_packet(st, dst, proto, payload, len, id, 0, 0,
		    now_ms);
	while (off < len) {
		int n = len - off;
		int more;

		if (n > maxd)
			n = maxd;
		more = off + n < len;
		if (more)
			n &= ~7;
		if (ip_send_packet(st, dst, proto, payload + off, n, id, off,
		    more, now_ms) < 0)
			return -1;
		st->stats.ip_frag_tx++;
		off += n;
	}
	return 0;
}

static void icmp_input(struct net_stack *st, const net_u8 *src,
    const net_u8 *dst, const net_u8 *pkt, int len, net_u32 now_ms);

static void udp_input(struct net_stack *st, const net_u8 *src,
    const net_u8 *dst, const net_u8 *pkt, int len)
{
	net_u16 sport, dport, ulen, csum;
	int i;
	int plen;

	if (len < 8)
		return;
	sport = net_get16(pkt);
	dport = net_get16(pkt + 2);
	ulen = net_get16(pkt + 4);
	csum = net_get16(pkt + 6);
	if (ulen < 8 || ulen > len)
		return;
	if (csum != 0) {
		net_u16 s = csum_pseudo(src, dst, NET_IPPROTO_UDP, ulen);
		s = net_csum_add(s, pkt, ulen);
		if (net_csum_finish(s) != 0)
			return;
	}
	plen = ulen - 8;
	for (i = 0; i < NET_UDP_PCBS; i++) {
		struct net_udp_pcb *u = &st->udp[i];
		int slot;
		struct net_udp_q *q;

		if (!u->in_use || u->lport != dport)
			continue;
		if (u->qcount >= NET_UDP_QLEN)
			return;
		slot = (u->qhead + u->qcount) % NET_UDP_QLEN;
		q = &u->q[slot];
		net_memcpy(q->src, src, 4);
		q->sport = sport;
		if (plen > NET_UDP_QMAX)
			plen = NET_UDP_QMAX;
		q->len = (net_u16)plen;
		if (plen > 0)
			net_memcpy(q->data, pkt + 8, plen);
		u->qcount++;
		u->unread = 1;
		st->stats.udp_rx++;
		return;
	}
}

static void ip_deliver(struct net_stack *st, const net_u8 *src,
    const net_u8 *dst, net_u8 proto, const net_u8 *payload, int len,
    net_u32 now_ms)
{
	st->stats.ip_rx++;
	switch (proto) {
	case NET_IPPROTO_ICMP:
		icmp_input(st, src, dst, payload, len, now_ms);
		break;
	case NET_IPPROTO_UDP:
		udp_input(st, src, dst, payload, len);
		break;
	case NET_IPPROTO_TCP:
		net_tcp_input(st, src, dst, payload, len, now_ms);
		break;
	default:
		break;
	}
}

static void reasm_drop(struct net_reasm *r)
{
	if (r)
		r->in_use = 0;
}

static void ip_reasm_packet(struct net_stack *st, const net_u8 *src,
    const net_u8 *dst, net_u16 id, net_u8 proto, const net_u8 *payload,
    int plen, int foff, int more, net_u32 now_ms)
{
	struct net_reasm *r = 0;
	int total = more ? -1 : foff + plen;
	int i;
	int j;

	if (plen <= 0 || foff < 0 || foff + plen > NET_REASM_MAX ||
	    total > NET_REASM_MAX || (more && (plen & 7) != 0)) {
		st->stats.ip_reasm_fail++;
		st->stats.ip_drop++;
		return;
	}
	for (i = 0; i < NET_REASM_SLOTS; i++) {
		struct net_reasm *c = &st->reasm[i];

		if (!c->in_use) {
			if (!r)
				r = c;
			continue;
		}
		if (now_ms - c->stamp_ms > NET_REASM_TTL_MS) {
			c->in_use = 0;
			if (!r)
				r = c;
			continue;
		}
		if (c->id == id && c->proto == proto &&
		    net_memcmp(c->src, src, 4) == 0 &&
		    net_memcmp(c->dst, dst, 4) == 0) {
			r = c;
			break;
		}
	}
	if (!r) {
		st->stats.ip_reasm_fail++;
		st->stats.ip_drop++;
		return;
	}
	if (!r->in_use) {
		net_memset((net_u8 *)r, 0, (int)sizeof(*r));
		r->in_use = 1;
		r->id = id;
		r->proto = proto;
		net_memcpy(r->src, src, 4);
		net_memcpy(r->dst, dst, 4);
		r->total = -1;
		r->stamp_ms = now_ms;
	}
	if (total >= 0) {
		if (r->total >= 0 && r->total != total) {
			reasm_drop(r);
			st->stats.ip_reasm_fail++;
			st->stats.ip_drop++;
			return;
		}
		r->total = total;
	}
	/* Reject overlapping fragments (RFC 5722). */
	for (j = 0; j < r->nfrags; j++) {
		int a0 = r->frags[j].off;
		int a1 = a0 + r->frags[j].len;
		int b0 = foff;
		int b1 = foff + plen;

		if (b0 < a1 && a0 < b1) {
			reasm_drop(r);
			st->stats.ip_reasm_fail++;
			st->stats.ip_drop++;
			return;
		}
	}
	if (r->nfrags >= NET_REASM_FRAGS) {
		reasm_drop(r);
		st->stats.ip_reasm_fail++;
		st->stats.ip_drop++;
		return;
	}
	net_memcpy(r->data + foff, payload, plen);
	r->frags[r->nfrags].off = foff;
	r->frags[r->nfrags].len = plen;
	r->nfrags++;
	r->got_len += plen;
	r->stamp_ms = now_ms;
	if (r->total >= 0 && r->got_len == r->total) {
		int complete = r->total;

		st->stats.ip_reasm_ok++;
		r->in_use = 0;
		ip_deliver(st, src, dst, proto, r->data, complete, now_ms);
	}
}

static void ip_input(struct net_stack *st, const net_u8 *pkt, int len,
    net_u32 now_ms)
{
	int ihl;
	int total;
	net_u16 frag;
	int foff;
	int more;
	const net_u8 *src;
	const net_u8 *dst;
	int i;
	int ours = 0;

	if (len < 20)
		goto drop;
	if ((pkt[0] >> 4) != 4)
		goto drop;
	ihl = (pkt[0] & 15) * 4;
	if (ihl < 20 || ihl > len)
		goto drop;
	total = net_get16(pkt + 2);
	if (total < ihl || total > len)
		goto drop;
	if (net_csum(pkt, ihl) != 0)
		goto drop;
	frag = net_get16(pkt + 6);
	foff = (frag & 0x1fff) * 8;
	more = (frag & 0x2000) != 0;
	src = pkt + 12;
	dst = pkt + 16;
	if (net_memcmp(dst, st->ip, 4) == 0)
		ours = 1;
	if (!ours) {
		/* Subnet broadcast: 255.255.255.255 or our broadcast address. */
		int bcast = 1;
		int allff = 1;
		for (i = 0; i < 4; i++) {
			net_u8 bc = (net_u8)(st->ip[i] | (net_u8)~st->mask[i]);
			if (dst[i] != bc)
				bcast = 0;
			if (dst[i] != 0xff)
				allff = 0;
		}
		if (bcast || allff)
			ours = 1;
	}
	if (!ours)
		goto drop;
	if (foff != 0 || more) {
		st->stats.ip_frag_rx++;
		ip_reasm_packet(st, src, dst, net_get16(pkt + 4), pkt[9],
		    pkt + ihl, total - ihl, foff, more, now_ms);
		return;
	}
	ip_deliver(st, src, dst, pkt[9], pkt + ihl, total - ihl, now_ms);
	return;
drop:
	st->stats.ip_drop++;
}

/* ---- ICMP and raw sockets ---- */

static void raw_deliver(struct net_stack *st, int proto, const net_u8 *src,
    const net_u8 *payload, int len)
{
	int i;

	for (i = 0; i < NET_RAW_PCBS; i++) {
		struct net_raw_pcb *r = &st->raw[i];
		int slot;
		struct net_raw_q *q;
		int n = len;

		if (!r->in_use || r->proto != proto)
			continue;
		if (r->qcount >= NET_RAW_QLEN)
			continue;
		slot = (r->qhead + r->qcount) % NET_RAW_QLEN;
		q = &r->q[slot];
		net_memcpy(q->src, src, 4);
		if (n > NET_RAW_QMAX)
			n = NET_RAW_QMAX;
		q->len = (net_u16)n;
		if (n > 0)
			net_memcpy(q->data, payload, n);
		r->qcount++;
		r->unread = 1;
	}
}

static void icmp_input(struct net_stack *st, const net_u8 *src,
    const net_u8 *dst, const net_u8 *pkt, int len, net_u32 now_ms)
{
	static net_u8 reply[NET_MTU - 20];

	(void)dst;
	(void)now_ms;
	if (len < 8)
		return;
	if (net_csum(pkt, len) != 0)
		return;
	raw_deliver(st, NET_IPPROTO_ICMP, src, pkt, len);
	if (pkt[0] == 8 && pkt[1] == 0) {
		if (len > NET_MTU - 20)
			return;
		net_memcpy(reply, pkt, len);
		reply[0] = 0;	/* echo reply */
		reply[1] = 0;
		reply[2] = 0;
		reply[3] = 0;
		net_put16(reply + 2, net_csum(reply, len));
		st->stats.icmp_tx++;
		net_send_ip(st, src, NET_IPPROTO_ICMP, reply, len, now_ms);
	}
}

/* ---- public input/tick ---- */

int net_stack_input(struct net_stack *st, const net_u8 *frame, int len,
    net_u32 now_ms)
{
	net_u16 type;

	if (len < 14)
		return -1;
	st->stats.rx_frames++;
	type = net_get16(frame + 12);
	/* Accept frames addressed to us, broadcast, or any (promiscuous). */
	if (type == NET_ETH_ARP) {
		arp_input(st, frame + 14, len - 14);
		return 0;
	}
	if (type == NET_ETH_IPV4) {
		ip_input(st, frame + 14, len - 14, now_ms);
		return 0;
	}
	st->stats.rx_drop++;
	return -1;
}

void net_stack_tick(struct net_stack *st, net_u32 now_ms)
{
	int i;

	for (i = 0; i < NET_REASM_SLOTS; i++) {
		if (st->reasm[i].in_use &&
		    now_ms - st->reasm[i].stamp_ms > NET_REASM_TTL_MS)
			st->reasm[i].in_use = 0;
	}
	net_tcp_tick(st, now_ms);
}

/* ---- UDP sockets ---- */

int net_udp_alloc(struct net_stack *st)
{
	int i;

	for (i = 0; i < NET_UDP_PCBS; i++) {
		if (!st->udp[i].in_use) {
			net_memset((net_u8 *)&st->udp[i], 0, (int)sizeof(st->udp[i]));
			st->udp[i].in_use = 1;
			st->udp[i].lport = 0;
			return i;
		}
	}
	return -1;
}

void net_udp_free(struct net_stack *st, int idx)
{
	if (idx >= 0 && idx < NET_UDP_PCBS)
		st->udp[idx].in_use = 0;
}

static net_u16 alloc_ephemeral_port(struct net_stack *st)
{
	int tries;
	net_u16 p;

	for (tries = 0; tries < 1000; tries++) {
		int i;
		int used = 0;

		p = st->next_port++;
		if (st->next_port > 60000)
			st->next_port = 40000;
		for (i = 0; i < NET_UDP_PCBS; i++) {
			if (st->udp[i].in_use && st->udp[i].lport == p)
				used = 1;
		}
		if (!used)
			return p;
	}
	return st->next_port++;
}

int net_udp_bind(struct net_stack *st, int idx, net_u16 port)
{
	if (idx < 0 || idx >= NET_UDP_PCBS || !st->udp[idx].in_use)
		return -1;
	if (port == 0)
		port = alloc_ephemeral_port(st);
	st->udp[idx].lport = port;
	return (int)port;
}

int net_udp_send(struct net_stack *st, int idx, net_u16 sport,
    const net_u8 *dst, net_u16 dport, const net_u8 *data, int len,
    net_u32 now_ms)
{
	net_u8 buf[NET_MTU];
	struct net_udp_pcb *u;
	net_u16 ulen;
	net_u16 s;
	net_u16 csum;

	if (len < 0 || len > NET_UDP_QMAX || len > NET_MTU - 28)
		return -1;
	if (idx < 0 || idx >= NET_UDP_PCBS || !st->udp[idx].in_use)
		return -1;
	u = &st->udp[idx];
	if (sport == 0) {
		if (u->lport == 0)
			u->lport = alloc_ephemeral_port(st);
		sport = u->lport;
	}
	ulen = (net_u16)(8 + len);
	net_put16(buf, sport);
	net_put16(buf + 2, dport);
	net_put16(buf + 4, ulen);
	net_put16(buf + 6, 0);
	if (len > 0)
		net_memcpy(buf + 8, data, len);
	s = csum_pseudo(st->ip, dst, NET_IPPROTO_UDP, ulen);
	s = net_csum_add(s, buf, ulen);
	csum = net_csum_finish(s);
	if (csum == 0)
		csum = 0xffff;
	net_put16(buf + 6, csum);
	st->stats.udp_tx++;
	return net_send_ip(st, dst, NET_IPPROTO_UDP, buf, ulen, now_ms);
}

int net_udp_recv(struct net_stack *st, int idx, net_u8 *srcip,
    net_u16 *sport, net_u8 *buf, int maxlen)
{
	struct net_udp_pcb *u;
	struct net_udp_q *q;
	int n;

	if (idx < 0 || idx >= NET_UDP_PCBS || !st->udp[idx].in_use)
		return -1;
	u = &st->udp[idx];
	if (u->qcount == 0)
		return -1;
	q = &u->q[u->qhead];
	n = q->len;
	if (n > maxlen)
		n = maxlen;
	if (srcip)
		net_memcpy(srcip, q->src, 4);
	if (sport)
		*sport = q->sport;
	if (n > 0)
		net_memcpy(buf, q->data, n);
	u->qhead = (u->qhead + 1) % NET_UDP_QLEN;
	u->qcount--;
	if (u->qcount == 0)
		u->unread = 0;
	return n;
}

/* ---- raw IP sockets (ICMP ping etc.) ---- */

int net_raw_alloc(struct net_stack *st, int proto)
{
	int i;

	for (i = 0; i < NET_RAW_PCBS; i++) {
		if (!st->raw[i].in_use) {
			net_memset((net_u8 *)&st->raw[i], 0, (int)sizeof(st->raw[i]));
			st->raw[i].in_use = 1;
			st->raw[i].proto = proto;
			return i;
		}
	}
	return -1;
}

void net_raw_free(struct net_stack *st, int idx)
{
	if (idx >= 0 && idx < NET_RAW_PCBS)
		st->raw[idx].in_use = 0;
}

int net_raw_send(struct net_stack *st, int idx, const net_u8 *dst,
    const net_u8 *data, int len, net_u32 now_ms)
{
	if (idx < 0 || idx >= NET_RAW_PCBS || !st->raw[idx].in_use)
		return -1;
	return net_send_ip(st, dst, (net_u8)st->raw[idx].proto, data, len, now_ms);
}

int net_raw_recv(struct net_stack *st, int idx, net_u8 *srcip,
    net_u8 *buf, int maxlen)
{
	struct net_raw_pcb *r;
	struct net_raw_q *q;
	int n;

	if (idx < 0 || idx >= NET_RAW_PCBS || !st->raw[idx].in_use)
		return -1;
	r = &st->raw[idx];
	if (r->qcount == 0)
		return -1;
	q = &r->q[r->qhead];
	n = q->len;
	if (n > maxlen)
		n = maxlen;
	if (srcip)
		net_memcpy(srcip, q->src, 4);
	if (n > 0)
		net_memcpy(buf, q->data, n);
	r->qhead = (r->qhead + 1) % NET_RAW_QLEN;
	r->qcount--;
	if (r->qcount == 0)
		r->unread = 0;
	return n;
}
