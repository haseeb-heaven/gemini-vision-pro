/* ReUnix project code; not part of original Research Unix V7. */
/*
 * Portable TCP implementation: RFC 793 state machine with cumulative
 * acknowledgements, a tiny fixed retransmission buffer, go-back-N style
 * retransmission on timeout, and a fixed receive window. No congestion
 * control, no SACK, no timestamps, no window scaling.
 */
#include "net_proto.h"

#define TCP_FIN 0x01
#define TCP_SYN 0x02
#define TCP_RST 0x04
#define TCP_PSH 0x08
#define TCP_ACK 0x10

#define TCP_RTO_MIN 200U
#define TCP_MAX_RETRIES 6

static net_u16 tcp_csum_calc(const net_u8 *src, const net_u8 *dst,
    const net_u8 *seg, int len)
{
	net_u8 ph[12];
	net_u16 sum;

	net_memcpy(ph, src, 4);
	net_memcpy(ph + 4, dst, 4);
	ph[8] = 0;
	ph[9] = NET_IPPROTO_TCP;
	net_put16(ph + 10, (net_u16)len);
	sum = net_csum_add(0, ph, 12);
	sum = net_csum_add(sum, seg, len);
	return net_csum_finish(sum);
}

static int tcp_send_raw(struct net_stack *st, const net_u8 *dst_ip,
    net_u16 sport, net_u16 dport, net_u32 seq, net_u32 ack, net_u8 flags,
    net_u16 window, const net_u8 *data, int len, net_u32 now_ms)
{
	net_u8 seg[20 + NET_TCP_MSS];
	int hlen = 20;
	net_u16 csum;

	if (len < 0 || len > NET_TCP_MSS)
		len = len < 0 ? 0 : len;
	net_put16(seg, sport);
	net_put16(seg + 2, dport);
	net_put32(seg + 4, seq);
	net_put32(seg + 8, ack);
	seg[12] = 5 << 4;
	seg[13] = flags;
	net_put16(seg + 14, window);
	net_put16(seg + 16, 0);
	net_put16(seg + 18, 0);
	if (len > 0)
		net_memcpy(seg + hlen, data, len);
	csum = tcp_csum_calc(st->ip, dst_ip, seg, hlen + len);
	net_put16(seg + 16, csum);
	st->stats.tcp_tx++;
	return net_send_ip(st, dst_ip, NET_IPPROTO_TCP, seg, hlen + len, now_ms);
}

static net_u16 tcp_window(struct net_stack *st, struct net_tcp_pcb *p)
{
	int avail = NET_TCP_RCVWND - (int)p->rx_len;

	(void)st;
	return (net_u16)(avail < 0 ? 0 : avail);
}

static void tcp_send_seg(struct net_stack *st, int idx, net_u8 flags,
    net_u32 seq, net_u32 ack, const net_u8 *data, int len, net_u32 now_ms)
{
	struct net_tcp_pcb *p = &st->tcp[idx];

	tcp_send_raw(st, p->rip, p->lport, p->rport, seq, ack, flags,
	    tcp_window(st, p), data, len, now_ms);
}

static void tcp_enter_closed(struct net_stack *st, struct net_tcp_pcb *p,
    int reset)
{
	(void)st;
	p->state = NET_TCP_CLOSED;
	if (reset)
		p->reset = 1;
	p->rx_eof = 1;
}

int net_tcp_alloc(struct net_stack *st)
{
	int i;

	for (i = 0; i < NET_TCP_PCBS; i++) {
		if (!st->tcp[i].in_use) {
			struct net_tcp_pcb *p = &st->tcp[i];

			net_memset((net_u8 *)p, 0, (int)sizeof(*p));
			p->in_use = 1;
			p->state = NET_TCP_CLOSED;
			p->mss = NET_TCP_MSS;
			p->snd_mss = NET_TCP_MSS;
			p->rto_ms = TCP_RTO_MIN;
			p->parent = -1;
			p->iss = 0x10000000U + (net_u32)st->next_port * 131U +
			    (net_u32)i * 7919U;
			st->next_port++;
			return i;
		}
	}
	return -1;
}

void net_tcp_free(struct net_stack *st, int idx)
{
	struct net_tcp_pcb *p;

	if (idx < 0 || idx >= NET_TCP_PCBS)
		return;
	p = &st->tcp[idx];
	if (p->parent >= 0 && p->parent < NET_TCP_PCBS) {
		struct net_tcp_pcb *par = &st->tcp[p->parent];
		int i, w = 0;

		for (i = 0; i < par->accept_count; i++) {
			if (par->accept_q[i] != (net_u16)idx)
				par->accept_q[w++] = par->accept_q[i];
		}
		par->accept_count = w;
	}
	p->in_use = 0;
	p->state = NET_TCP_CLOSED;
}

int net_tcp_bind(struct net_stack *st, int idx, const net_u8 *ip, net_u16 port)
{
	struct net_tcp_pcb *p;

	if (idx < 0 || idx >= NET_TCP_PCBS || !st->tcp[idx].in_use)
		return -1;
	p = &st->tcp[idx];
	if (port == 0)
		port = (net_u16)(40000 + (st->next_port++ % 20000));
	p->lport = port;
	if (ip)
		net_memcpy(p->lip, ip, 4);
	else
		net_memcpy(p->lip, st->ip, 4);
	return 0;
}

int net_tcp_listen(struct net_stack *st, int idx)
{
	struct net_tcp_pcb *p;

	if (idx < 0 || idx >= NET_TCP_PCBS || !st->tcp[idx].in_use)
		return -1;
	p = &st->tcp[idx];
	if (p->lport == 0)
		return -1;
	p->listener = 1;
	p->state = NET_TCP_LISTEN;
	return 0;
}

int net_tcp_connect(struct net_stack *st, int idx, const net_u8 *dst,
    net_u16 dport, net_u32 now_ms)
{
	struct net_tcp_pcb *p;

	if (idx < 0 || idx >= NET_TCP_PCBS || !st->tcp[idx].in_use)
		return -1;
	p = &st->tcp[idx];
	if (p->lport == 0)
		p->lport = (net_u16)(40000 + (st->next_port++ % 20000));
	net_memcpy(p->rip, dst, 4);
	net_memcpy(p->lip, st->ip, 4);
	p->rport = dport;
	p->snd_una = p->iss;
	p->snd_nxt = p->iss + 1;
	p->snd_wnd = NET_TCP_RCVWND;
	p->rcv_nxt = 0;
	p->state = NET_TCP_SYN_SENT;
	p->last_tx_ms = now_ms;
	p->rto_ms = TCP_RTO_MIN;
	p->retries = 0;
	tcp_send_seg(st, idx, TCP_SYN, p->iss, 0, 0, 0, now_ms);
	return 0;
}

int net_tcp_state(struct net_stack *st, int idx)
{
	if (idx < 0 || idx >= NET_TCP_PCBS || !st->tcp[idx].in_use)
		return NET_TCP_CLOSED;
	return st->tcp[idx].state;
}

int net_tcp_local_port(struct net_stack *st, int idx)
{
	if (idx < 0 || idx >= NET_TCP_PCBS || !st->tcp[idx].in_use)
		return 0;
	return st->tcp[idx].lport;
}

int net_tcp_accept(struct net_stack *st, int idx)
{
	struct net_tcp_pcb *p;
	int i, w = 0;

	if (idx < 0 || idx >= NET_TCP_PCBS || !st->tcp[idx].in_use)
		return -1;
	p = &st->tcp[idx];
	for (i = 0; i < p->accept_count; i++) {
		int c = p->accept_q[i];
		struct net_tcp_pcb *cp;

		if (c < 0 || c >= NET_TCP_PCBS || !st->tcp[c].in_use)
			continue;
		cp = &st->tcp[c];
		if (cp->state == NET_TCP_ESTABLISHED && !cp->accepted) {
			int j, k = 0;

			cp->accepted = 1;
			cp->accept_ready = 1;
			for (j = 0; j < (int)p->accept_count; j++) {
				if (p->accept_q[j] != (net_u16)c)
					p->accept_q[k++] = p->accept_q[j];
			}
			p->accept_count = k;
			return c;
		}
		if (cp->state != NET_TCP_CLOSED)
			p->accept_q[w++] = (net_u16)c;
	}
	p->accept_count = w;
	return -1;
}

static void tcp_append_rx(struct net_tcp_pcb *p, const net_u8 *data, int len)
{
	int i;

	for (i = 0; i < len; i++) {
		p->rx[p->rx_tail] = data[i];
		p->rx_tail = (net_u16)((p->rx_tail + 1) % NET_TCP_RXBUF);
		p->rx_len++;
	}
}

int net_tcp_send(struct net_stack *st, int idx, const net_u8 *data, int len,
    net_u32 now_ms)
{
	struct net_tcp_pcb *p;
	int sent = 0;

	if (idx < 0 || idx >= NET_TCP_PCBS || !st->tcp[idx].in_use || len < 0)
		return -1;
	p = &st->tcp[idx];
	if (p->state != NET_TCP_ESTABLISHED && p->state != NET_TCP_CLOSE_WAIT)
		return -1;
	while (sent < len) {
		int room = NET_TCP_SNDBUF - (int)p->snd_len;
		net_u32 inflight = p->snd_nxt - p->snd_una;
		int win_rem;
		int n;

		if (p->snd_wnd > inflight)
			win_rem = (int)(p->snd_wnd - inflight);
		else
			win_rem = 0;
		if (room > win_rem)
			room = win_rem;
		if (room <= 0)
			break;
		n = len - sent;
		if (n > room)
			n = room;
		if (n > (int)p->snd_mss)
			n = p->snd_mss;
		if (n > 0) {
			net_u32 seg_seq = p->snd_nxt;
			net_u16 off = p->snd_len;

			net_memcpy(p->snd_buf + off, data + sent, n);
			p->snd_len = (net_u16)(p->snd_len + n);
			p->snd_nxt += (net_u32)n;
			p->last_tx_ms = now_ms;
			p->retries = 0;
			tcp_send_seg(st, idx, TCP_ACK | TCP_PSH, seg_seq,
			    p->rcv_nxt, p->snd_buf + off, n, now_ms);
			sent += n;
		}
	}
	if (p->fin_queued && !p->fin_sent && p->snd_len == 0) {
		net_u32 fin_seq = p->snd_nxt;

		p->fin_sent = 1;
		p->snd_nxt++;
		p->last_tx_ms = now_ms;
		tcp_send_seg(st, idx, TCP_FIN | TCP_ACK, fin_seq, p->rcv_nxt,
		    0, 0, now_ms);
	}
	return sent;
}

int net_tcp_recv(struct net_stack *st, int idx, net_u8 *buf, int maxlen)
{
	struct net_tcp_pcb *p;
	int n = 0;

	if (idx < 0 || idx >= NET_TCP_PCBS || !st->tcp[idx].in_use)
		return -1;
	p = &st->tcp[idx];
	while (n < maxlen && p->rx_len > 0) {
		buf[n++] = p->rx[p->rx_head];
		p->rx_head = (net_u16)((p->rx_head + 1) % NET_TCP_RXBUF);
		p->rx_len--;
	}
	if (n > 0)
		return n;
	if (p->rx_eof || p->state == NET_TCP_CLOSED || p->reset)
		return 0;
	return -1;
}

int net_tcp_close(struct net_stack *st, int idx, net_u32 now_ms)
{
	struct net_tcp_pcb *p;

	if (idx < 0 || idx >= NET_TCP_PCBS || !st->tcp[idx].in_use)
		return -1;
	p = &st->tcp[idx];
	if (p->state == NET_TCP_LISTEN) {
		int i;

		for (i = 0; i < p->accept_count; i++)
			net_tcp_free(st, p->accept_q[i]);
		p->accept_count = 0;
		p->state = NET_TCP_CLOSED;
		return 0;
	}
	if (p->state == NET_TCP_ESTABLISHED) {
		p->state = NET_TCP_FIN_WAIT_1;
		if (p->snd_len == 0) {
			net_u32 fin_seq = p->snd_nxt;

			p->fin_sent = 1;
			p->snd_nxt++;
			p->last_tx_ms = now_ms;
			tcp_send_seg(st, idx, TCP_FIN | TCP_ACK, fin_seq,
			    p->rcv_nxt, 0, 0, now_ms);
		} else {
			p->fin_queued = 1;
		}
		return 0;
	}
	if (p->state == NET_TCP_CLOSE_WAIT) {
		net_u32 fin_seq = p->snd_nxt;

		p->state = NET_TCP_LAST_ACK;
		p->fin_sent = 1;
		p->snd_nxt++;
		p->last_tx_ms = now_ms;
		tcp_send_seg(st, idx, TCP_FIN | TCP_ACK, fin_seq, p->rcv_nxt,
		    0, 0, now_ms);
		return 0;
	}
	if (p->state == NET_TCP_SYN_SENT || p->state == NET_TCP_SYN_RCVD ||
	    p->state == NET_TCP_FIN_WAIT_1 || p->state == NET_TCP_FIN_WAIT_2 ||
	    p->state == NET_TCP_CLOSING || p->state == NET_TCP_TIME_WAIT) {
		if (p->state == NET_TCP_TIME_WAIT)
			tcp_enter_closed(st, p, 0);
		else
			p->fin_queued = 1;
		return 0;
	}
	tcp_enter_closed(st, p, 0);
	return 0;
}

static void tcp_send_rst(struct net_stack *st, const net_u8 *src,
    const net_u8 *dst, net_u16 sport, net_u16 dport, net_u32 seq,
    net_u32 ack, int have_ack, net_u32 now_ms)
{
	tcp_send_raw(st, src, dport, sport, seq, have_ack ? ack : 0,
	    (net_u8)(TCP_RST | (have_ack ? TCP_ACK : 0)), 0, 0, 0, now_ms);
	(void)dst;
}

static struct net_tcp_pcb *find_pcb(struct net_stack *st, const net_u8 *src,
    net_u16 sport, net_u16 dport)
{
	int i;
	struct net_tcp_pcb *listener = 0;

	for (i = 0; i < NET_TCP_PCBS; i++) {
		struct net_tcp_pcb *p = &st->tcp[i];

		if (!p->in_use || p->state == NET_TCP_CLOSED)
			continue;
		if (p->lport == dport && p->rport == sport &&
		    net_memcmp(p->rip, src, 4) == 0 &&
		    p->state != NET_TCP_LISTEN)
			return p;
		if (p->state == NET_TCP_LISTEN && p->lport == dport && !listener)
			listener = p;
	}
	return listener;
}

static void tcp_ack_segment(struct net_stack *st, int idx, net_u32 ack,
    net_u16 window, net_u32 now_ms)
{
	struct net_tcp_pcb *p = &st->tcp[idx];

	if (p->state == NET_TCP_SYN_SENT) {
		if (ack == p->snd_nxt) {
			p->snd_una = ack;
			p->snd_wnd = window;
			p->state = NET_TCP_ESTABLISHED;
			p->retries = 0;
			p->last_tx_ms = now_ms;
			tcp_send_seg(st, idx, TCP_ACK, p->snd_nxt, p->rcv_nxt,
			    0, 0, now_ms);
		}
		return;
	}
	if (p->state == NET_TCP_SYN_RCVD) {
		if (ack == p->snd_nxt) {
			p->snd_una = ack;
			p->snd_wnd = window;
			p->state = NET_TCP_ESTABLISHED;
			p->retries = 0;
			p->last_tx_ms = now_ms;
		}
		return;
	}
	if (ack > p->snd_una && ack <= p->snd_nxt) {
		net_u32 acked = ack - p->snd_una;
		net_u16 data_acked;

		if (acked > p->snd_len)
			data_acked = p->snd_len;
		else
			data_acked = (net_u16)acked;
		if (data_acked > 0) {
			int rem = p->snd_len - data_acked;
			int i;

			for (i = 0; i < rem; i++)
				p->snd_buf[i] = p->snd_buf[i + data_acked];
			p->snd_len = (net_u16)rem;
		}
		p->snd_una = ack;
		p->snd_wnd = window;
		p->retries = 0;
		p->last_tx_ms = now_ms;
		p->rto_ms = TCP_RTO_MIN;
		/* FIN acknowledgement transitions. */
		if (p->fin_sent && p->snd_len == 0 && p->snd_una == p->snd_nxt) {
			if (p->state == NET_TCP_FIN_WAIT_1) {
				p->state = NET_TCP_FIN_WAIT_2;
			} else if (p->state == NET_TCP_CLOSING) {
				p->state = NET_TCP_TIME_WAIT;
				p->timewait_ms = now_ms;
			} else if (p->state == NET_TCP_LAST_ACK) {
				tcp_enter_closed(st, p, 0);
			}
		}
		if (p->fin_queued && !p->fin_sent && p->snd_len == 0) {
			p->fin_sent = 1;
			tcp_send_seg(st, idx, TCP_FIN | TCP_ACK, p->snd_nxt,
			    p->rcv_nxt, 0, 0, now_ms);
			p->snd_nxt++;
			p->last_tx_ms = now_ms;
			if (p->state == NET_TCP_ESTABLISHED)
				p->state = NET_TCP_FIN_WAIT_1;
		}
	}
}

static void tcp_input_seg(struct net_stack *st, int idx, const net_u8 *src,
    const net_u8 *dst, const net_u8 *seg, int len, net_u32 seq, net_u32 ack,
    net_u8 flags, net_u16 window, const net_u8 *data, int dlen, net_u32 now_ms)
{
	struct net_tcp_pcb *p = &st->tcp[idx];

	(void)src;
	(void)dst;
	(void)seg;
	(void)len;
	if (flags & TCP_RST) {
		tcp_enter_closed(st, p, 1);
		return;
	}
	if (flags & TCP_SYN) {
		if (p->state == NET_TCP_SYN_SENT) {
			if ((flags & TCP_ACK) && ack == p->snd_nxt) {
				p->rcv_nxt = seq + 1;
				tcp_ack_segment(st, idx, ack, window, now_ms);
			}
			return;
		}
		if (p->state == NET_TCP_SYN_RCVD) {
			if (seq + 1 == p->rcv_nxt) {
				/* Duplicate SYN: retransmit SYN-ACK. */
				tcp_send_seg(st, idx, TCP_SYN | TCP_ACK, p->iss,
				    p->rcv_nxt, 0, 0, now_ms);
			}
			if (flags & TCP_ACK)
				tcp_ack_segment(st, idx, ack, window, now_ms);
		}
		return;
	}
	if (flags & TCP_ACK)
		tcp_ack_segment(st, idx, ack, window, now_ms);

	if (p->state == NET_TCP_SYN_SENT || p->state == NET_TCP_SYN_RCVD)
		return;
	if (p->state == NET_TCP_CLOSED)
		return;

	if (flags & TCP_FIN)
		p->fin_recv = 1;

	/* Deliver in-order payload. */
	if (dlen > 0) {
		if (seq == p->rcv_nxt) {
			int avail = NET_TCP_RCVWND - (int)p->rx_len;
			int take = dlen;

			if (take > avail)
				take = 0;
			if (take > 0) {
				tcp_append_rx(p, data, take);
				p->rcv_nxt += (net_u32)take;
			}
		}
		/* Out-of-order data is dropped; the duplicate ACK triggers
		 * retransmission from the peer. */
		tcp_send_seg(st, idx, TCP_ACK, p->snd_nxt, p->rcv_nxt, 0, 0,
		    now_ms);
	} else if (flags & TCP_ACK) {
		/* Acknowledge pure ACKs only if we owe one (data/FIN handled
		 * below); keep the connection alive silently. */
	}

	if ((flags & TCP_FIN) && p->state != NET_TCP_CLOSED) {
		if (seq + (net_u32)dlen == p->rcv_nxt) {
			p->rcv_nxt++;
			p->rx_eof = 1;
			tcp_send_seg(st, idx, TCP_ACK, p->snd_nxt, p->rcv_nxt,
			    0, 0, now_ms);
			if (p->state == NET_TCP_ESTABLISHED) {
				p->state = NET_TCP_CLOSE_WAIT;
			} else if (p->state == NET_TCP_FIN_WAIT_1) {
				p->state = NET_TCP_CLOSING;
			} else if (p->state == NET_TCP_FIN_WAIT_2) {
				p->state = NET_TCP_TIME_WAIT;
				p->timewait_ms = now_ms;
			}
		}
	}
}

void net_tcp_input(struct net_stack *st, const net_u8 *src, const net_u8 *dst,
    const net_u8 *seg, int len, net_u32 now_ms)
{
	net_u16 sport, dport, window, csum;
	net_u32 seq, ack;
	int hlen, dlen;
	net_u8 flags;
	struct net_tcp_pcb *p;
	int idx;

	if (len < 20)
		return;
	hlen = (seg[12] >> 4) * 4;
	if (hlen < 20 || hlen > len)
		return;
	csum = tcp_csum_calc(src, dst, seg, len);
	if (csum != 0)
		return;
	sport = net_get16(seg);
	dport = net_get16(seg + 2);
	seq = net_get32(seg + 4);
	ack = net_get32(seg + 8);
	flags = seg[13];
	window = net_get16(seg + 14);
	dlen = len - hlen;
	st->stats.tcp_rx++;

	p = find_pcb(st, src, sport, dport);
	if (!p) {
		if (!(flags & TCP_RST)) {
			net_u32 rseq = (flags & TCP_ACK) ? ack : 0;
			net_u32 rack = seq + (net_u32)dlen +
			    ((flags & TCP_SYN) ? 1U : 0U) +
			    ((flags & TCP_FIN) ? 1U : 0U);
			tcp_send_rst(st, src, dst, sport, dport, rseq, rack,
			    (flags & TCP_ACK) != 0, now_ms);
		}
		return;
	}
	idx = (int)(p - st->tcp);

	if (p->state == NET_TCP_LISTEN) {
		struct net_tcp_pcb *child;
		int cidx;

		if ((flags & TCP_SYN) && !(flags & TCP_ACK) && !(flags & TCP_RST)) {
			/* ReUnix: never allocate a child that cannot be queued (#574). */
			if (p->accept_count >= 4)
				return;
			cidx = net_tcp_alloc(st);
			if (cidx < 0)
				return;
			child = &st->tcp[cidx];
			child->lport = p->lport;
			child->rport = sport;
			net_memcpy(child->rip, src, 4);
			net_memcpy(child->lip, dst, 4);
			child->iss = 0x20000000U + (net_u32)cidx * 65537U +
			    (net_u32)st->next_port++;
			child->snd_una = child->iss;
			child->snd_nxt = child->iss + 1;
			child->snd_wnd = window;
			child->rcv_nxt = seq + 1;
			child->state = NET_TCP_SYN_RCVD;
			child->parent = idx;
			child->mss = NET_TCP_MSS;
			child->snd_mss = NET_TCP_MSS;
			child->rto_ms = TCP_RTO_MIN;
			child->last_tx_ms = now_ms;
			p->accept_q[p->accept_count++] = (net_u16)cidx;
			tcp_send_seg(st, cidx, TCP_SYN | TCP_ACK, child->iss,
			    child->rcv_nxt, 0, 0, now_ms);
		}
		return;
	}
	tcp_input_seg(st, idx, src, dst, seg, len, seq, ack, flags, window,
	    seg + hlen, dlen, now_ms);
}

static void tcp_retransmit(struct net_stack *st, int idx, net_u32 now_ms)
{
	struct net_tcp_pcb *p = &st->tcp[idx];

	if (p->state == NET_TCP_SYN_SENT) {
		tcp_send_seg(st, idx, TCP_SYN, p->iss, 0, 0, 0, now_ms);
		return;
	}
	if (p->state == NET_TCP_SYN_RCVD) {
		tcp_send_seg(st, idx, TCP_SYN | TCP_ACK, p->iss, p->rcv_nxt,
		    0, 0, now_ms);
		return;
	}
	if (p->snd_len > 0) {
		int off = 0;

		while (off < (int)p->snd_len) {
			int n = p->snd_len - off;

			if (n > p->snd_mss)
				n = p->snd_mss;
			tcp_send_seg(st, idx, TCP_ACK | TCP_PSH,
			    p->snd_una + (net_u32)off, p->rcv_nxt,
			    p->snd_buf + off, n, now_ms);
			off += n;
		}
		st->stats.tcp_retrans++;
		return;
	}
	if (p->fin_sent && p->snd_una != p->snd_nxt) {
		tcp_send_seg(st, idx, TCP_FIN | TCP_ACK, p->snd_nxt - 1,
		    p->rcv_nxt, 0, 0, now_ms);
		st->stats.tcp_retrans++;
	}
}

void net_tcp_tick(struct net_stack *st, net_u32 now_ms)
{
	int i;

	for (i = 0; i < NET_TCP_PCBS; i++) {
		struct net_tcp_pcb *p = &st->tcp[i];

		if (!p->in_use || p->state == NET_TCP_CLOSED ||
		    p->state == NET_TCP_LISTEN)
			continue;
		if (p->state == NET_TCP_TIME_WAIT) {
			if (now_ms - p->timewait_ms > 2000U)
				tcp_enter_closed(st, p, 0);
			continue;
		}
		if (p->state == NET_TCP_ESTABLISHED && p->snd_len == 0 &&
		    !(p->fin_sent && p->snd_una != p->snd_nxt))
			continue;
		if (p->state == NET_TCP_CLOSE_WAIT)
			continue;
		if (p->state == NET_TCP_FIN_WAIT_1 && p->snd_len == 0 &&
		    p->snd_una == p->snd_nxt)
			continue;
		if (p->state == NET_TCP_FIN_WAIT_2)
			continue;
		if (now_ms - p->last_tx_ms < p->rto_ms)
			continue;
		if (p->retries >= TCP_MAX_RETRIES) {
			tcp_enter_closed(st, p, 1);
			continue;
		}
		p->retries++;
		p->rto_ms *= 2;
		p->last_tx_ms = now_ms;
		tcp_retransmit(st, i, now_ms);
	}
}
