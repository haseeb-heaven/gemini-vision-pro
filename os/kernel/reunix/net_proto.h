/* ReUnix project code; not part of original Research Unix V7. */
/*
 * Portable IPv4 network stack interface: Ethernet, ARP, IPv4, ICMP, UDP, TCP.
 * No dynamic allocation; all state lives in struct net_stack.
 */
#ifndef REUNIX_NET_PROTO_H
#define REUNIX_NET_PROTO_H

#include "net_types.h"

#define NET_MTU         1500
#define NET_FRAME_MAX   1518
#define NET_ARP_TABLE   8
#define NET_ARP_PENDING 4
#define NET_ROUTES      8
#define NET_TCP_PCBS    16
#define NET_UDP_PCBS    8
#define NET_RAW_PCBS    4

#define NET_IPPROTO_ICMP 1
#define NET_IPPROTO_TCP  6
#define NET_IPPROTO_UDP  17

#define NET_ETH_IPV4     0x0800
#define NET_ETH_ARP      0x0806

#define NET_TCP_MSS      536
#define NET_TCP_RXBUF    2048
#define NET_TCP_SNDBUF   2048
#define NET_TCP_RCVWND   2048

#define NET_UDP_QLEN     4
#define NET_UDP_QMAX     512
#define NET_RAW_QLEN     4
#define NET_RAW_QMAX     512

/* IPv4 reassembly: fixed slots, no heap allocation. */
#define NET_REASM_SLOTS  2
#define NET_REASM_MAX    2048
#define NET_REASM_FRAGS  8
#define NET_REASM_TTL_MS 30000U
#define NET_IP_MAX_SEND  NET_REASM_MAX

/* TCP states */
#define NET_TCP_CLOSED      0
#define NET_TCP_LISTEN      1
#define NET_TCP_SYN_SENT    2
#define NET_TCP_SYN_RCVD    3
#define NET_TCP_ESTABLISHED 4
#define NET_TCP_FIN_WAIT_1  5
#define NET_TCP_FIN_WAIT_2  6
#define NET_TCP_CLOSE_WAIT  7
#define NET_TCP_CLOSING     8
#define NET_TCP_LAST_ACK    9
#define NET_TCP_TIME_WAIT   10

typedef int (*net_send_fn)(void *ctx, const net_u8 *frame, int len);

struct net_if {
	int up;
	net_u8 mac[6];
	net_send_fn send;
	void *ctx;
};

struct net_arp_entry {
	int valid;
	net_u8 ip[4];
	net_u8 mac[6];
	net_u32 stamp_ms;
};

struct net_arp_pending {
	int valid;
	net_u8 next_hop[4];
	net_u16 len;
	net_u8 frame[NET_FRAME_MAX];
};

struct net_route {
	int valid;
	net_u8 dst[4];
	net_u8 mask[4];
	net_u8 gw[4];
};

struct net_udp_q {
	net_u8 src[4];
	net_u16 sport;
	net_u16 len;
	net_u8 data[NET_UDP_QMAX];
};

struct net_udp_pcb {
	int in_use;
	net_u16 lport;
	net_u8 rx_ip[4];
	net_u16 rx_port;
	int unread;
	int qhead;
	int qcount;
	struct net_udp_q q[NET_UDP_QLEN];
};

struct net_raw_q {
	net_u8 src[4];
	net_u16 len;
	net_u8 data[NET_RAW_QMAX];
};

struct net_raw_pcb {
	int in_use;
	int proto;
	int unread;
	int qhead;
	int qcount;
	struct net_raw_q q[NET_RAW_QLEN];
};

struct net_reasm_frag {
	int off;
	int len;
};

struct net_reasm {
	int in_use;
	net_u8 src[4];
	net_u8 dst[4];
	net_u16 id;
	net_u8 proto;
	net_u32 stamp_ms;
	int total;
	int got_len;
	int nfrags;
	struct net_reasm_frag frags[NET_REASM_FRAGS];
	net_u8 data[NET_REASM_MAX];
};

struct net_tcp_pcb {
	int in_use;
	int state;
	net_u16 lport;
	net_u16 rport;
	net_u8 rip[4];
	net_u8 lip[4];
	net_u32 snd_una;
	net_u32 snd_nxt;
	net_u32 snd_wnd;
	net_u32 rcv_nxt;
	net_u32 iss;
	net_u16 mss;
	net_u16 rx_head;
	net_u16 rx_tail;
	net_u16 rx_len;
	net_u8 rx[NET_TCP_RXBUF];
	net_u8 snd_buf[NET_TCP_SNDBUF];
	net_u16 snd_base;
	net_u16 snd_len;
	net_u16 snd_mss;
	net_u32 last_tx_ms;
	net_u32 rto_ms;
	int retries;
	int fin_queued;
	int fin_sent;
	int fin_recv;
	int rx_eof;
	int reset;
	int listener;
	int parent;
	int accept_ready;
	int accepted;
	net_u16 accept_q[4];
	int accept_count;
	net_u32 timewait_ms;
};

struct net_stats {
	net_u32 rx_frames;
	net_u32 tx_frames;
	net_u32 rx_drop;
	net_u32 arp_req_tx;
	net_u32 arp_rep_tx;
	net_u32 ip_rx;
	net_u32 ip_tx;
	net_u32 ip_drop;
	net_u32 icmp_tx;
	net_u32 udp_tx;
	net_u32 udp_rx;
	net_u32 tcp_tx;
	net_u32 tcp_rx;
	net_u32 tcp_retrans;
	net_u32 ip_frag_rx;
	net_u32 ip_frag_tx;
	net_u32 ip_reasm_ok;
	net_u32 ip_reasm_fail;
};

struct net_stack {
	net_u8 ip[4];
	net_u8 mask[4];
	net_u8 gw[4];
	net_u8 mac[6];
	struct net_if nif;
	struct net_arp_entry arp[NET_ARP_TABLE];
	struct net_arp_pending pending[NET_ARP_PENDING];
	struct net_route routes[NET_ROUTES];
	struct net_udp_pcb udp[NET_UDP_PCBS];
	struct net_raw_pcb raw[NET_RAW_PCBS];
	struct net_tcp_pcb tcp[NET_TCP_PCBS];
	struct net_reasm reasm[NET_REASM_SLOTS];
	struct net_stats stats;
	net_u32 ip_id;
	net_u16 next_port;
	net_u8 txbuf[NET_FRAME_MAX];
};

/* net_core.c */
void net_stack_init(struct net_stack *st, const net_u8 *mac);
void net_if_set(struct net_stack *st, net_send_fn send, void *ctx, const net_u8 *mac);
void net_set_addr(struct net_stack *st, const net_u8 *ip, const net_u8 *mask,
    const net_u8 *gw);
void net_route_clear(struct net_stack *st);
int net_route_add(struct net_stack *st, const net_u8 *dst, const net_u8 *mask,
    const net_u8 *gw);
int net_route_lookup(struct net_stack *st, const net_u8 *dst, net_u8 *nexthop);
net_u16 net_csum(const void *data, int len);
net_u16 net_csum_add(net_u16 sum, const void *data, int len);
net_u16 net_csum_finish(net_u16 sum);
int net_stack_input(struct net_stack *st, const net_u8 *frame, int len,
    net_u32 now_ms);
void net_stack_tick(struct net_stack *st, net_u32 now_ms);
int net_arp_lookup(struct net_stack *st, const net_u8 *ip, net_u8 *mac);
int net_send_ip(struct net_stack *st, const net_u8 *dst, net_u8 proto,
    const net_u8 *payload, int len, net_u32 now_ms);
int net_udp_alloc(struct net_stack *st);
void net_udp_free(struct net_stack *st, int idx);
int net_udp_bind(struct net_stack *st, int idx, net_u16 port);
int net_udp_send(struct net_stack *st, int idx, net_u16 sport,
    const net_u8 *dst, net_u16 dport, const net_u8 *data, int len,
    net_u32 now_ms);
int net_udp_recv(struct net_stack *st, int idx, net_u8 *srcip,
    net_u16 *sport, net_u8 *buf, int maxlen);
int net_raw_alloc(struct net_stack *st, int proto);
void net_raw_free(struct net_stack *st, int idx);
int net_raw_send(struct net_stack *st, int idx, const net_u8 *dst,
    const net_u8 *data, int len, net_u32 now_ms);
int net_raw_recv(struct net_stack *st, int idx, net_u8 *srcip,
    net_u8 *buf, int maxlen);

/* net_tcp.c */
int net_tcp_alloc(struct net_stack *st);
void net_tcp_free(struct net_stack *st, int idx);
int net_tcp_bind(struct net_stack *st, int idx, const net_u8 *ip, net_u16 port);
int net_tcp_listen(struct net_stack *st, int idx);
int net_tcp_connect(struct net_stack *st, int idx, const net_u8 *dst,
    net_u16 dport, net_u32 now_ms);
int net_tcp_accept(struct net_stack *st, int idx);
int net_tcp_send(struct net_stack *st, int idx, const net_u8 *data, int len,
    net_u32 now_ms);
int net_tcp_recv(struct net_stack *st, int idx, net_u8 *buf, int maxlen);
int net_tcp_close(struct net_stack *st, int idx, net_u32 now_ms);
int net_tcp_state(struct net_stack *st, int idx);
int net_tcp_local_port(struct net_stack *st, int idx);
void net_tcp_input(struct net_stack *st, const net_u8 *src, const net_u8 *dst,
    const net_u8 *seg, int len, net_u32 now_ms);
void net_tcp_tick(struct net_stack *st, net_u32 now_ms);

#endif
