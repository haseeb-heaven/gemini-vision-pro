/* ReUnix project code; not part of original Research Unix V7. */
/*
 * Kernel-side networking interfaces shared by the V7 socket layer,
 * the NE2000 ISA driver, and the portable protocol stack.
 */
#ifndef REUNIX_KERNEL_NET_H
#define REUNIX_KERNEL_NET_H

#include "../reunix/net_proto.h"

#define K_SOCK_RAW 3
#define K_SOCKOP_NETCONF 13
#define K_SOCKOP_NETSTATS 14
#define K_SOCKOP_NETARP 15
#define K_SOCKOP_NETROUTE 16

struct k_netconf {
	unsigned char ip[4];
	unsigned char mask[4];
	unsigned char gw[4];
	unsigned char mac[8];
	int up;
};

struct k_netstats {
	unsigned int rx_frames;
	unsigned int tx_frames;
	unsigned int rx_drop;
	unsigned int arp_req_tx;
	unsigned int arp_rep_tx;
	unsigned int ip_rx;
	unsigned int ip_tx;
	unsigned int ip_drop;
	unsigned int icmp_tx;
	unsigned int udp_tx;
	unsigned int udp_rx;
	unsigned int tcp_tx;
	unsigned int tcp_rx;
	unsigned int tcp_retrans;
};

struct k_arpentry {
	unsigned char ip[4];
	unsigned char mac[8];
	int valid;
};

struct k_routeentry {
	unsigned char dst[4];
	unsigned char mask[4];
	unsigned char gw[4];
	int valid;
};

/* net_kernel.c */
void net_kernel_init(void);
void net_clock_tick(void);
void net_kernel_poll(void);
unsigned int net_kernel_now_ms(void);
struct net_stack *net_kernel_stack(void);
int net_kernel_conf(struct k_netconf *c, int set);
void net_kernel_stats(struct k_netstats *s);
int net_kernel_arp_dump(struct k_arpentry *arr, int max);
int net_kernel_route_dump(struct k_routeentry *arr, int max);
void net_kernel_route_add(const struct k_routeentry *r);

/* net_ne2k.c */
int ne2k_init(void);
void ne2k_poll(void);
int ne2k_send(void *ctx, const net_u8 *frame, int len);
const unsigned char *ne2k_mac(void);

/* net_inet.c: AF_INET socket operations for sys_socket.c */
int net_inet_create(int type, int proto);
void net_inet_close(int id);
int net_inet_bind(int id, const char *path);
int net_inet_listen(int id);
int net_inet_accept(int id);
int net_inet_connect(int id, const char *path);
int net_inet_send(int id, caddr_t ubuf, int len);
int net_inet_recv(int id, caddr_t ubuf, int len);
int net_inet_sendto(int id, caddr_t ubuf, int len, const char *path);
int net_inet_recvfrom(int id, caddr_t ubuf, int len, char *from,
    int fromlen);
int net_inet_shutdown(int id, int how);
int net_inet_set_nonblock(int id, int on);
int net_inet_set_sndtimeo(int id, int ms);
int net_inet_getname(int id, char *out, int outlen, int peer);
short net_inet_poll_ready(int id, short events);
int net_inet_is_netpath(const char *path);

#endif
