/* ReUnix project code; not part of original Research Unix V7. */
/*
 * Host unit tests for the portable ReUnix network stack:
 * checksums, routing, Ethernet/ARP, ICMP echo, UDP, and TCP (handshake,
 * bidirectional reliable transfer, retransmission, and close).
 */
#include <stdio.h>
#include <string.h>
#include "net_proto.h"

static int failures;
static int checks;

#define CHECK(cond, msg) do { \
	checks++; \
	if (!(cond)) { \
		printf("FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__); \
		failures++; \
	} \
} while (0)

static struct net_stack A, B;
static net_u32 sim_now = 1000;
static int drop_data_once;

static int wire_a_to_b(void *ctx, const net_u8 *f, int len)
{
	(void)ctx;
	if (drop_data_once && len > 54 && net_get16(f + 12) == NET_ETH_IPV4 &&
	    f[23] == NET_IPPROTO_TCP && len > 14 + 20 + 20 + 4) {
		drop_data_once = 0;
		return len;
	}
	return net_stack_input(&B, f, len, sim_now);
}

static int wire_b_to_a(void *ctx, const net_u8 *f, int len)
{
	(void)ctx;
	return net_stack_input(&A, f, len, sim_now);
}

static const net_u8 ip_a[4] = { 10, 0, 0, 1 };
static const net_u8 ip_b[4] = { 10, 0, 0, 2 };
static const net_u8 mask24[4] = { 255, 255, 255, 0 };
static const net_u8 zero4[4] = { 0, 0, 0, 0 };
static const net_u8 mac_a[6] = { 0x02, 0, 0, 0, 0, 1 };
static const net_u8 mac_b[6] = { 0x02, 0, 0, 0, 0, 2 };

static void test_checksum(void)
{
	static const net_u8 hdr[20] = {
		0x45, 0x00, 0x00, 0x73, 0x00, 0x00, 0x40, 0x00,
		0x40, 0x11, 0x00, 0x00, 0xc0, 0xa8, 0x00, 0x01,
		0xc0, 0xa8, 0x00, 0xc7
	};
	net_u8 copy[20];
	net_u16 c;

	c = net_csum(hdr, 20);
	CHECK(c == 0xb861, "IPv4 header checksum matches RFC 1071 example");
	memcpy(copy, hdr, 20);
	net_put16(copy + 10, c);
	CHECK(net_csum(copy, 20) == 0, "IPv4 header checksum verifies to zero");
	/* Odd-length checksum is padded with zero byte. */
	{
		static const net_u8 odd[3] = { 0x01, 0x02, 0x03 };
		static const net_u8 evn[4] = { 0x01, 0x02, 0x03, 0x00 };
		CHECK(net_csum(odd, 3) == net_csum(evn, 4), "odd length padded");
	}
}

static void test_routing(void)
{
	net_u8 nh[4];
	static const net_u8 far_ip[4] = { 192, 168, 5, 5 };
	static const net_u8 lan2[4] = { 192, 168, 0, 0 };
	static const net_u8 mask16[4] = { 255, 255, 0, 0 };
	static const net_u8 gw2[4] = { 10, 0, 0, 254 };
	static const net_u8 near2[4] = { 192, 168, 9, 9 };

	CHECK(net_route_lookup(&A, ip_b, nh) == 1 && memcmp(nh, ip_b, 4) == 0,
	    "on-link route selects destination directly");
	CHECK(net_route_lookup(&A, far_ip, nh) == 1 &&
	    memcmp(nh, A.gw, 4) == 0, "default route selects gateway");
	CHECK(net_route_add(&A, lan2, mask16, gw2) == 0, "add route");
	CHECK(net_route_lookup(&A, far_ip, nh) == 1 &&
	    memcmp(nh, gw2, 4) == 0, "longest prefix route wins");
	CHECK(net_route_lookup(&A, near2, nh) == 1 &&
	    memcmp(nh, gw2, 4) == 0, "second prefix route works");
	net_route_clear(&A);
	net_set_addr(&A, ip_a, mask24, zero4);
	CHECK(net_route_lookup(&A, far_ip, nh) == 0,
	    "unreachable destination has no route");
}

static void build_udp_frame(net_u8 *frame, const net_u8 *srcip,
    const net_u8 *dstip, net_u16 sport, net_u16 dport, const net_u8 *data,
    int dlen, int corrupt_csum)
{
	net_u8 *ip = frame + 14;
	net_u8 *udp = ip + 20;
	net_u8 ph[12];
	net_u16 s;

	memset(frame, 0, 14 + 20 + 8 + dlen);
	memcpy(frame, mac_b, 6);
	memcpy(frame + 6, mac_a, 6);
	net_put16(frame + 12, NET_ETH_IPV4);
	ip[0] = 0x45;
	net_put16(ip + 2, (net_u16)(20 + 8 + dlen));
	ip[8] = 64;
	ip[9] = NET_IPPROTO_UDP;
	memcpy(ip + 12, srcip, 4);
	memcpy(ip + 16, dstip, 4);
	net_put16(ip + 10, net_csum(ip, 20));
	net_put16(udp, sport);
	net_put16(udp + 2, dport);
	net_put16(udp + 4, (net_u16)(8 + dlen));
	memcpy(udp + 8, data, dlen);
	memcpy(ph, srcip, 4);
	memcpy(ph + 4, dstip, 4);
	ph[8] = 0;
	ph[9] = NET_IPPROTO_UDP;
	net_put16(ph + 10, (net_u16)(8 + dlen));
	s = net_csum_add(0, ph, 12);
	s = net_csum_add(s, udp, 8 + dlen);
	s = net_csum_finish(s);
	if (s == 0)
		s = 0xffff;
	if (corrupt_csum)
		s ^= 0x00ff;
	net_put16(udp + 6, s);
}

static void test_arp_icmp(void)
{
	net_u8 echo[32];
	net_u8 reply[64];
	net_u8 src[4];
	int r;
	int ridx;
	int i;

	ridx = net_raw_alloc(&A, NET_IPPROTO_ICMP);
	CHECK(ridx >= 0, "raw ICMP socket allocated");
	memset(echo, 0, sizeof(echo));
	echo[0] = 8;
	echo[1] = 0;
	net_put16(echo + 4, 0x1234);
	net_put16(echo + 6, 7);
	memcpy(echo + 8, "reunix-ping", 11);
	net_put16(echo + 2, net_csum(echo, 19));
	r = net_raw_send(&A, ridx, ip_b, echo, 19, sim_now);
	CHECK(r >= 0, "ICMP echo request sent");
	CHECK(A.stats.arp_req_tx >= 1, "ARP request issued for unknown host");
	CHECK(B.stats.arp_rep_tx >= 1, "peer answered ARP request");
	{
		net_u8 mac[6];
		CHECK(net_arp_lookup(&A, ip_b, mac) == 1 &&
		    memcmp(mac, mac_b, 6) == 0, "ARP cache learned peer MAC");
	}
	CHECK(B.stats.ip_rx >= 1, "peer received IP packet");
	r = net_raw_recv(&A, ridx, src, reply, sizeof(reply));
	CHECK(r == 19, "echo reply delivered to raw socket");
	if (r == 19) {
		CHECK(reply[0] == 0 && net_get16(reply + 4) == 0x1234 &&
		    net_get16(reply + 6) == 7 && memcmp(reply + 8, "reunix-ping", 11) == 0,
		    "echo reply echoes id, seq, payload");
		CHECK(net_csum(reply, 19) == 0, "echo reply checksum valid");
		CHECK(memcmp(src, ip_b, 4) == 0, "echo reply source address");
	}
	net_raw_free(&A, ridx);
	(void)i;
}

static void test_udp(void)
{
	int ua, ub;
	net_u8 src[4];
	net_u16 sport = 0;
	net_u8 buf[64];
	int n;
	net_u8 frame[128];
	net_u8 junk[16];

	ua = net_udp_alloc(&A);
	ub = net_udp_alloc(&B);
	CHECK(ua >= 0 && ub >= 0, "UDP pcbs allocated");
	CHECK(net_udp_bind(&A, ua, 5000) == 5000, "UDP bind A");
	CHECK(net_udp_bind(&B, ub, 6000) == 6000, "UDP bind B");
	n = net_udp_send(&A, ua, 5000, ip_b, 6000, (const net_u8 *)"udp-hello", 9,
	    sim_now);
	CHECK(n >= 0, "UDP sendto");
	n = net_udp_recv(&B, ub, src, &sport, buf, sizeof(buf));
	CHECK(n == 9 && memcmp(buf, "udp-hello", 9) == 0, "UDP payload received");
	CHECK(memcmp(src, ip_a, 4) == 0 && sport == 5000, "UDP source metadata");
	n = net_udp_send(&B, ub, 6000, ip_a, 5000, (const net_u8 *)"udp-reply", 9,
	    sim_now);
	CHECK(n >= 0, "UDP reply sent");
	n = net_udp_recv(&A, ua, src, &sport, buf, sizeof(buf));
	CHECK(n == 9 && memcmp(buf, "udp-reply", 9) == 0, "UDP reply received");
	CHECK(sport == 6000, "UDP reply source port");

	/* Corrupted checksum must be dropped. */
	build_udp_frame(frame, ip_a, ip_b, 5000, 6000, junk, 0, 1);
	CHECK(net_stack_input(&B, frame, 14 + 20 + 8, sim_now) == 0,
	    "frame accepted for parsing");
	n = net_udp_recv(&B, ub, src, &sport, buf, sizeof(buf));
	CHECK(n == -1, "UDP datagram with bad checksum dropped");
	/* Valid checksum frame is accepted. */
	build_udp_frame(frame, ip_a, ip_b, 5000, 6000, (const net_u8 *)"ok", 2, 0);
	net_stack_input(&B, frame, 14 + 20 + 8 + 2, sim_now);
	n = net_udp_recv(&B, ub, src, &sport, buf, sizeof(buf));
	CHECK(n == 2 && memcmp(buf, "ok", 2) == 0, "UDP frame with valid checksum accepted");
	net_udp_free(&A, ua);
	net_udp_free(&B, ub);
}

static void test_tcp(void)
{
	int ca, lb, srv;
	int i;
	net_u8 data[1500];
	net_u8 got[1500];
	int n;
	int total;

	ca = net_tcp_alloc(&A);
	lb = net_tcp_alloc(&B);
	CHECK(ca >= 0 && lb >= 0, "TCP pcbs allocated");
	CHECK(net_tcp_bind(&B, lb, ip_b, 8080) == 0, "TCP bind");
	CHECK(net_tcp_listen(&B, lb) == 0, "TCP listen");
	CHECK(net_tcp_connect(&A, ca, ip_b, 8080, sim_now) == 0, "TCP connect sends SYN");
	CHECK(net_tcp_state(&A, ca) == NET_TCP_ESTABLISHED,
	    "client reaches ESTABLISHED after SYN/SYN-ACK/ACK");
	srv = net_tcp_accept(&B, lb);
	CHECK(srv >= 0, "server accepts connection");
	CHECK(net_tcp_state(&B, srv) == NET_TCP_ESTABLISHED,
	    "accepted socket reaches ESTABLISHED");

	for (i = 0; i < (int)sizeof(data); i++)
		data[i] = (net_u8)(i * 7 + 3);
	n = net_tcp_send(&A, ca, data, (int)sizeof(data), sim_now);
	CHECK(n == (int)sizeof(data), "TCP client buffered 1500 bytes");
	CHECK(A.tcp[ca].snd_len == 0, "all client data acknowledged");
	total = 0;
	while (total < (int)sizeof(data)) {
		n = net_tcp_recv(&B, srv, got + total, (int)sizeof(got) - total);
		if (n <= 0)
			break;
		total += n;
	}
	CHECK(total == (int)sizeof(data), "server received all 1500 bytes");
	CHECK(memcmp(data, got, sizeof(data)) == 0, "server data matches");

	n = net_tcp_send(&B, srv, data, 700, sim_now);
	CHECK(n == 700, "server sent 700 bytes");
	total = 0;
	while (total < 700) {
		n = net_tcp_recv(&A, ca, got + total, 700 - total);
		if (n <= 0)
			break;
		total += n;
	}
	CHECK(total == 700 && memcmp(data, got, 700) == 0,
	    "client received server data");

	/* Reliable transfer with one dropped data segment. */
	drop_data_once = 1;
	n = net_tcp_send(&A, ca, (const net_u8 *)"RETRANSMIT-ME", 13, sim_now);
	CHECK(n == 13, "send during retransmission test");
	CHECK(B.tcp[srv].rx_len == 0, "dropped segment not delivered yet");
	sim_now += 400;
	net_stack_tick(&A, sim_now);
	CHECK(A.stats.tcp_retrans >= 1, "TCP retransmission occurred");
	n = net_tcp_recv(&B, srv, got, sizeof(got));
	CHECK(n == 13 && memcmp(got, "RETRANSMIT-ME", 13) == 0,
	    "retransmitted segment delivered correctly");
	CHECK(A.tcp[ca].snd_len == 0, "retransmitted data acknowledged");

	/* Graceful close from both sides. */
	CHECK(net_tcp_close(&A, ca, sim_now) == 0, "client close");
	CHECK(net_tcp_state(&A, ca) == NET_TCP_FIN_WAIT_2,
	    "client FIN acknowledged -> FIN_WAIT_2");
	CHECK(net_tcp_state(&B, srv) == NET_TCP_CLOSE_WAIT,
	    "server entered CLOSE_WAIT");
	CHECK(net_tcp_recv(&B, srv, got, sizeof(got)) == 0,
	    "server recv reports EOF after FIN");
	CHECK(net_tcp_close(&B, srv, sim_now) == 0, "server close");
	CHECK(net_tcp_state(&A, ca) == NET_TCP_TIME_WAIT,
	    "client entered TIME_WAIT after final FIN");
	CHECK(net_tcp_state(&B, srv) == NET_TCP_CLOSED,
	    "server connection closed");
	sim_now += 2500;
	net_stack_tick(&A, sim_now);
	CHECK(net_tcp_state(&A, ca) == NET_TCP_CLOSED,
	    "client left TIME_WAIT after timeout");
	net_tcp_free(&A, ca);
	net_tcp_free(&B, srv);
	net_tcp_free(&B, lb);
}

static void test_malformed(void)
{
	net_u8 junk[64];

	memset(junk, 0, sizeof(junk));
	CHECK(net_stack_input(&A, junk, 5, sim_now) < 0, "short frame rejected");
	/* IPv4 header with bad version. */
	junk[12] = 0x08;
	junk[13] = 0x00;
	junk[14] = 0x65;
	junk[18] = 40;
	net_stack_input(&A, junk, 34, sim_now);
	CHECK(A.stats.ip_drop > 0, "bad IPv4 version dropped");
}

static void test_malformed_extended(void)
{
	net_u8 frame[128];
	net_u8 junk[64];
	net_u32 drops;

	memset(junk, 0, sizeof(junk));
	net_put16(junk + 12, NET_ETH_ARP);
	CHECK(net_stack_input(&A, junk, 20, sim_now) == 0,
	    "short ARP frame accepted for parsing and ignored");

	/* IPv4 header with too-small IHL. */
	memset(frame, 0, sizeof(frame));
	memcpy(frame, mac_a, 6);
	memcpy(frame + 6, mac_b, 6);
	net_put16(frame + 12, NET_ETH_IPV4);
	frame[14] = 0x44;
	net_put16(frame + 16, 40);
	net_stack_input(&A, frame, 14 + 40, sim_now);
	drops = A.stats.ip_drop;
	net_stack_input(&A, frame, 14 + 40, sim_now);
	CHECK(A.stats.ip_drop > drops, "IPv4 IHL below 20 dropped");

	/* IPv4 header checksum corruption. */
	memset(frame, 0, sizeof(frame));
	memcpy(frame, mac_a, 6);
	memcpy(frame + 6, mac_b, 6);
	net_put16(frame + 12, NET_ETH_IPV4);
	frame[14] = 0x45;
	net_put16(frame + 16, 20);
	frame[22] = 64;
	frame[23] = NET_IPPROTO_UDP;
	memcpy(frame + 26, ip_b, 4);
	memcpy(frame + 30, ip_a, 4);
	net_put16(frame + 24, 0xdead);
	drops = A.stats.ip_drop;
	net_stack_input(&A, frame, 14 + 20, sim_now);
	CHECK(A.stats.ip_drop > drops, "bad IPv4 header checksum dropped");

	/* Fragmented datagrams are dropped without reassembly. */
	{
		int pos = 14;
		net_u8 *ip = frame + pos;
		int total = 20 + 8;

		memset(frame, 0, sizeof(frame));
		memcpy(frame, mac_a, 6);
		memcpy(frame + 6, mac_b, 6);
		net_put16(frame + 12, NET_ETH_IPV4);
		ip[0] = 0x45;
		net_put16(ip + 2, (net_u16)total);
		net_put16(ip + 6, 0x2000);
		ip[8] = 64;
		ip[9] = NET_IPPROTO_UDP;
		memcpy(ip + 12, ip_b, 4);
		memcpy(ip + 16, ip_a, 4);
		net_put16(ip + 10, net_csum(ip, 20));
		net_put16(ip + 20, 4000);
		net_put16(ip + 22, 5000);
		net_put16(ip + 24, 8);
		net_put16(ip + 26, 0);
		drops = A.stats.ip_drop;
		net_stack_input(&A, frame, 14 + total, sim_now);
		CHECK(A.stats.ip_drop > drops, "fragmented IPv4 datagram dropped");
	}

	/* Truncated UDP length field. */
	{
		int total = 20 + 8;
		net_u8 *ip = frame + 14;

		memset(frame, 0, sizeof(frame));
		memcpy(frame, mac_a, 6);
		memcpy(frame + 6, mac_b, 6);
		net_put16(frame + 12, NET_ETH_IPV4);
		ip[0] = 0x45;
		net_put16(ip + 2, (net_u16)total);
		ip[8] = 64;
		ip[9] = NET_IPPROTO_UDP;
		memcpy(ip + 12, ip_b, 4);
		memcpy(ip + 16, ip_a, 4);
		net_put16(ip + 10, net_csum(ip, 20));
		net_put16(ip + 20, 4000);
		net_put16(ip + 22, 5000);
		net_put16(ip + 24, 4);
		net_put16(ip + 26, 0);
		CHECK(net_stack_input(&A, frame, 14 + total, sim_now) == 0,
		    "truncated UDP length handled without crash");
	}

	/* TCP segment with an invalid data offset. */
	{
		int total = 20 + 20;
		net_u8 *ip = frame + 14;
		net_u8 *tcp = ip + 20;

		memset(frame, 0, sizeof(frame));
		memcpy(frame, mac_a, 6);
		memcpy(frame + 6, mac_b, 6);
		net_put16(frame + 12, NET_ETH_IPV4);
		ip[0] = 0x45;
		net_put16(ip + 2, (net_u16)total);
		ip[8] = 64;
		ip[9] = NET_IPPROTO_TCP;
		memcpy(ip + 12, ip_b, 4);
		memcpy(ip + 16, ip_a, 4);
		net_put16(ip + 10, net_csum(ip, 20));
		net_put16(tcp, 4000);
		net_put16(tcp + 2, 5000);
		net_put16(tcp + 12, 0x4000);
		tcp[12] = 0x40;
		CHECK(net_stack_input(&A, frame, 14 + total, sim_now) == 0,
		    "TCP segment with invalid offset handled without crash");
	}

	/* Interface with no sender drops transmit attempts. */
	{
		net_u8 bcast[4] = { 255, 255, 255, 255 };
		struct net_stack local;

		net_stack_init(&local, mac_a);
		net_set_addr(&local, ip_a, mask24, zero4);
		CHECK(net_send_ip(&local, bcast, NET_IPPROTO_UDP,
		    (const net_u8 *)"x", 1, sim_now) < 0,
		    "broadcast send fails while interface down");
		net_if_set(&local, wire_a_to_b, 0, mac_a);
		CHECK(net_send_ip(&local, bcast, NET_IPPROTO_UDP,
		    (const net_u8 *)"x", 1, sim_now) >= 0,
		    "broadcast send works after interface up");
	}
}

static void test_resources(void)
{
	struct net_stack R;
	net_u8 nh[4];
	net_u8 bcast[4] = { 255, 255, 255, 255 };
	int i;
	int n;
	int count;
	static const net_u8 mask16[4] = { 255, 255, 0, 0 };
	static const net_u8 gw[4] = { 10, 0, 0, 254 };
	net_u8 frame[128];

	net_stack_init(&R, mac_a);
	net_if_set(&R, wire_a_to_b, 0, mac_a);
	net_set_addr(&R, ip_a, mask24, gw);

	n = 0;
	for (i = 0; i < 64; i++) {
		if (net_udp_alloc(&R) < 0)
			break;
		n++;
	}
	CHECK(n == NET_UDP_PCBS, "UDP pcb pool bounded");
	net_udp_free(&R, 0);
	CHECK(net_udp_alloc(&R) >= 0, "UDP pcb reusable after free");

	n = 0;
	for (i = 0; i < 64; i++) {
		if (net_tcp_alloc(&R) < 0)
			break;
		n++;
	}
	CHECK(n == NET_TCP_PCBS, "TCP pcb pool bounded");
	net_tcp_free(&R, 0);

	n = 0;
	for (i = 0; i < 64; i++) {
		if (net_raw_alloc(&R, NET_IPPROTO_ICMP) < 0)
			break;
		n++;
	}
	CHECK(n == NET_RAW_PCBS, "raw pcb pool bounded");
	net_raw_free(&R, 0);

	net_route_clear(&R);
	for (i = 0; i < NET_ROUTES; i++) {
		net_u8 d[4];

		d[0] = 172;
		d[1] = (net_u8)(16 + i);
		d[2] = 0;
		d[3] = 0;
		CHECK(net_route_add(&R, d, mask16, gw) == 0, "route table fill");
	}
	{
		net_u8 d[4] = { 172, 99, 0, 0 };
		net_u8 known[4] = { 172, 16, 5, 5 };

		CHECK(net_route_add(&R, d, mask16, gw) == -1,
		    "route table rejects overflow entry");
		CHECK(net_route_lookup(&R, known, nh) == 1 &&
		    memcmp(nh, gw, 4) == 0, "route lookup still works at capacity");
	}

	CHECK(net_send_ip(&R, bcast, NET_IPPROTO_UDP,
	    (const net_u8 *)"x", 1, sim_now) >= 0, "broadcast send path");

	{
		int ub = net_udp_alloc(&B);
		int sport = 0;
		net_u8 src[4];
		net_u8 buf[16];

		CHECK(ub >= 0 && net_udp_bind(&B, ub, 6001) == 6001,
		    "UDP queue test socket");
		for (i = 0; i < NET_UDP_QLEN + 2; i++) {
			build_udp_frame(frame, ip_a, ip_b, 5000, 6001,
			    (const net_u8 *)"q", 1, 0);
			net_stack_input(&B, frame, 14 + 20 + 8 + 1, sim_now);
		}
		count = 0;
		while (net_udp_recv(&B, ub, src, (net_u16 *)&sport, buf,
		    (int)sizeof(buf)) >= 0)
			count++;
		CHECK(count == NET_UDP_QLEN, "UDP receive queue depth bounded");
		net_udp_free(&B, ub);
	}
}

static void test_tcp_refused(void)
{
	int ca = net_tcp_alloc(&A);

	CHECK(ca >= 0, "TCP refused pcb allocated");
	if (ca < 0)
		return;
	CHECK(net_tcp_connect(&A, ca, ip_b, 9999, sim_now) == 0,
	    "TCP SYN to closed port sent");
	CHECK(net_tcp_state(&A, ca) == NET_TCP_CLOSED,
	    "TCP RST returns client to CLOSED");
	net_tcp_free(&A, ca);
}

int main(void)
{
	net_u8 gw[4] = { 10, 0, 0, 254 };

	net_stack_init(&A, mac_a);
	net_stack_init(&B, mac_b);
	net_if_set(&A, wire_a_to_b, 0, mac_a);
	net_if_set(&B, wire_b_to_a, 0, mac_b);
	net_set_addr(&A, ip_a, mask24, gw);
	net_set_addr(&B, ip_b, mask24, gw);
	/* Fixed deterministic ARP caches would hide the ARP test; keep empty. */

	test_checksum();
	test_routing();
	test_arp_icmp();
	test_udp();
	test_tcp();
	test_malformed();
	test_malformed_extended();
	test_resources();
	test_tcp_refused();

	if (failures) {
		printf("REUNIX_NET_TESTS_FAILED failures=%d checks=%d\n", failures, checks);
		return 1;
	}
	printf("REUNIX_NET_TESTS_OK checks=%d\n", checks);
	return 0;
}
