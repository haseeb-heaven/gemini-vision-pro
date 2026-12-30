/* ReUnix project code; not part of original Research Unix V7. */
/*
 * AF_INET socket operations for the real network stack. Invoked from
 * os/kernel/sys/sys_socket.c when a socket address uses the "net:" encoding
 * ("net:a.b.c.d:port"). Loopback addresses keep using the legacy inet: path.
 * All blocking waits poll the NIC and yield with a two-tick timeout.
 */
#include "../h/param.h"
#include "../h/systm.h"
#include "../h/dir.h"
#include "../h/user.h"
#include "../h/proc.h"
#include "../h/file.h"
#include "net_proto.h"
#include "../h/net.h"

#define INET_MAX     16
#define ERR_TIMEDOUT 110
#define ERR_CONNREF   111
#define ERR_NOTCONN   107
#define ERR_DESTADDR  89
#define ERR_INPROGRESS 115

#define ST_CLOSED 0
#define ST_BOUND  1
#define ST_LISTEN 2
#define ST_OPEN   3

struct kinet {
	int in_use;
	int type;
	int proto;
	int net_idx;
	int state;
	int shut_rd;
	int shut_wr;
	int nonblock;
	int sndtimeo_ms;
	int connecting;
	unsigned char lip[4];
	unsigned short lport;
	unsigned char rip[4];
	unsigned short rport;
};

static struct kinet inets[INET_MAX];
static int net_wait_chan;

static void net_wakeup_fn(caddr_t arg)
{
	(void)arg;
	wakeup((caddr_t)&net_wait_chan);
}

static void net_poll_all(void)
{
	net_kernel_poll();
}

static void net_yield(void)
{
	spl6();
	timeout(net_wakeup_fn, 0, 2);
	sleep((caddr_t)&net_wait_chan, PPIPE);
	spl0();
	net_poll_all();
}

int net_inet_is_netpath(const char *path)
{
	return path[0] == 'n' && path[1] == 'e' && path[2] == 't' &&
	    path[3] == ':';
}

static int parse_netpath(const char *path, unsigned char ip[4],
    unsigned short *port)
{
	const char *p;
	int oct;
	int val;
	int digits;

	if (!net_inet_is_netpath(path))
		return -1;
	p = path + 4;
	for (oct = 0; oct < 4; oct++) {
		val = 0;
		digits = 0;
		while (*p >= '0' && *p <= '9') {
			val = val * 10 + (*p - '0');
			digits++;
			if (val > 255)
				return -1;
			p++;
		}
		if (!digits)
			return -1;
		ip[oct] = (unsigned char)val;
		if (oct < 3) {
			if (*p != '.')
				return -1;
		} else {
			if (*p != ':')
				return -1;
		}
		p++;
	}
	val = 0;
	digits = 0;
	while (*p >= '0' && *p <= '9') {
		val = val * 10 + (*p - '0');
		digits++;
		if (val > 65535)
			return -1;
		p++;
	}
	if (!digits || *p != '\0')
		return -1;
	*port = (unsigned short)val;
	return 0;
}

static struct kinet *get_net(int id)
{
	if (id < 0 || id >= INET_MAX || !inets[id].in_use)
		return 0;
	return &inets[id];
}

int net_inet_create(int type, int proto)
{
	int i;

	for (i = 0; i < INET_MAX; i++) {
		struct kinet *k = &inets[i];
		int idx;

		if (k->in_use)
			continue;
		net_memset((net_u8 *)k, 0, (int)sizeof(*k));
		if (type == 1) {
			idx = net_tcp_alloc(net_kernel_stack());
		} else if (type == 2) {
			idx = net_udp_alloc(net_kernel_stack());
		} else if (type == 3) {
			if (proto == 0)
				proto = NET_IPPROTO_ICMP;
			idx = net_raw_alloc(net_kernel_stack(), proto);
		} else {
			return -1;
		}
		if (idx < 0)
			return -1;
		k->in_use = 1;
		k->type = type;
		k->proto = proto;
		k->net_idx = idx;
		k->state = ST_BOUND;
		k->sndtimeo_ms = -1;
		return i;
	}
	return -1;
}

void net_inet_close(int id)
{
	struct kinet *k = get_net(id);
	struct net_stack *st = net_kernel_stack();

	if (!k)
		return;
	if (k->type == 1) {
		net_tcp_close(st, k->net_idx, net_kernel_now_ms());
		net_tcp_free(st, k->net_idx);
	} else if (k->type == 2) {
		net_udp_free(st, k->net_idx);
	} else {
		net_raw_free(st, k->net_idx);
	}
	k->in_use = 0;
}

int net_inet_bind(int id, const char *path)
{
	struct kinet *k = get_net(id);
	unsigned char ip[4];
	unsigned short port;
	int r;
	struct net_stack *st = net_kernel_stack();

	if (!k || parse_netpath(path, ip, &port) < 0)
		return -1;
	net_memcpy(k->lip, ip, 4);
	if (k->type == 2) {
		r = net_udp_bind(st, k->net_idx, port);
		if (r < 0)
			return -1;
		k->lport = (unsigned short)r;
	} else if (k->type == 1) {
		if (net_tcp_bind(st, k->net_idx, ip, port) < 0)
			return -1;
		k->lport = (unsigned short)net_tcp_local_port(st, k->net_idx);
	}
	k->state = ST_BOUND;
	return 0;
}

int net_inet_listen(int id)
{
	struct kinet *k = get_net(id);

	if (!k || k->type != 1)
		return -1;
	if (net_tcp_listen(net_kernel_stack(), k->net_idx) < 0)
		return -1;
	k->state = ST_LISTEN;
	return 0;
}

int net_inet_set_nonblock(int id, int on)
{
	struct kinet *k = get_net(id);

	if (!k)
		return -1;
	k->nonblock = on ? 1 : 0;
	return 0;
}

int net_inet_set_sndtimeo(int id, int ms)
{
	struct kinet *k = get_net(id);

	if (!k)
		return -1;
	k->sndtimeo_ms = ms;
	return 0;
}

int net_inet_connect(int id, const char *path)
{
	struct kinet *k = get_net(id);
	unsigned char ip[4];
	unsigned short port;
	struct net_stack *st = net_kernel_stack();
	int i;

	if (!k || parse_netpath(path, ip, &port) < 0)
		return -1;
	net_memcpy(k->rip, ip, 4);
	k->rport = port;
	if (k->type != 1)
		return 0;
	if (k->nonblock) {
		int state = net_tcp_state(st, k->net_idx);

		if (state == NET_TCP_ESTABLISHED) {
			k->state = ST_OPEN;
			k->connecting = 0;
			k->lport = (unsigned short)net_tcp_local_port(st,
			    k->net_idx);
			return 0;
		}
		if (state == NET_TCP_CLOSED && k->connecting) {
			k->connecting = 0;
			u.u_error = ERR_CONNREF;
			return -1;
		}
		if (!k->connecting) {
			if (net_tcp_connect(st, k->net_idx, ip, port,
			    net_kernel_now_ms()) < 0)
				return -1;
			k->connecting = 1;
		}
		u.u_error = ERR_INPROGRESS;
		return -1;
	}
	if (net_tcp_connect(st, k->net_idx, ip, port, net_kernel_now_ms()) < 0)
		return -1;
	for (i = 0; i < 600; i++) {
		int state;

		net_poll_all();
		state = net_tcp_state(st, k->net_idx);
		if (state == NET_TCP_ESTABLISHED) {
			k->state = ST_OPEN;
			k->lport = (unsigned short)net_tcp_local_port(st,
			    k->net_idx);
			return 0;
		}
		if (state == NET_TCP_CLOSED) {
			u.u_error = ERR_CONNREF;
			return -1;
		}
		if (i == 599) {
			u.u_error = ERR_TIMEDOUT;
			return -1;
		}
		net_yield();
	}
	u.u_error = ERR_TIMEDOUT;
	return -1;
}

int net_inet_accept(int id)
{
	struct kinet *k = get_net(id);
	struct net_stack *st = net_kernel_stack();
	int child;
	int i;
	struct kinet *nk = 0;
	int nid = -1;

	if (!k || k->type != 1 || k->state != ST_LISTEN)
		return -1;
	for (i = 0; i < 600; i++) {
		net_poll_all();
		child = net_tcp_accept(st, k->net_idx);
		if (child >= 0)
			break;
		if (i == 599) {
			u.u_error = ERR_TIMEDOUT;
			return -1;
		}
		net_yield();
	}
	for (i = 0; i < INET_MAX; i++) {
		if (!inets[i].in_use) {
			nid = i;
			break;
		}
	}
	if (nid < 0) {
		u.u_error = ENFILE;
		return -1;
	}
	nk = &inets[nid];
	net_memset((net_u8 *)nk, 0, (int)sizeof(*nk));
	nk->in_use = 1;
	nk->type = 1;
	nk->proto = k->proto;
	nk->net_idx = child;
	nk->state = ST_OPEN;
	nk->sndtimeo_ms = -1;
	net_memcpy(nk->lip, k->lip, 4);
	nk->lport = k->lport;
	net_memcpy(nk->rip, st->tcp[child].rip, 4);
	nk->rport = st->tcp[child].rport;
	return nid;
}

int net_inet_send(int id, caddr_t ubuf, int len)
{
	struct kinet *k = get_net(id);
	struct net_stack *st = net_kernel_stack();
	unsigned char buf[512];
	int done = 0;
	int iter = 0;
	unsigned int start = 0;

	if (!k)
		return -1;
	if (k->type == 1) {
		start = net_kernel_now_ms();
		while (done < len) {
			int n = len - done;
			int r;

			if (n > (int)sizeof(buf))
				n = (int)sizeof(buf);
			if (copyin((caddr_t)ubuf + done, (caddr_t)buf, n) != 0)
				return u.u_error ? -1 : done;
			r = net_tcp_send(st, k->net_idx, buf, n,
			    net_kernel_now_ms());
			if (r > 0) {
				done += r;
				iter = 0;
				continue;
			}
			if (net_tcp_state(st, k->net_idx) == NET_TCP_CLOSED) {
				u.u_error = EPIPE;
				return done ? done : -1;
			}
			if (k->nonblock) {
				u.u_error = 11; /* EAGAIN */
				return done ? done : -1;
			}
			if (k->sndtimeo_ms >= 0 &&
			    net_kernel_now_ms() - start >=
			    (unsigned int)k->sndtimeo_ms) {
				u.u_error = 11; /* EAGAIN */
				return done ? done : -1;
			}
			if (++iter > 600) {
				u.u_error = ERR_TIMEDOUT;
				return done ? done : -1;
			}
			net_yield();
		}
		return done;
	}
	if (k->type == 2 || k->type == 3) {
		char path[72];
		int i;
		int n;
		const char *ipstr;
		int p = 0;

		if (k->type == 2 && k->rport == 0)
			return -1;
		/* Build destination path from stored remote endpoint. */
		ipstr = "net:";
		for (i = 0; ipstr[i]; i++)
			path[p++] = ipstr[i];
		for (i = 0; i < 4; i++) {
			int v = k->rip[i];
			if (v >= 100)
				path[p++] = (char)('0' + v / 100);
			if (v >= 10)
				path[p++] = (char)('0' + (v / 10) % 10);
			path[p++] = (char)('0' + v % 10);
			if (i < 3)
				path[p++] = '.';
		}
		path[p++] = ':';
		{
			int v = k->rport;
			if (v >= 10000)
				path[p++] = (char)('0' + v / 10000);
			if (v >= 1000)
				path[p++] = (char)('0' + (v / 1000) % 10);
			if (v >= 100)
				path[p++] = (char)('0' + (v / 100) % 10);
			if (v >= 10)
				path[p++] = (char)('0' + (v / 10) % 10);
			path[p++] = (char)('0' + v % 10);
		}
		path[p] = '\0';
		if (len > (int)sizeof(buf))
			n = (int)sizeof(buf);
		else
			n = len;
		if (n > 0 && copyin(ubuf, (caddr_t)buf, n) != 0)
			return -1;
		return net_inet_sendto(id, ubuf, n, path);
	}
	return -1;
}

static int net_recv_stream(struct kinet *k, caddr_t ubuf, int len,
    int *eof_out)
{
	struct net_stack *st = net_kernel_stack();
	unsigned char buf[512];
	int iter = 0;

	*eof_out = 0;
	for (;;) {
		int n;
		int r;

		net_poll_all();
		n = len;
		if (n > (int)sizeof(buf))
			n = (int)sizeof(buf);
		r = net_tcp_recv(st, k->net_idx, buf, n);
		if (r > 0) {
			if (copyout((caddr_t)buf, ubuf, r) != 0)
				return -1;
			return r;
		}
		if (r == 0) {
			*eof_out = 1;
			return 0;
		}
		if (k->shut_rd)
			return 0;
		if (++iter > 3000)
			return 0;
		net_yield();
	}
}

int net_inet_recv(int id, caddr_t ubuf, int len)
{
	struct kinet *k = get_net(id);
	int eof = 0;

	if (!k)
		return -1;
	if (k->type == 1)
		return net_recv_stream(k, ubuf, len, &eof);
	if (k->type == 2)
		return net_inet_recvfrom(id, ubuf, len, 0, 0);
	return net_inet_recvfrom(id, ubuf, len, 0, 0);
}

static void make_netpath(char *out, const unsigned char ip[4],
    unsigned short port)
{
	int p = 0;
	int i;

	out[p++] = 'n';
	out[p++] = 'e';
	out[p++] = 't';
	out[p++] = ':';
	for (i = 0; i < 4; i++) {
		int v = ip[i];

		if (v >= 100)
			out[p++] = (char)('0' + v / 100);
		if (v >= 10)
			out[p++] = (char)('0' + (v / 10) % 10);
		out[p++] = (char)('0' + v % 10);
		if (i < 3)
			out[p++] = '.';
	}
	out[p++] = ':';
	if (port >= 10000)
		out[p++] = (char)('0' + port / 10000);
	if (port >= 1000)
		out[p++] = (char)('0' + (port / 1000) % 10);
	if (port >= 100)
		out[p++] = (char)('0' + (port / 100) % 10);
	if (port >= 10)
		out[p++] = (char)('0' + (port / 10) % 10);
	out[p++] = (char)('0' + port % 10);
	out[p] = '\0';
}

int net_inet_sendto(int id, caddr_t ubuf, int len, const char *path)
{
	struct kinet *k = get_net(id);
	struct net_stack *st = net_kernel_stack();
	unsigned char ip[4];
	unsigned short port;
	unsigned char buf[NET_UDP_QMAX];
	int n = len;
	int r;

	if (!k || parse_netpath(path, ip, &port) < 0)
		return -1;
	if (n > (int)sizeof(buf))
		n = (int)sizeof(buf);
	if (n < 0)
		return -1;
	if (n > 0 && copyin(ubuf, (caddr_t)buf, n) != 0)
		return -1;
	net_memcpy(k->rip, ip, 4);
	k->rport = port;
	net_poll_all();
	if (k->type == 2) {
		if (k->lport == 0) {
			r = net_udp_bind(st, k->net_idx, 0);
			if (r < 0)
				return -1;
			k->lport = (unsigned short)r;
		}
		r = net_udp_send(st, k->net_idx, k->lport, ip, port, buf, n,
		    net_kernel_now_ms());
		return r < 0 ? -1 : n;
	}
	if (k->type == 3) {
		r = net_raw_send(st, k->net_idx, ip, buf, n,
		    net_kernel_now_ms());
		return r < 0 ? -1 : n;
	}
	return -1;
}

int net_inet_recvfrom(int id, caddr_t ubuf, int len, char *from,
    int fromlen)
{
	struct kinet *k = get_net(id);
	struct net_stack *st = net_kernel_stack();
	unsigned char buf[NET_UDP_QMAX];
	unsigned char src[4];
	unsigned short sport = 0;
	int n;
	int iter = 0;
	int maxn;

	if (!k)
		return -1;
	if (k->type == 1) {
		int eof = 0;

		return net_recv_stream(k, ubuf, len, &eof);
	}
	maxn = len;
	if (maxn > (int)sizeof(buf))
		maxn = (int)sizeof(buf);
	if (len < 0)
		return -1;
	for (;;) {
		net_poll_all();
		if (k->type == 2)
			n = net_udp_recv(st, k->net_idx, src, &sport, buf,
			    maxn);
		else
			n = net_raw_recv(st, k->net_idx, src, buf, maxn);
		if (n >= 0)
			break;
		if (k->shut_rd)
			return 0;
		if (++iter > 3000)
			return 0;
		net_yield();
	}
	if (n > 0 && copyout((caddr_t)buf, ubuf, n) != 0)
		return -1;
	if (from && fromlen > 0) {
		char tmp[72];
		int i = 0;

		make_netpath(tmp, src, sport);
		while (i < fromlen - 1 && tmp[i]) {
			if (subyte((caddr_t)(from + i), tmp[i]) < 0)
				break;
			i++;
		}
		if (i < fromlen)
			subyte((caddr_t)(from + i), 0);
	}
	return n;
}

int net_inet_getname(int id, char *out, int outlen, int peer)
{
	struct kinet *k = get_net(id);
	struct net_stack *st = net_kernel_stack();
	unsigned char ip[4];
	unsigned short port = 0;
	char tmp[72];
	int i;

	if (!k || !out || outlen < 8)
		return -1;
	if (!peer) {
		net_memcpy(ip, k->lip, 4);
		port = k->lport;
		if (k->type == 1) {
			int p = net_tcp_local_port(st, k->net_idx);

			if (p > 0)
				port = (unsigned short)p;
		}
		if (ip[0] == 0 && ip[1] == 0 && ip[2] == 0 && ip[3] == 0)
			net_memcpy(ip, st->ip, 4);
	} else {
		if (k->type == 1) {
			struct net_tcp_pcb *p = &st->tcp[k->net_idx];

			if (p->state == NET_TCP_CLOSED ||
			    p->state == NET_TCP_LISTEN || p->rport == 0)
				return -1;
			net_memcpy(ip, p->rip, 4);
			port = p->rport;
		} else {
			if (k->rport == 0)
				return -1;
			net_memcpy(ip, k->rip, 4);
			port = k->rport;
		}
	}
	make_netpath(tmp, ip, port);
	for (i = 0; i < outlen - 1 && tmp[i]; i++)
		out[i] = tmp[i];
	out[i] = '\0';
	return 0;
}

int net_inet_shutdown(int id, int how)
{
	struct kinet *k = get_net(id);

	if (!k)
		return -1;
	if (how == 0 || how == 2)
		k->shut_rd = 1;
	if (how == 1 || how == 2) {
		k->shut_wr = 1;
		if (k->type == 1)
			net_tcp_close(net_kernel_stack(), k->net_idx,
			    net_kernel_now_ms());
	}
	return 0;
}

short net_inet_poll_ready(int id, short events)
{
	struct kinet *k = get_net(id);
	struct net_stack *st = net_kernel_stack();
	short rev = 0;

	if (!k)
		return 0x0020;
	net_poll_all();
	if (k->type == 1) {
		struct net_tcp_pcb *p = &st->tcp[k->net_idx];
		int closed = p->state == NET_TCP_CLOSED || p->rx_eof;

		if ((events & 0x0001) &&
		    (p->listener ? p->accept_count > 0 : (p->rx_len > 0 || closed)))
			rev |= 0x0001;
		if ((events & 0x0004) &&
		    (p->state == NET_TCP_ESTABLISHED ||
		     p->state == NET_TCP_CLOSE_WAIT))
			rev |= 0x0004;
		if (closed)
			rev |= 0x0010;
	} else if (k->type == 2) {
		if ((events & 0x0001) && st->udp[k->net_idx].qcount > 0)
			rev |= 0x0001;
		if (events & 0x0004)
			rev |= 0x0004;
	} else {
		if ((events & 0x0001) && st->raw[k->net_idx].qcount > 0)
			rev |= 0x0001;
		if (events & 0x0004)
			rev |= 0x0004;
	}
	return rev;
}
