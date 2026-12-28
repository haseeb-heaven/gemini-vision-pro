/* ReUnix project code; not part of original Research Unix V7. */
/*
 * Kernel AF_UNIX SOCK_STREAM and SOCK_DGRAM sockets with peer credentials,
 * ownership/permission checks, shutdown, and V7 file-descriptor integration.
 */

#include "../h/param.h"
#include "../h/systm.h"
#include "../h/dir.h"
#include "../h/user.h"
#include "../h/proc.h"
#include "../h/file.h"
#include "../h/net.h"

#define K_AF_UNIX       1
#define K_AF_INET       2
#define K_SOCK_STREAM   1
#define K_SOCK_DGRAM    2
#define K_SOCK_RAW      3

#define K_SOCKOP_SOCKET      1
#define K_SOCKOP_BIND        2
#define K_SOCKOP_LISTEN      3
#define K_SOCKOP_ACCEPT      4
#define K_SOCKOP_CONNECT     5
#define K_SOCKOP_SOCKETPAIR  6
#define K_SOCKOP_SHUTDOWN    7
#define K_SOCKOP_SEND        8
#define K_SOCKOP_RECV        9
#define K_SOCKOP_SENDTO      10
#define K_SOCKOP_RECVFROM    11
#define K_SOCKOP_GETPEERCRED 12
#define K_SOCKOP_NETCONF     13
#define K_SOCKOP_NETSTATS    14
#define K_SOCKOP_NETARP      15
#define K_SOCKOP_NETROUTE    16
#define K_SOCKOP_NONBLOCK    17
#define K_SOCKOP_GETSOCKNAME 18
#define K_SOCKOP_GETPEERNAME 19
#define K_SOCKOP_SNDTIMEO    20

#define K_SHUT_RD   0
#define K_SHUT_WR   1
#define K_SHUT_RDWR 2

#define K_MAX_SOCKS     32
#define K_SOCK_BUFSZ    2048
#define K_SOCK_PATHMAX  64
#define K_SOCK_BACKLOG  4
#define K_DGRAM_QMAX    4
#define K_DGRAM_MAXSZ   256

#define ST_FREE         0
#define ST_UNBOUND      1
#define ST_BOUND        2
#define ST_LISTENING    3
#define ST_CONNECTED    4
#define ST_PEER_CLOSED  5

struct k_ucred {
	int pid;
	int uid;
	int gid;
};

struct k_sock_req {
	int op;
	int a0;
	int a1;
	int a2;
	int *out_fds;
	void *buf;
	char path[K_SOCK_PATHMAX];
};

struct k_sock {
	int state;
	int type;
	int peer;
	int shut_rd;
	int shut_wr;
	int owner_pid;
	unsigned short owner_uid;
	unsigned short owner_gid;
	unsigned short mode;
	struct k_ucred peer_cred;
	int rx_head;
	int rx_tail;
	int rx_len;
	unsigned char rx_buf[K_SOCK_BUFSZ];
	int dgram_head;
	int dgram_count;
	int dgram_len[K_DGRAM_QMAX];
	unsigned char dgram_buf[K_DGRAM_QMAX][K_DGRAM_MAXSZ];
	char dgram_from[K_DGRAM_QMAX][K_SOCK_PATHMAX];
	int pending[K_SOCK_BACKLOG];
	int pending_count;
	char path[K_SOCK_PATHMAX];
	int family;
	int proto;
	int is_net;
	int net_id;
};

static struct k_sock socks[K_MAX_SOCKS];

static int k_streq(const char *a, const char *b)
{
	int i = 0;

	while (i < K_SOCK_PATHMAX) {
		if (a[i] != b[i])
			return 0;
		if (a[i] == '\0')
			return 1;
		i++;
	}
	return 1;
}

static void k_strcpy_bound(char *dst, const char *src)
{
	int i = 0;

	while (i < K_SOCK_PATHMAX - 1 && src[i] != '\0') {
		dst[i] = src[i];
		i++;
	}
	dst[i] = '\0';
}

static int k_copyin_bytes(const void *usrc, void *kdst, int len)
{
	int i;

	for (i = 0; i < len; i++) {
		int b = fubyte((caddr_t)usrc + i);
		if (b < 0)
			return -1;
		((unsigned char *)kdst)[i] = (unsigned char)b;
	}
	return 0;
}

static int k_copyout_bytes(const void *ksrc, void *udst, int len)
{
	int i;

	for (i = 0; i < len; i++) {
		if (subyte((caddr_t)udst + i, ((const unsigned char *)ksrc)[i]) < 0)
			return -1;
	}
	return 0;
}

static int sock_check_access(const struct k_sock *s)
{
	if (u.u_uid == 0)
		return 0;
	if (u.u_uid == s->owner_uid)
		return (s->mode & 0200) ? 0 : -1;
	if (groupmember(s->owner_gid))
		return (s->mode & 0020) ? 0 : -1;
	return (s->mode & 0002) ? 0 : -1;
}

static int sock_alloc_slot(int type)
{
	int i;

	for (i = 0; i < K_MAX_SOCKS; i++) {
		if (socks[i].state == ST_FREE) {
			socks[i].state = ST_UNBOUND;
			socks[i].type = type;
			socks[i].peer = -1;
			socks[i].shut_rd = 0;
			socks[i].shut_wr = 0;
			socks[i].owner_pid = u.u_procp->p_pid;
			socks[i].owner_uid = (unsigned short)u.u_uid;
			socks[i].owner_gid = (unsigned short)u.u_gid;
			socks[i].mode = (unsigned short)(0666 & ~u.u_cmask);
			socks[i].peer_cred.pid = 0;
			socks[i].peer_cred.uid = 0;
			socks[i].peer_cred.gid = 0;
			socks[i].rx_head = 0;
			socks[i].rx_tail = 0;
			socks[i].rx_len = 0;
			socks[i].dgram_head = 0;
			socks[i].dgram_count = 0;
			socks[i].pending_count = 0;
			socks[i].path[0] = '\0';
			socks[i].family = 0;
			socks[i].proto = 0;
			socks[i].is_net = 0;
			socks[i].net_id = -1;
			return i;
		}
	}
	return -1;
}

static int sock_from_fd(int fd)
{
	struct file *fp = getf(fd);

	if (fp == NULL)
		return -1;
	if ((fp->f_flag & FSOCK) == 0) {
		u.u_error = EBADF;
		return -1;
	}
	return (int)fp->f_un.f_offset;
}

static int ensure_net_sock(int sidx)
{
	struct k_sock *s = &socks[sidx];
	int nid;

	if (s->is_net)
		return s->net_id;
	nid = net_inet_create(s->type, s->proto);
	if (nid < 0) {
		u.u_error = ENFILE;
		return -1;
	}
	s->is_net = 1;
	s->net_id = nid;
	return nid;
}

static int alloc_sock_fd(int sidx)
{
	struct file *fp = falloc();

	if (fp == NULL)
		return -1;
	fp->f_flag = FREAD | FWRITE | FSOCK;
	fp->f_inode = NULL;
	fp->f_un.f_offset = (off_t)sidx;
	return u.u_r.r_val1;
}

static void op_socket(const struct k_sock_req *req)
{
	int sidx;
	int fd;

	if ((req->a0 != K_AF_UNIX && req->a0 != K_AF_INET) ||
	    (req->a1 != K_SOCK_STREAM && req->a1 != K_SOCK_DGRAM &&
	     !(req->a1 == K_SOCK_RAW && req->a0 == K_AF_INET))) {
		u.u_error = EINVAL;
		return;
	}
	sidx = sock_alloc_slot(req->a1);
	if (sidx < 0) {
		u.u_error = ENFILE;
		return;
	}
	socks[sidx].family = req->a0;
	socks[sidx].proto = req->a2;
	fd = alloc_sock_fd(sidx);
	if (fd < 0) {
		socks[sidx].state = ST_FREE;
		return;
	}
	u.u_r.r_val1 = fd;
}

static void op_bind(const struct k_sock_req *req)
{
	int sidx = sock_from_fd(req->a0);
	int i;

	if (sidx < 0)
		return;
	if (socks[sidx].family == K_AF_INET &&
	    net_inet_is_netpath(req->path)) {
		int nid = ensure_net_sock(sidx);

		if (nid < 0)
			return;
		if (net_inet_bind(nid, req->path) < 0) {
			u.u_error = EINVAL;
			return;
		}
		socks[sidx].state = ST_BOUND;
		u.u_r.r_val1 = 0;
		return;
	}
	if (socks[sidx].state != ST_UNBOUND || req->path[0] == '\0') {
		u.u_error = EINVAL;
		return;
	}
	for (i = 0; i < K_MAX_SOCKS; i++) {
		if (socks[i].state != ST_FREE && socks[i].path[0] != '\0' &&
		    k_streq(socks[i].path, req->path)) {
			u.u_error = EEXIST;
			return;
		}
	}
	k_strcpy_bound(socks[sidx].path, req->path);
	socks[sidx].owner_pid = u.u_procp->p_pid;
	socks[sidx].owner_uid = (unsigned short)u.u_uid;
	socks[sidx].owner_gid = (unsigned short)u.u_gid;
	socks[sidx].mode = (unsigned short)(0666 & ~u.u_cmask);
	socks[sidx].state = ST_BOUND;
	u.u_r.r_val1 = 0;
}

static void op_listen(const struct k_sock_req *req)
{
	int sidx = sock_from_fd(req->a0);

	if (sidx < 0)
		return;
	if (socks[sidx].is_net) {
		if (net_inet_listen(socks[sidx].net_id) < 0) {
			u.u_error = EINVAL;
			return;
		}
		socks[sidx].state = ST_LISTENING;
		u.u_r.r_val1 = 0;
		return;
	}
	if (socks[sidx].type != K_SOCK_STREAM || socks[sidx].state != ST_BOUND) {
		u.u_error = EINVAL;
		return;
	}
	socks[sidx].state = ST_LISTENING;
	u.u_r.r_val1 = 0;
}

static void op_accept(const struct k_sock_req *req)
{
	int sidx = sock_from_fd(req->a0);
	int cli_srv;
	int fd;
	int i;

	if (sidx < 0)
		return;
	if (socks[sidx].is_net) {
		int nid = net_inet_accept(socks[sidx].net_id);
		int slot;
		int nfd;

		if (nid < 0)
			return;
		slot = sock_alloc_slot(K_SOCK_STREAM);
		if (slot < 0) {
			net_inet_close(nid);
			u.u_error = ENFILE;
			return;
		}
		socks[slot].family = K_AF_INET;
		socks[slot].is_net = 1;
		socks[slot].net_id = nid;
		socks[slot].state = ST_CONNECTED;
		nfd = alloc_sock_fd(slot);
		if (nfd < 0) {
			net_inet_close(nid);
			socks[slot].state = ST_FREE;
			return;
		}
		u.u_r.r_val1 = nfd;
		return;
	}
	if (socks[sidx].type != K_SOCK_STREAM || socks[sidx].state != ST_LISTENING) {
		u.u_error = EINVAL;
		return;
	}
	for (;;) {
		int sp = spl6();

		if (socks[sidx].pending_count > 0) {
			splx(sp);
			break;
		}
		if (socks[sidx].state != ST_LISTENING) {
			splx(sp);
			u.u_error = EINVAL;
			return;
		}
		sleep((caddr_t)&socks[sidx], PPIPE);
		splx(sp);
	}
	cli_srv = socks[sidx].pending[0];
	for (i = 1; i < socks[sidx].pending_count; i++)
		socks[sidx].pending[i - 1] = socks[sidx].pending[i];
	socks[sidx].pending_count--;

	fd = alloc_sock_fd(cli_srv);
	if (fd < 0) {
		sock_close(cli_srv);
		return;
	}
	u.u_r.r_val1 = fd;
}

static void op_connect(const struct k_sock_req *req)
{
	int cli_idx = sock_from_fd(req->a0);
	int lst_idx = -1;
	int srv_idx;
	int i;

	if (cli_idx < 0)
		return;
	if (socks[cli_idx].family == K_AF_INET &&
	    net_inet_is_netpath(req->path)) {
		int nid = ensure_net_sock(cli_idx);

		if (nid < 0)
			return;
		if (net_inet_connect(nid, req->path) < 0) {
			if (u.u_error == 0)
				u.u_error = EINVAL;
			return;
		}
		socks[cli_idx].state = ST_CONNECTED;
		u.u_r.r_val1 = 0;
		return;
	}
	if (socks[cli_idx].type != K_SOCK_STREAM ||
	    (socks[cli_idx].state != ST_UNBOUND &&
	     socks[cli_idx].state != ST_BOUND) ||
	    req->path[0] == '\0') {
		u.u_error = EINVAL;
		return;
	}
	for (i = 0; i < K_MAX_SOCKS; i++) {
		if (socks[i].state == ST_LISTENING &&
		    k_streq(socks[i].path, req->path)) {
			lst_idx = i;
			break;
		}
	}
	if (lst_idx < 0) {
		u.u_error = ENOENT;
		return;
	}
	if (sock_check_access(&socks[lst_idx]) < 0) {
		u.u_error = EACCES;
		return;
	}
	if (socks[lst_idx].pending_count >= K_SOCK_BACKLOG) {
		u.u_error = EAGAIN;
		return;
	}
	srv_idx = sock_alloc_slot(K_SOCK_STREAM);
	if (srv_idx < 0) {
		u.u_error = ENFILE;
		return;
	}

	socks[cli_idx].state = ST_CONNECTED;
	socks[cli_idx].peer = srv_idx;
	socks[cli_idx].peer_cred.pid = socks[lst_idx].owner_pid;
	socks[cli_idx].peer_cred.uid = socks[lst_idx].owner_uid;
	socks[cli_idx].peer_cred.gid = socks[lst_idx].owner_gid;

	socks[srv_idx].state = ST_CONNECTED;
	socks[srv_idx].peer = cli_idx;
	socks[srv_idx].peer_cred.pid = u.u_procp->p_pid;
	socks[srv_idx].peer_cred.uid = u.u_uid;
	socks[srv_idx].peer_cred.gid = u.u_gid;

	socks[lst_idx].pending[socks[lst_idx].pending_count++] = srv_idx;
	wakeup((caddr_t)&socks[lst_idx]);
	u.u_r.r_val1 = 0;
}

static int sock_dgram_send(struct k_sock *s, void *uaddr, int len,
			   const char *from)
{
	struct k_sock *p;
	int slot;

	if (len < 0 || uaddr == NULL) {
		u.u_error = EINVAL;
		return -1;
	}
	if (len > K_DGRAM_MAXSZ)
		len = K_DGRAM_MAXSZ;
	if (s->shut_wr || s->state != ST_CONNECTED || s->peer < 0) {
		u.u_error = EPIPE;
		psignal(u.u_procp, SIGPIPE);
		return -1;
	}
	p = &socks[s->peer];
	for (;;) {
		int sp = spl6();

		if (s->shut_wr || s->state != ST_CONNECTED ||
		    s->peer < 0 || p->state != ST_CONNECTED) {
			splx(sp);
			u.u_error = EPIPE;
			psignal(u.u_procp, SIGPIPE);
			return -1;
		}
		if (p->dgram_count < K_DGRAM_QMAX) {
			splx(sp);
			break;
		}
		sleep((caddr_t)&p->dgram_count, PPIPE);
		splx(sp);
	}
	slot = (p->dgram_head + p->dgram_count) % K_DGRAM_QMAX;
	if (len > 0 && k_copyin_bytes(uaddr, p->dgram_buf[slot], len) < 0) {
		u.u_error = EFAULT;
		return -1;
	}
	p->dgram_len[slot] = len;
	if (from != NULL)
		k_strcpy_bound(p->dgram_from[slot], from);
	else
		p->dgram_from[slot][0] = '\0';
	p->dgram_count++;
	wakeup((caddr_t)&p->dgram_count);
	return len;
}

static void op_socketpair(const struct k_sock_req *req)
{
	int s0;
	int s1;
	int fds[2];

	if ((req->a0 != K_AF_UNIX && req->a0 != K_AF_INET) ||
	    (req->a1 != K_SOCK_STREAM && req->a1 != K_SOCK_DGRAM) ||
	    req->out_fds == NULL) {
		u.u_error = EINVAL;
		return;
	}
	s0 = sock_alloc_slot(req->a1);
	if (s0 < 0) {
		u.u_error = ENFILE;
		return;
	}
	s1 = sock_alloc_slot(req->a1);
	if (s1 < 0) {
		socks[s0].state = ST_FREE;
		u.u_error = ENFILE;
		return;
	}
	socks[s0].family = req->a0;
	socks[s1].family = req->a0;
	socks[s0].state = ST_CONNECTED;
	socks[s0].peer = s1;
	socks[s0].peer_cred.pid = u.u_procp->p_pid;
	socks[s0].peer_cred.uid = u.u_uid;
	socks[s0].peer_cred.gid = u.u_gid;

	socks[s1].state = ST_CONNECTED;
	socks[s1].peer = s0;
	socks[s1].peer_cred.pid = u.u_procp->p_pid;
	socks[s1].peer_cred.uid = u.u_uid;
	socks[s1].peer_cred.gid = u.u_gid;

	fds[0] = alloc_sock_fd(s0);
	if (fds[0] < 0) {
		sock_close(s0);
		sock_close(s1);
		return;
	}
	fds[1] = alloc_sock_fd(s1);
	if (fds[1] < 0) {
		u.u_ofile[fds[0]] = NULL;
		sock_close(s0);
		sock_close(s1);
		return;
	}
	if (copyout((caddr_t)fds, (caddr_t)req->out_fds, sizeof(fds))) {
		/* ReUnix: release both sockets when the caller's array is invalid (#574). */
		u.u_ofile[fds[0]] = NULL;
		u.u_ofile[fds[1]] = NULL;
		sock_close(s0);
		sock_close(s1);
		u.u_error = EFAULT;
		return;
	}
	u.u_r.r_val1 = 0;
}

static void op_shutdown(const struct k_sock_req *req)
{
	int sidx = sock_from_fd(req->a0);
	int how = req->a1;
	struct k_sock *s;

	if (sidx < 0)
		return;
	if (how != K_SHUT_RD && how != K_SHUT_WR && how != K_SHUT_RDWR) {
		u.u_error = EINVAL;
		return;
	}
	s = &socks[sidx];
	if (s->is_net) {
		if (net_inet_shutdown(s->net_id, how) < 0) {
			u.u_error = EINVAL;
			return;
		}
		s->shut_rd = (how != K_SHUT_WR);
		s->shut_wr = (how != K_SHUT_RD);
		u.u_r.r_val1 = 0;
		return;
	}
	if (how == K_SHUT_RD || how == K_SHUT_RDWR) {
		s->shut_rd = 1;
		wakeup((caddr_t)&s->rx_len);
	}
	if (how == K_SHUT_WR || how == K_SHUT_RDWR) {
		s->shut_wr = 1;
		if (s->peer >= 0 && s->peer < K_MAX_SOCKS) {
			socks[s->peer].shut_rd = 1;
			wakeup((caddr_t)&socks[s->peer].rx_len);
		}
	}
	u.u_r.r_val1 = 0;
}

static void op_send(const struct k_sock_req *req)
{
	struct file *fp = getf(req->a0);

	if (fp == NULL)
		return;
	if ((fp->f_flag & FSOCK) == 0 || req->buf == NULL || req->a1 < 0) {
		u.u_error = EINVAL;
		return;
	}
	{
		int sidx = (int)fp->f_un.f_offset;

		if (sidx >= 0 && sidx < K_MAX_SOCKS && socks[sidx].is_net) {
			int r = net_inet_send(socks[sidx].net_id,
			    (caddr_t)req->buf, req->a1);

			if (r < 0)
				return;
			u.u_r.r_val1 = r;
			return;
		}
	}
	u.u_base = (caddr_t)req->buf;
	u.u_count = (unsigned int)req->a1;
	u.u_segflg = 0;
	sock_write(fp);
	if (u.u_error == 0)
		u.u_r.r_val1 = req->a1 - (int)u.u_count;
}

static void op_recv(const struct k_sock_req *req)
{
	struct file *fp = getf(req->a0);

	if (fp == NULL)
		return;
	if ((fp->f_flag & FSOCK) == 0 || req->buf == NULL || req->a1 < 0) {
		u.u_error = EINVAL;
		return;
	}
	{
		int sidx = (int)fp->f_un.f_offset;

		if (sidx >= 0 && sidx < K_MAX_SOCKS && socks[sidx].is_net) {
			int r = net_inet_recv(socks[sidx].net_id,
			    (caddr_t)req->buf, req->a1);

			if (r < 0)
				return;
			u.u_r.r_val1 = r;
			return;
		}
	}
	u.u_base = (caddr_t)req->buf;
	u.u_count = (unsigned int)req->a1;
	u.u_segflg = 0;
	sock_read(fp);
	if (u.u_error == 0)
		u.u_r.r_val1 = req->a1 - (int)u.u_count;
}

static void op_sendto(const struct k_sock_req *req)
{
	int sidx = sock_from_fd(req->a0);
	int dst_idx = -1;
	int slot;
	int len = req->a1;
	int i;

	if (sidx < 0)
		return;
	if (socks[sidx].family == K_AF_INET &&
	    (net_inet_is_netpath(req->path) || socks[sidx].is_net)) {
		int nid = ensure_net_sock(sidx);
		int r;

		if (nid < 0)
			return;
		if (req->buf == NULL || len < 0) {
			u.u_error = EINVAL;
			return;
		}
		r = net_inet_sendto(nid, (caddr_t)req->buf, len, req->path);
		if (r < 0) {
			if (u.u_error == 0)
				u.u_error = EINVAL;
			return;
		}
		u.u_r.r_val1 = r;
		return;
	}
	if (socks[sidx].type != K_SOCK_DGRAM || req->buf == NULL ||
	    len < 0 || len > K_DGRAM_MAXSZ) {
		u.u_error = EINVAL;
		return;
	}
	if (req->path[0] == '\0') {
		int r;
		if (socks[sidx].peer < 0) {
			u.u_error = EINVAL;
			return;
		}
		r = sock_dgram_send(&socks[sidx], req->buf, len,
				    socks[sidx].path);
		if (r >= 0)
			u.u_r.r_val1 = r;
		return;
	}
	for (i = 0; i < K_MAX_SOCKS; i++) {
		if (socks[i].type == K_SOCK_DGRAM &&
		    socks[i].state == ST_BOUND &&
		    k_streq(socks[i].path, req->path)) {
			dst_idx = i;
			break;
		}
	}
	if (dst_idx < 0) {
		u.u_error = ENOENT;
		return;
	}
	if (sock_check_access(&socks[dst_idx]) < 0) {
		u.u_error = EACCES;
		return;
	}
	if (socks[dst_idx].dgram_count >= K_DGRAM_QMAX) {
		u.u_error = EAGAIN;
		return;
	}
	slot = (socks[dst_idx].dgram_head + socks[dst_idx].dgram_count) % K_DGRAM_QMAX;
	if (len > 0 &&
	    k_copyin_bytes(req->buf, socks[dst_idx].dgram_buf[slot], len) < 0) {
		u.u_error = EFAULT;
		return;
	}
	socks[dst_idx].dgram_len[slot] = len;
	k_strcpy_bound(socks[dst_idx].dgram_from[slot], socks[sidx].path);
	socks[dst_idx].dgram_count++;
	wakeup((caddr_t)&socks[dst_idx].dgram_count);
	u.u_r.r_val1 = len;
}

static void op_recvfrom(const struct k_sock_req *req, struct k_sock_req *u_req)
{
	int sidx = sock_from_fd(req->a0);
	struct k_sock *s;
	int slot;
	int n;

	if (sidx < 0)
		return;
	s = &socks[sidx];
	if (s->is_net || (s->family == K_AF_INET &&
	    (s->type == K_SOCK_RAW || s->type == K_SOCK_DGRAM) &&
	    s->path[0] == '\0')) {
		int nid;
		int r;

		if (!s->is_net) {
			nid = ensure_net_sock(sidx);
			if (nid < 0)
				return;
		} else {
			nid = s->net_id;
		}
		if (req->buf == NULL || req->a1 <= 0) {
			u.u_error = EINVAL;
			return;
		}
		r = net_inet_recvfrom(nid, (caddr_t)req->buf, req->a1,
		    (char *)u_req->path, K_SOCK_PATHMAX);
		if (r < 0)
			return;
		u.u_r.r_val1 = r;
		return;
	}
	if (s->type != K_SOCK_DGRAM || req->buf == NULL || req->a1 <= 0) {
		u.u_error = EINVAL;
		return;
	}
	for (;;) {
		int sp = spl6();

		if (s->dgram_count > 0) {
			splx(sp);
			break;
		}
		if (s->shut_rd) {
			splx(sp);
			u.u_r.r_val1 = 0;
			return;
		}
		sleep((caddr_t)&s->dgram_count, PPIPE);
		splx(sp);
	}
	slot = s->dgram_head;
	n = s->dgram_len[slot];
	if (n > req->a1)
		n = req->a1;
	if (n > 0 && k_copyout_bytes(s->dgram_buf[slot], req->buf, n) < 0) {
		u.u_error = EFAULT;
		return;
	}
	if (k_copyout_bytes(s->dgram_from[slot], u_req->path, K_SOCK_PATHMAX) < 0) {
		u.u_error = EFAULT;
		return;
	}
	s->dgram_head = (s->dgram_head + 1) % K_DGRAM_QMAX;
	s->dgram_count--;
	u.u_r.r_val1 = n;
}

static void op_getname(const struct k_sock_req *req,
    struct k_sock_req *u_req, int peer)
{
	int sidx = sock_from_fd(req->a0);
	char name[K_SOCK_PATHMAX];
	int r;
	int i;

	if (sidx < 0)
		return;
	if (socks[sidx].is_net) {
		r = net_inet_getname(socks[sidx].net_id, name,
		    K_SOCK_PATHMAX, peer);
		if (r < 0) {
			u.u_error = 107; /* ENOTCONN */
			return;
		}
	} else {
		if (socks[sidx].path[0] == '\0') {
			u.u_error = 107;
			return;
		}
		for (i = 0; i < K_SOCK_PATHMAX - 1 && socks[sidx].path[i]; i++)
			name[i] = socks[sidx].path[i];
		name[i] = '\0';
	}
	for (i = 0; i < K_SOCK_PATHMAX - 1 && name[i]; i++) {
		if (subyte((caddr_t)(u_req->path + i), name[i]) < 0) {
			u.u_error = EFAULT;
			return;
		}
	}
	if (subyte((caddr_t)(u_req->path + i), 0) < 0) {
		u.u_error = EFAULT;
		return;
	}
	u.u_r.r_val1 = 0;
}

static void op_getpeercred(const struct k_sock_req *req)
{
	int sidx = sock_from_fd(req->a0);

	if (sidx < 0)
		return;
	if (req->buf == NULL || socks[sidx].state != ST_CONNECTED) {
		u.u_error = EINVAL;
		return;
	}
	if (copyout((caddr_t)&socks[sidx].peer_cred, (caddr_t)req->buf,
	    sizeof(struct k_ucred))) {
		u.u_error = EFAULT;
		return;
	}
	u.u_r.r_val1 = 0;
}

void sys_socketcall(void)
{
	struct a {
		struct k_sock_req *u_req;
	} *uap;
	struct k_sock_req req;

	uap = (struct a *)u.u_ap;
	if (copyin((caddr_t)uap->u_req, (caddr_t)&req, sizeof(req))) {
		u.u_error = EFAULT;
		return;
	}
	req.path[K_SOCK_PATHMAX - 1] = '\0';

	switch (req.op) {
	case K_SOCKOP_SOCKET:
		op_socket(&req);
		break;
	case K_SOCKOP_BIND:
		op_bind(&req);
		break;
	case K_SOCKOP_LISTEN:
		op_listen(&req);
		break;
	case K_SOCKOP_ACCEPT:
		op_accept(&req);
		break;
	case K_SOCKOP_CONNECT:
		op_connect(&req);
		break;
	case K_SOCKOP_SOCKETPAIR:
		op_socketpair(&req);
		break;
	case K_SOCKOP_SHUTDOWN:
		op_shutdown(&req);
		break;
	case K_SOCKOP_SEND:
		op_send(&req);
		break;
	case K_SOCKOP_RECV:
		op_recv(&req);
		break;
	case K_SOCKOP_SENDTO:
		op_sendto(&req);
		break;
	case K_SOCKOP_RECVFROM:
		op_recvfrom(&req, uap->u_req);
		break;
	case K_SOCKOP_GETPEERCRED:
		op_getpeercred(&req);
		break;
	case K_SOCKOP_GETSOCKNAME:
		op_getname(&req, uap->u_req, 0);
		break;
	case K_SOCKOP_GETPEERNAME:
		op_getname(&req, uap->u_req, 1);
		break;
	case K_SOCKOP_SNDTIMEO: {
		int sidx = sock_from_fd(req.a0);
		int nid;

		if (sidx < 0)
			break;
		if (socks[sidx].family == K_AF_INET) {
			nid = ensure_net_sock(sidx);
			if (nid < 0)
				break;
			net_inet_set_sndtimeo(nid, req.a1);
		}
		u.u_r.r_val1 = 0;
		break;
	}
	case K_SOCKOP_NONBLOCK: {
		int sidx = sock_from_fd(req.a0);
		int nid;

		if (sidx < 0)
			break;
		if (socks[sidx].family == K_AF_INET) {
			nid = ensure_net_sock(sidx);
			if (nid < 0)
				break;
			net_inet_set_nonblock(nid, req.a1 != 0);
		}
		u.u_r.r_val1 = 0;
		break;
	}
	case K_SOCKOP_NETCONF: {
		struct k_netconf c;

		/* ReUnix: changing the network configuration is privileged (#574). */
		if (req.a0 != 0 && u.u_uid != 0) {
			u.u_error = EPERM;
			break;
		}
		if (req.buf == NULL || req.a1 < (int)sizeof(c)) {
			u.u_error = EINVAL;
			break;
		}
		if (copyin((caddr_t)req.buf, (caddr_t)&c, sizeof(c))) {
			u.u_error = EFAULT;
			break;
		}
		net_kernel_conf(&c, req.a0 != 0);
		if (copyout((caddr_t)&c, (caddr_t)req.buf, sizeof(c))) {
			u.u_error = EFAULT;
			break;
		}
		u.u_r.r_val1 = 0;
		break;
	}
	case K_SOCKOP_NETSTATS: {
		struct k_netstats st;

		if (req.buf == NULL || req.a1 < (int)sizeof(st)) {
			u.u_error = EINVAL;
			break;
		}
		net_kernel_stats(&st);
		if (copyout((caddr_t)&st, (caddr_t)req.buf, sizeof(st))) {
			u.u_error = EFAULT;
			break;
		}
		u.u_r.r_val1 = 0;
		break;
	}
	case K_SOCKOP_NETARP: {
		struct k_arpentry arr[NET_ARP_TABLE];
		int max = req.a1;
		int n;

		if (max <= 0 || max > NET_ARP_TABLE) {
			u.u_error = EINVAL;
			break;
		}
		if (req.buf == NULL) {
			u.u_error = EINVAL;
			break;
		}
		n = net_kernel_arp_dump(arr, max);
		if (n > 0 && copyout((caddr_t)arr, (caddr_t)req.buf,
		    n * (int)sizeof(arr[0]))) {
			u.u_error = EFAULT;
			break;
		}
		u.u_r.r_val1 = n;
		break;
	}
	case K_SOCKOP_NETROUTE: {
		struct k_routeentry ent;

		if (req.buf == NULL || req.a1 < (int)sizeof(ent)) {
			u.u_error = EINVAL;
			break;
		}
		if (req.a0 == 1) {
			/* ReUnix: adding routes is privileged (#574). */
			if (u.u_uid != 0) {
				u.u_error = EPERM;
				break;
			}
			if (copyin((caddr_t)req.buf, (caddr_t)&ent,
			    sizeof(ent))) {
				u.u_error = EFAULT;
				break;
			}
			net_kernel_route_add(&ent);
			u.u_r.r_val1 = 0;
			break;
		}
		{
			struct k_routeentry arr[NET_ROUTES];
			int max = req.a1 / (int)sizeof(ent);
			int n;

			if (max > NET_ROUTES)
				max = NET_ROUTES;
			n = net_kernel_route_dump(arr, max);
			if (n > 0 && copyout((caddr_t)arr, (caddr_t)req.buf,
			    n * (int)sizeof(arr[0]))) {
				u.u_error = EFAULT;
				break;
			}
			u.u_r.r_val1 = n;
		}
		break;
	}
	default:
		u.u_error = EINVAL;
		break;
	}
}

void sock_read(struct file *fp)
{
	int sidx = (int)fp->f_un.f_offset;
	struct k_sock *s;

	if (sidx < 0 || sidx >= K_MAX_SOCKS) {
		u.u_error = EBADF;
		return;
	}
	s = &socks[sidx];
	if (s->is_net) {
		int r = net_inet_recv(s->net_id, u.u_base, (int)u.u_count);

		if (r < 0)
			return;
		u.u_count -= (unsigned int)r;
		u.u_base += r;
		u.u_r.r_val1 = r;
		return;
	}
	if (s->type == K_SOCK_DGRAM) {
		int slot;
		int n;

		for (;;) {
			int sp = spl6();

			if (s->dgram_count > 0) {
				splx(sp);
				break;
			}
			if (s->shut_rd || s->state == ST_PEER_CLOSED ||
			    s->state != ST_CONNECTED) {
				splx(sp);
				return;
			}
			sleep((caddr_t)&s->dgram_count, PPIPE);
			splx(sp);
		}
		slot = s->dgram_head;
		n = s->dgram_len[slot];
		if (n > (int)u.u_count)
			n = (int)u.u_count;
		if (n > 0 &&
		    k_copyout_bytes(s->dgram_buf[slot], u.u_base, n) < 0) {
			u.u_error = EFAULT;
			return;
		}
		s->dgram_head = (s->dgram_head + 1) % K_DGRAM_QMAX;
		s->dgram_count--;
		wakeup((caddr_t)&s->dgram_count);
		u.u_count -= (unsigned int)n;
		u.u_base += n;
		u.u_r.r_val1 = n;
		return;
	}
	for (;;) {
		int sp = spl6();

		if (s->rx_len > 0) {
			splx(sp);
			break;
		}
		if (s->shut_rd || s->state != ST_CONNECTED) {
			splx(sp);
			return;
		}
		sleep((caddr_t)&s->rx_len, PPIPE);
		splx(sp);
	}
	while (u.u_count > 0 && s->rx_len > 0) {
		unsigned char c = s->rx_buf[s->rx_head];
		s->rx_head = (s->rx_head + 1) % K_SOCK_BUFSZ;
		s->rx_len--;
		if (passc(c) < 0)
			break;
	}
	if (s->peer >= 0)
		wakeup((caddr_t)&socks[s->peer].rx_buf);
}

void sock_write(struct file *fp)
{
	int sidx = (int)fp->f_un.f_offset;
	struct k_sock *s;
	int c;

	if (sidx < 0 || sidx >= K_MAX_SOCKS) {
		u.u_error = EBADF;
		return;
	}
	s = &socks[sidx];
	if (s->is_net) {
		int r = net_inet_send(s->net_id, u.u_base, (int)u.u_count);

		if (r < 0)
			return;
		u.u_count -= (unsigned int)r;
		u.u_base += r;
		u.u_r.r_val1 = r;
		return;
	}
	if (s->shut_wr || s->state != ST_CONNECTED || s->peer < 0) {
		u.u_error = EPIPE;
		psignal(u.u_procp, SIGPIPE);
		return;
	}
	if (s->type == K_SOCK_DGRAM) {
		int len = (int)u.u_count;
		int r;

		if (len == 0)
			return;
		r = sock_dgram_send(s, u.u_base, len, s->path);
		if (r < 0)
			return;
		u.u_count -= (unsigned int)r;
		u.u_base += r;
		u.u_r.r_val1 = r;
		return;
	}
	while (u.u_count > 0) {
		struct k_sock *p;

		if (s->shut_wr || s->state != ST_CONNECTED || s->peer < 0) {
			u.u_error = EPIPE;
			psignal(u.u_procp, SIGPIPE);
			return;
		}
		for (;;) {
			int sp = spl6();

			if (s->shut_wr || s->state != ST_CONNECTED ||
			    s->peer < 0) {
				splx(sp);
				u.u_error = EPIPE;
				psignal(u.u_procp, SIGPIPE);
				return;
			}
			p = &socks[s->peer];
			if (p->rx_len < K_SOCK_BUFSZ) {
				splx(sp);
				break;
			}
			sleep((caddr_t)&s->rx_buf, PPIPE);
			splx(sp);
		}
		c = cpass();
		if (c < 0)
			break;
		p->rx_buf[p->rx_tail] = (unsigned char)c;
		p->rx_tail = (p->rx_tail + 1) % K_SOCK_BUFSZ;
		p->rx_len++;
		wakeup((caddr_t)&p->rx_len);
	}
}

void sock_close(int sidx)
{
	struct k_sock *s;
	int i;

	if (sidx < 0 || sidx >= K_MAX_SOCKS)
		return;
	s = &socks[sidx];
	if (s->is_net) {
		net_inet_close(s->net_id);
		s->is_net = 0;
		s->net_id = -1;
	}
	if (s->peer >= 0 && s->peer < K_MAX_SOCKS) {
		int p = s->peer;
		socks[p].state = ST_PEER_CLOSED;
		socks[p].peer = -1;
		wakeup((caddr_t)&socks[p].rx_len);
		wakeup((caddr_t)&socks[p].rx_buf);
	}
	for (i = 0; i < s->pending_count; i++) {
		int pend = s->pending[i];
		if (pend >= 0 && pend < K_MAX_SOCKS)
			sock_close(pend);
	}
	s->state = ST_FREE;
	s->peer = -1;
	s->rx_head = 0;
	s->rx_tail = 0;
	s->rx_len = 0;
	s->dgram_head = 0;
	s->dgram_count = 0;
	s->pending_count = 0;
	s->path[0] = '\0';
}

int sock_poll_ready(struct file *fp, short events)
{
	int sidx;
	struct k_sock *s;
	int revents = 0;

	if (fp == NULL || (fp->f_flag & FSOCK) == 0)
		return 0;
	sidx = (int)fp->f_un.f_offset;
	if (sidx < 0 || sidx >= K_MAX_SOCKS)
		return 0x0020; /* POLLNVAL */
	s = &socks[sidx];
	if (s->state == ST_FREE)
		return 0x0020;
	if (s->is_net)
		return net_inet_poll_ready(s->net_id, events);

	if (events & 0x0001) { /* POLLIN */
		if (s->type == K_SOCK_DGRAM) {
			if (s->dgram_count > 0 || s->rx_len > 0 ||
			    s->shut_rd || s->state == ST_PEER_CLOSED)
				revents |= 0x0001;
		} else if (s->state == ST_LISTENING) {
			if (s->pending_count > 0)
				revents |= 0x0001;
		} else {
			if (s->rx_len > 0 || s->shut_rd || s->state == ST_PEER_CLOSED)
				revents |= 0x0001;
		}
	}
	if (events & 0x0004) { /* POLLOUT */
		if (s->type == K_SOCK_DGRAM) {
			if (!s->shut_wr)
				revents |= 0x0004;
		} else if (s->state == ST_CONNECTED && s->peer >= 0 && !s->shut_wr) {
			if (socks[s->peer].rx_len < K_SOCK_BUFSZ)
				revents |= 0x0004;
		}
	}
	if (s->state == ST_PEER_CLOSED)
		revents |= 0x0010; /* POLLHUP */
	return revents;
}
