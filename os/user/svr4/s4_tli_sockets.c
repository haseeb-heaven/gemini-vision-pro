/* ReUnix project code; not part of original Research Unix V7.
 * AT&T SVR4.2 STREAMS/TLI socket adapter for the ReUnix v7_socketcall ABI.
 * AF_UNIX connection-oriented sockets are implemented over /dev/ticotsord
 * with sockmod, TPI primitives and strfdinsert as in USL libsocket. */

#include "v7_sys.h"
#include <stdint.h>
#include <string.h>

#define S4_AF_UNIX 1
#define S4_SOCK_STREAM 1
#define S4_O_RDWR 2
#define S4_F_GETFL 3
#define S4_F_SETFL 4
#define S4_O_NONBLOCK 0x0080
#define S4_EAGAIN 11

#define S4_STR_IOCTL(c) ((int)(((uint32_t)('S') << 8) | (uint32_t)(c)))
#define S4_SIMOD_IOCTL(c) ((int)(((uint32_t)('I') << 8) | (uint32_t)(c)))
#define S4_TIMOD_IOCTL(c) ((int)(((uint32_t)('T') << 8) | (uint32_t)(c)))

#define S4_I_PUSH S4_STR_IOCTL(002)
#define S4_I_FIND S4_STR_IOCTL(013)
#define S4_I_STR S4_STR_IOCTL(010)
#define S4_I_FDINSERT S4_STR_IOCTL(020)
#define S4_I_SWROPT S4_STR_IOCTL(023)
#define S4_I_SETCLTIME S4_STR_IOCTL(040)
#define S4_SNDPIPE 0x002

#define S4_SI_GETUDATA S4_SIMOD_IOCTL(101)
#define S4_SI_SHUTDOWN S4_SIMOD_IOCTL(102)
#define S4_SI_LISTEN S4_SIMOD_IOCTL(103)
#define S4_TI_BIND S4_TIMOD_IOCTL(142)

#define S4_T_CONN_REQ 0
#define S4_T_CONN_RES 1
#define S4_T_BIND_REQ 6
#define S4_T_CONN_IND 11
#define S4_T_CONN_CON 12
#define S4_T_DISCON_IND 13
#define S4_T_BIND_ACK 17
#define S4_T_ERROR_ACK 18
#define S4_T_OK_ACK 19
#define S4_T_ORDREL_IND 23
#define S4_RS_HIPRI 0x01

#define S4_MAX_SOCKS 48

struct s4_strioctl {
    int ic_cmd;
    int ic_timout;
    int ic_len;
    char *ic_dp;
};

struct s4_strbuf {
    int maxlen;
    int len;
    char *buf;
};

struct s4_strfdinsert {
    struct s4_strbuf ctlbuf;
    struct s4_strbuf databuf;
    long flags;
    int fildes;
    int offset;
};

struct s4_si_udata {
    int tidusize;
    int addrsize;
    int optsize;
    int etsdusize;
    int servtype;
    int so_state;
    int so_options;
};

struct s4_sockaddr_un {
    uint16_t sun_family;
    char sun_path[108];
};

struct s4_ux_extaddr {
    uint32_t size;
    uint32_t dev;
    uint32_t ino;
};

struct s4_bind_ux {
    struct s4_sockaddr_un name;
    struct s4_ux_extaddr ext;
};

struct s4_t_bind_req {
    long prim_type;
    long addr_length;
    long addr_offset;
    unsigned long conind_number;
};

struct s4_t_conn_req {
    long prim_type;
    long dest_length;
    long dest_offset;
    long opt_length;
    long opt_offset;
};

struct s4_t_conn_res {
    long prim_type;
    long queue_ptr;
    long opt_length;
    long opt_offset;
    long seq_number;
};

struct s4_sock {
    int used;
    int type;
    int family;
    int bound;
    int listening;
    int connected;
    int nonblock;
    struct s4_bind_ux laddr;
};

static struct s4_sock s4_socks[S4_MAX_SOCKS];

static struct s4_sock *sock_at(int fd)
{
    if (fd < 0 || fd >= S4_MAX_SOCKS || !s4_socks[fd].used)
        return NULL;
    return &s4_socks[fd];
}

static void sock_clear(int fd)
{
    if (fd >= 0 && fd < S4_MAX_SOCKS)
        memset(&s4_socks[fd], 0, sizeof(s4_socks[fd]));
}

/* Drive the STREAMS file status flag so getmsg/putmsg honour O_NONBLOCK. */
static void sock_apply_nonblock(int fd)
{
    struct s4_sock *sk = sock_at(fd);
    int fl;
    int want;

    if (sk == NULL)
        return;
    fl = v7_fcntl(fd, S4_F_GETFL, 0);
    if (fl < 0)
        return;
    want = sk->nonblock ? (fl | S4_O_NONBLOCK) : (fl & ~S4_O_NONBLOCK);
    if (want != fl)
        (void)v7_fcntl(fd, S4_F_SETFL, want);
}

static int sock_alloc(int fd)
{
    if (fd < 0 || fd >= S4_MAX_SOCKS)
        return -1;
    memset(&s4_socks[fd], 0, sizeof(s4_socks[fd]));
    s4_socks[fd].used = 1;
    return 0;
}

static int tli_open(void)
{
    int fd;
    int cltime = 0;
    int found;
    struct s4_si_udata ud;

    fd = v7_open("/dev/ticotsord", S4_O_RDWR);
    if (fd < 0)
        return -1;
    found = v7_ioctl(fd, S4_I_FIND, (void *)"sockmod");
    if (found < 0) {
        v7_close(fd);
        return -1;
    }
    if (found == 0 && v7_ioctl(fd, S4_I_PUSH, (void *)"sockmod") < 0) {
        v7_close(fd);
        return -1;
    }
    (void)v7_ioctl(fd, S4_I_SETCLTIME, &cltime);
    (void)v7_ioctl(fd, S4_I_SWROPT, (void *)(long)S4_SNDPIPE);
    memset(&ud, 0, sizeof(ud));
    if (v7_ioctl(fd, S4_SI_GETUDATA, &ud) < 0) {
        v7_close(fd);
        return -1;
    }
    if (sock_alloc(fd) < 0) {
        v7_close(fd);
        return -1;
    }
    return fd;
}

static int build_bind_ux(struct s4_bind_ux *b, const char *path, int create)
{
    struct v7_stat st;

    memset(b, 0, sizeof(*b));
    b->name.sun_family = S4_AF_UNIX;
    if (path == NULL || path[0] == '\0') {
        if (create)
            return 0;
        v7_errno = 22;
        return -1;
    }
    if (create) {
        if (v7_mknod(path, (int)(V7_S_IFIFO | 0600U), 0) < 0)
            return -1;
    }
    memset(&st, 0, sizeof(st));
    if (v7_stat(path, &st) < 0)
        return -1;
    b->ext.size = 8U;
    b->ext.dev = (uint32_t)st.st_dev;
    b->ext.ino = (uint32_t)st.st_ino;
    strncpy(b->name.sun_path, path, sizeof(b->name.sun_path) - 1U);
    return 0;
}

static int tli_do_ioctl(int fd, void *buf, int len, int cmd)
{
    struct s4_strioctl sioc;
    int ret;

    sioc.ic_cmd = cmd;
    sioc.ic_timout = -1;
    sioc.ic_len = len;
    sioc.ic_dp = (char *)buf;
    ret = v7_ioctl(fd, S4_I_STR, &sioc);
    if (ret < 0)
        return -1;
    if (ret != 0)
        return -1;
    return 0;
}

static int tli_bind_common(struct s4_sock *sk, int fd, const char *path)
{
    char buf[160];
    struct s4_t_bind_req *req = (struct s4_t_bind_req *)buf;
    int alen;

    if (build_bind_ux(&sk->laddr, path, 1) < 0)
        return -1;
    alen = (int)sizeof(struct s4_bind_ux);
    memset(buf, 0, sizeof(buf));
    req->prim_type = S4_T_BIND_REQ;
    req->addr_length = (long)alen;
    req->addr_offset = (long)sizeof(*req);
    req->conind_number = 0;
    memcpy(buf + sizeof(*req), &sk->laddr, (size_t)alen);
    if (tli_do_ioctl(fd, buf, (int)sizeof(*req) + alen, S4_TI_BIND) < 0)
        return -1;
    if (*(long *)buf == S4_T_ERROR_ACK || *(long *)buf != S4_T_BIND_ACK)
        return -1;
    sk->bound = 1;
    return 0;
}

static int tli_bind(struct s4_sock *sk, int fd, const char *path)
{
    if (sk->bound)
        return 0;
    return tli_bind_common(sk, fd, path);
}

static int tli_wait_ack(int fd, long prim)
{
    char ctl[512];
    struct s4_strbuf cb;
    union {
        long type;
        struct {
            long prim_type;
            long correct_prim;
        } ok;
        struct {
            long prim_type;
            long error_prim;
            long tli_err;
            long unix_err;
        } err;
    } *p;
    int flags = S4_RS_HIPRI;

    memset(ctl, 0, sizeof(ctl));
    cb.maxlen = (int)sizeof(ctl);
    cb.len = 0;
    cb.buf = ctl;
    if (v7_getmsg(fd, &cb, NULL, &flags) < 0)
        return -1;
    p = (void *)ctl;
    if ((long)cb.len < (long)sizeof(long))
        return -1;
    if (p->type == S4_T_OK_ACK && p->ok.correct_prim == prim)
        return 0;
    if (p->type == S4_T_ERROR_ACK) {
        v7_errno = (int)p->err.unix_err;
        return -1;
    }
    return -1;
}

static int tli_listen(struct s4_sock *sk, int fd, int backlog)
{
    char buf[160];
    struct s4_t_bind_req *req = (struct s4_t_bind_req *)buf;
    int alen = (int)sizeof(struct s4_bind_ux);

    if (!sk->bound)
        return -1;
    memset(buf, 0, sizeof(buf));
    req->prim_type = S4_T_BIND_REQ;
    req->addr_length = (long)alen;
    req->addr_offset = (long)sizeof(*req);
    req->conind_number = (unsigned long)backlog;
    memcpy(buf + sizeof(*req), &sk->laddr, (size_t)alen);
    if (tli_do_ioctl(fd, buf, (int)sizeof(*req) + alen, S4_SI_LISTEN) < 0)
        return -1;
    if (*(long *)buf == S4_T_ERROR_ACK) {
        long *err = (long *)buf;
        if (err[3] > 0)
            v7_errno = (int)err[3];
        return -1;
    }
    if (*(long *)buf != S4_T_BIND_ACK)
        return -1;
    sk->listening = 1;
    return 0;
}

static int tli_connect_request(struct s4_sock *sk, int fd, const char *path)
{
    char buf[200];
    struct s4_bind_ux dest;
    struct s4_t_conn_req *req = (struct s4_t_conn_req *)buf;
    struct s4_strbuf cb;
    int alen = (int)sizeof(struct s4_bind_ux);

    if (!sk->bound && tli_bind(sk, fd, NULL) < 0)
        return -1;
    if (build_bind_ux(&dest, path, 0) < 0)
        return -1;
    memset(buf, 0, sizeof(buf));
    req->prim_type = S4_T_CONN_REQ;
    req->dest_length = (long)alen;
    req->dest_offset = (long)sizeof(*req);
    req->opt_length = 0;
    req->opt_offset = 0;
    memcpy(buf + sizeof(*req), &dest, (size_t)alen);
    cb.maxlen = (int)sizeof(buf);
    cb.len = (int)sizeof(*req) + alen;
    cb.buf = buf;
    if (v7_putmsg(fd, &cb, NULL, 0) < 0)
        return -1;
    return tli_wait_ack(fd, S4_T_CONN_REQ);
}

static int tli_connect_confirm(struct s4_sock *sk, int fd)
{
    char ctl[512];
    char data[64];
    struct s4_strbuf cb;
    struct s4_strbuf db;
    int flags = 0;
    int rc;

    memset(ctl, 0, sizeof(ctl));
    cb.maxlen = (int)sizeof(ctl);
    cb.len = 0;
    cb.buf = ctl;
    db.maxlen = (int)sizeof(data);
    db.len = 0;
    db.buf = data;
    rc = v7_getmsg(fd, &cb, &db, &flags);
    if (rc < 0)
        return -1;
    if ((long)cb.len < (long)sizeof(long))
        return -1;
    if (*(long *)ctl == S4_T_DISCON_IND) {
        long *d = (long *)ctl;
        v7_errno = (d[1] > 0 && d[1] < 200) ? (int)d[1] : 111;
        return -1;
    }
    if (*(long *)ctl != S4_T_CONN_CON) {
        v7_errno = 111;
        return -1;
    }
    sk->connected = 1;
    return 0;
}

static int tli_connect(struct s4_sock *sk, int fd, const char *path)
{
    if (tli_connect_request(sk, fd, path) < 0)
        return -1;
    return tli_connect_confirm(sk, fd);
}

static int tli_accept(struct s4_sock *sk, int fd)
{
    char ctl[512];
    struct s4_strbuf cb;
    char resbuf[32];
    struct s4_t_conn_res *cres = (struct s4_t_conn_res *)resbuf;
    struct s4_strfdinsert sfi;
    struct s4_sock *nsk;
    int flags = 0;
    int nfd;
    int rc;

    memset(ctl, 0, sizeof(ctl));
    cb.maxlen = (int)sizeof(ctl);
    cb.len = 0;
    cb.buf = ctl;
    rc = v7_getmsg(fd, &cb, NULL, &flags);
    if (rc < 0)
        return -1;
    if ((long)cb.len < (long)sizeof(long))
        return -1;
    if (*(long *)ctl != S4_T_CONN_IND)
        return -1;
    nfd = tli_open();
    if (nfd < 0)
        return -1;
    nsk = sock_at(nfd);
    if (nsk == NULL || tli_bind(nsk, nfd, NULL) < 0) {
        sock_clear(nfd);
        v7_close(nfd);
        return -1;
    }
    memset(resbuf, 0, sizeof(resbuf));
    cres->prim_type = S4_T_CONN_RES;
    cres->opt_length = 0;
    cres->opt_offset = 0;
    cres->seq_number = *(long *)(ctl + 20);
    memset(&sfi, 0, sizeof(sfi));
    sfi.ctlbuf.maxlen = (int)sizeof(resbuf);
    sfi.ctlbuf.len = (int)sizeof(*cres);
    sfi.ctlbuf.buf = resbuf;
    sfi.databuf.maxlen = 0;
    sfi.databuf.len = -1;
    sfi.databuf.buf = NULL;
    sfi.fildes = nfd;
    sfi.offset = (int)sizeof(long);
    sfi.flags = 0;
    if (v7_ioctl(fd, S4_I_FDINSERT, &sfi) < 0) {
        sock_clear(nfd);
        v7_close(nfd);
        return -1;
    }
    if (tli_wait_ack(fd, S4_T_CONN_RES) < 0) {
        sock_clear(nfd);
        v7_close(nfd);
        return -1;
    }
    nsk->connected = 1;
    nsk->type = sk->type;
    nsk->family = sk->family;
    return nfd;
}

static char *append_uint(char *p, unsigned int value)
{
    char tmp[12];
    int n = 0;

    do {
        tmp[n++] = (char)('0' + (value % 10U));
        value /= 10U;
    } while (value != 0U);
    while (n > 0)
        *p++ = tmp[--n];
    return p;
}

static int tli_socketpair(int type, int fds[2])
{
    static unsigned int counter;
    char path[64];
    char *p;
    struct s4_sock *srv;
    struct s4_sock *cli;
    int srv_fd;
    int cli_fd;
    int peer_fd;

    if (type != V7_SOCK_STREAM)
        return -1;
    srv_fd = tli_open();
    if (srv_fd < 0)
        return -1;
    srv = sock_at(srv_fd);
    srv->type = type;
    srv->family = V7_AF_UNIX;
    p = path;
    *p++ = '/'; *p++ = 't'; *p++ = 'm'; *p++ = 'p'; *p++ = '/';
    *p++ = '.'; *p++ = 's'; *p++ = '4'; *p++ = 's'; *p++ = 'p';
    *p++ = '-';
    p = append_uint(p, (unsigned int)v7_getpid());
    *p++ = '-';
    p = append_uint(p, ++counter);
    *p = '\0';
    if (tli_bind_common(srv, srv_fd, path) < 0)
        goto fail_srv;
    if (tli_listen(srv, srv_fd, 1) < 0)
        goto fail_unlink;
    cli_fd = tli_open();
    if (cli_fd < 0)
        goto fail_unlink;
    cli = sock_at(cli_fd);
    cli->type = type;
    cli->family = V7_AF_UNIX;
    if (tli_connect_request(cli, cli_fd, path) < 0)
        goto fail_cli;
    peer_fd = tli_accept(srv, srv_fd);
    if (peer_fd < 0)
        goto fail_cli;
    if (tli_connect_confirm(cli, cli_fd) < 0)
        goto fail_peer;
    sock_clear(srv_fd);
    v7_close(srv_fd);
    v7_unlink(path);
    fds[0] = cli_fd;
    fds[1] = peer_fd;
    return 0;

fail_peer:
    sock_clear(peer_fd);
    v7_close(peer_fd);
fail_cli:
    sock_clear(cli_fd);
    v7_close(cli_fd);
fail_unlink:
    v7_unlink(path);
fail_srv:
    sock_clear(srv_fd);
    v7_close(srv_fd);
    return -1;
}

static int tli_recv(int fd, void *buf, int len)
{
    char ctl[512];
    struct s4_strbuf cb;
    struct s4_strbuf db;
    int flags = 0;
    int rc;
    long prim;

    memset(ctl, 0, sizeof(ctl));
    cb.maxlen = (int)sizeof(ctl);
    cb.len = 0;
    cb.buf = ctl;
    db.maxlen = len;
    db.len = 0;
    db.buf = (char *)buf;
    rc = v7_getmsg(fd, &cb, &db, &flags);
    if (rc < 0)
        return -1;
    if ((long)cb.len >= (long)sizeof(long)) {
        prim = *(long *)ctl;
        if (prim == S4_T_ORDREL_IND || prim == S4_T_DISCON_IND)
            return 0;
    }
    if (db.len > 0)
        return db.len;
    return 0;
}

static int tli_shutdown(int fd, int how)
{
    int value = how;

    return tli_do_ioctl(fd, &value, (int)sizeof(value), S4_SI_SHUTDOWN);
}

int v7_socketcall(const struct v7_sock_req *req)
{
    struct s4_sock *sk;
    int fd;
    int rc;

    if (req == NULL)
        return -1;
    switch (req->op) {
    case V7_SOCKOP_SOCKET:
        if (req->a0 != V7_AF_UNIX || req->a1 != V7_SOCK_STREAM)
            return -1;
        fd = tli_open();
        if (fd < 0)
            return -1;
        sk = sock_at(fd);
        sk->family = req->a0;
        sk->type = req->a1;
        return fd;
    case V7_SOCKOP_BIND:
        sk = sock_at(req->a0);
        if (sk == NULL)
            return -1;
        return tli_bind(sk, req->a0, req->path);
    case V7_SOCKOP_LISTEN:
        sk = sock_at(req->a0);
        if (sk == NULL)
            return -1;
        return tli_listen(sk, req->a0, req->a1);
    case V7_SOCKOP_ACCEPT:
        sk = sock_at(req->a0);
        if (sk == NULL || !sk->listening)
            return -1;
        return tli_accept(sk, req->a0);
    case V7_SOCKOP_CONNECT:
        sk = sock_at(req->a0);
        if (sk == NULL)
            return -1;
        return tli_connect(sk, req->a0, req->path);
    case V7_SOCKOP_SEND:
        sk = sock_at(req->a0);
        if (sk == NULL || !sk->connected)
            return -1;
        return v7_write(req->a0, req->buf, (uint32_t)req->a1);
    case V7_SOCKOP_RECV:
        sk = sock_at(req->a0);
        if (sk == NULL)
            return -1;
        rc = tli_recv(req->a0, req->buf, req->a1);
        if (rc < 0 && v7_errno == S4_EAGAIN)
            return -1;
        if (rc <= 0 && sk->connected)
            sk->connected = 0;
        return rc;
    case V7_SOCKOP_SHUTDOWN:
        sk = sock_at(req->a0);
        if (sk == NULL)
            return -1;
        return tli_shutdown(req->a0, req->a1);
    case V7_SOCKOP_NONBLOCK:
        sk = sock_at(req->a0);
        if (sk == NULL)
            return -1;
        sk->nonblock = req->a1 != 0;
        sock_apply_nonblock(req->a0);
        return 0;
    case V7_SOCKOP_SOCKETPAIR:
        if (req->a0 != V7_AF_UNIX || req->out_fds == NULL)
            return -1;
        {
            int pair[2];
            if (tli_socketpair(req->a1, pair) < 0)
                return -1;
            req->out_fds[0] = pair[0];
            req->out_fds[1] = pair[1];
        }
        return 0;
    case V7_SOCKOP_GETPEERCRED:
        if (req->buf == NULL)
            return -1;
        {
            struct v7_ucred *uc = (struct v7_ucred *)req->buf;
            uc->pid = v7_getpid();
            uc->uid = v7_getuid();
            uc->gid = v7_getgid();
        }
        return 0;
    default:
        return -1;
    }
}
