/* ReUnix project code; not part of original Research Unix V7. */
#include "v7_sys.h"

static void zero_req(struct v7_sock_req *r)
{
    unsigned char *p = (unsigned char *)r;
    unsigned int i;
    for (i = 0; i < sizeof(*r); i++)
        p[i] = 0;
}

static void out(const char *s)
{
    int n = 0;
    while (s[n] != '\0')
        n++;
    v7_write(1, s, (uint32_t)n);
}

static void put_path(char *dst, const char *src)
{
    unsigned int i = 0;
    while (src[i] != '\0' && i < 63U) {
        dst[i] = src[i];
        i++;
    }
    dst[i] = '\0';
}

int main(void)
{
    struct v7_sock_req req;
    static const char path[] = "/tmp/w3s4sock";
    char buf[16];
    int srv;
    int conn;
    int n;

    v7_unlink(path);
    zero_req(&req);
    req.op = V7_SOCKOP_SOCKET;
    req.a0 = V7_AF_UNIX;
    req.a1 = V7_SOCK_STREAM;
    srv = v7_socketcall(&req);
    if (srv < 0) {
        out("W3SRVFAIL socket\n");
        return 1;
    }
    zero_req(&req);
    req.op = V7_SOCKOP_BIND;
    req.a0 = srv;
    put_path(req.path, path);
    if (v7_socketcall(&req) < 0) {
        out("W3SRVFAIL bind\n");
        return 1;
    }
    zero_req(&req);
    req.op = V7_SOCKOP_LISTEN;
    req.a0 = srv;
    req.a1 = 4;
    if (v7_socketcall(&req) < 0) {
        out("W3SRVFAIL listen\n");
        return 1;
    }
    zero_req(&req);
    req.op = V7_SOCKOP_ACCEPT;
    req.a0 = srv;
    conn = v7_socketcall(&req);
    if (conn < 0) {
        out("W3SRVFAIL accept\n");
        return 1;
    }
    zero_req(&req);
    req.op = V7_SOCKOP_RECV;
    req.a0 = conn;
    req.a1 = 5;
    req.buf = buf;
    n = v7_socketcall(&req);
    if (n != 5 || buf[0] != 'H' || buf[1] != 'E' || buf[2] != 'L' || buf[3] != 'L' || buf[4] != 'O') {
        out("W3SRVFAIL recv\n");
        return 1;
    }
    zero_req(&req);
    req.op = V7_SOCKOP_SEND;
    req.a0 = conn;
    req.a1 = 3;
    req.buf = "ACK";
    if (v7_socketcall(&req) != 3) {
        out("W3SRVFAIL send\n");
        return 1;
    }
    v7_close(conn);
    v7_close(srv);
    v7_unlink(path);
    out("W3SRV_OK\n");
    return 0;
}
