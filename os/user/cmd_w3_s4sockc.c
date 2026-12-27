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
    int cli;
    int n;
    int tries = 0;
    int rc;

    zero_req(&req);
    req.op = V7_SOCKOP_SOCKET;
    req.a0 = V7_AF_UNIX;
    req.a1 = V7_SOCK_STREAM;
    cli = v7_socketcall(&req);
    if (cli < 0) {
        out("W3CLIFAIL socket\n");
        return 1;
    }
    for (tries = 0; tries < 20; tries++) {
        zero_req(&req);
        req.op = V7_SOCKOP_CONNECT;
        req.a0 = cli;
        put_path(req.path, path);
        rc = v7_socketcall(&req);
        if (rc == 0)
            break;
        (void)v7_poll(NULL, 0, 200);
    }
    if (rc != 0) {
        out("W3CLIFAIL connect\n");
        return 1;
    }
    zero_req(&req);
    req.op = V7_SOCKOP_SEND;
    req.a0 = cli;
    req.a1 = 5;
    req.buf = "HELLO";
    if (v7_socketcall(&req) != 5) {
        out("W3CLIFAIL send\n");
        return 1;
    }
    zero_req(&req);
    req.op = V7_SOCKOP_RECV;
    req.a0 = cli;
    req.a1 = 3;
    req.buf = buf;
    n = v7_socketcall(&req);
    if (n != 3 || buf[0] != 'A' || buf[1] != 'C' || buf[2] != 'K') {
        out("W3CLIFAIL recv\n");
        return 1;
    }
    v7_close(cli);
    out("W3CLI_OK\n");
    return 0;
}
