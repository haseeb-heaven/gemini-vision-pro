/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <sys/socket.h>
#include <sys/un.h>

int main(void)
{
    int sv[2];
    struct sockaddr_un addr;
    socklen_t len;
    int r;

    CONF_CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");
    memset(&addr, 0, sizeof(addr));
    len = sizeof(addr);
    r = getsockname(sv[0], (struct sockaddr *)&addr, &len);
    CONF_CHECK(r == 0 && addr.sun_family == AF_UNIX, "getsockname AF_UNIX");
    memset(&addr, 0, sizeof(addr));
    len = sizeof(addr);
    r = getpeername(sv[0], (struct sockaddr *)&addr, &len);
    CONF_CHECK(r == 0 && addr.sun_family == AF_UNIX, "getpeername AF_UNIX");
    errno = 0;
    CONF_CHECK(getpeername(0, (struct sockaddr *)&addr, &len) == -1 && errno == ENOTSOCK,
               "getpeername non-socket -> ENOTSOCK");
    close(sv[0]);
    close(sv[1]);

    {
        int u = socket(AF_INET, SOCK_DGRAM, 0);

        CONF_CHECK(u >= 0, "unconnected udp socket");
        if (u >= 0) {
            len = sizeof(addr);
            errno = 0;
            CONF_CHECK(getpeername(u, (struct sockaddr *)&addr, &len) == -1 &&
                       errno == ENOTCONN,
                       "getpeername unconnected udp -> ENOTCONN");
            close(u);
        }
    }
    return conf_finish();
}
