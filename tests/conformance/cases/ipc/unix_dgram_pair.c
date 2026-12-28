/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <sys/socket.h>

int main(void)
{
    int sv[2];
    char buf[8];

    int r = socketpair(AF_UNIX, SOCK_DGRAM, 0, sv);
    CONF_CHECK(r == 0, "socketpair DGRAM");
    if (r == 0) {
        CONF_CHECK(send(sv[0], "dgram", 5, 0) == 5, "send datagram");
        memset(buf, 0, sizeof(buf));
        CONF_CHECK(recv(sv[1], buf, sizeof(buf), 0) == 5 && strcmp(buf, "dgram") == 0,
                   "recv datagram payload");
        close(sv[0]);
        close(sv[1]);
    }
    return conf_finish();
}
