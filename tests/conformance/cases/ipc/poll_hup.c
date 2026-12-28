/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <poll.h>

int main(void)
{
    int fds[2];
    struct pollfd p;
    int r;

    CONF_CHECK(pipe(fds) == 0, "pipe");
    close(fds[1]);
    p.fd = fds[0];
    p.events = POLLIN;
    p.revents = 0;
    r = poll(&p, 1, 100);
    CONF_CHECK(r == 1 && (p.revents & POLLHUP) != 0, "poll closed writer -> POLLHUP");
    p.fd = 99;
    p.events = POLLIN;
    p.revents = 0;
    r = poll(&p, 1, 0);
    CONF_CHECK(r == 1 && (p.revents & POLLNVAL) != 0, "poll bad fd -> POLLNVAL");
    close(fds[0]);
    return conf_finish();
}
