/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <poll.h>

int main(void)
{
    int fds[2];
    struct pollfd p;

    CONF_CHECK(pipe(fds) == 0, "pipe");
    p.fd = fds[1];
    p.events = POLLOUT;
    p.revents = 0;
    CONF_CHECK(poll(&p, 1, 0) == 1 && (p.revents & POLLOUT) != 0,
               "poll POLLOUT on empty pipe");
    close(fds[0]);
    close(fds[1]);
    return conf_finish();
}
