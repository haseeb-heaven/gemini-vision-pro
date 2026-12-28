/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <signal.h>

static volatile int got = 0;
static void handler(int sig) { (void)sig; got = 1; }

int main(void)
{
    int fds[2];
    struct sigaction sa;
    ssize_t r;

    CONF_CHECK(pipe(fds) == 0, "pipe");
    close(fds[0]);
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handler;
    CONF_CHECK(sigaction(SIGPIPE, &sa, NULL) == 0, "install SIGPIPE handler");
    errno = 0;
    r = write(fds[1], "x", 1);
    CONF_CHECK(r == -1 && errno == EPIPE, "write broken pipe -> EPIPE");
    CONF_CHECK(got == 1, "SIGPIPE delivered");
    close(fds[1]);
    return conf_finish();
}
