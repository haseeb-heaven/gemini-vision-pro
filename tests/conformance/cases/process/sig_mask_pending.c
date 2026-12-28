/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <signal.h>
#include <time.h>

static volatile int got = 0;
static void handler(int sig) { (void)sig; got++; }

int main(void)
{
    struct sigaction sa;
    sigset_t block, old;

    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handler;
    CONF_CHECK(sigaction(SIGUSR1, &sa, NULL) == 0, "sigaction SIGUSR1");
    sigemptyset(&block);
    sigaddset(&block, SIGUSR1);
    CONF_CHECK(sigprocmask(SIG_BLOCK, &block, &old) == 0, "block SIGUSR1");
    CONF_CHECK(raise(SIGUSR1) == 0, "raise blocked signal");
    CONF_CHECK(got == 0, "handler not run while blocked");
    CONF_CHECK(sigprocmask(SIG_SETMASK, &old, NULL) == 0, "restore mask");
    if (got == 0) {
        int i;
        for (i = 0; i < 100 && got == 0; i++) {
            struct timespec ts;
            ts.tv_sec = 0;
            ts.tv_nsec = 2000000;
            nanosleep(&ts, NULL);
        }
    }
    CONF_CHECK(got == 1, "pending signal delivered on unblock");
    return conf_finish();
}
