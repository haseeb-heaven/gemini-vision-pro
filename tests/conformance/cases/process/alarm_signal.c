/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <signal.h>
#include <time.h>

static volatile int fired = 0;
static void handler(int sig) { (void)sig; fired = 1; }

int main(void)
{
    struct sigaction sa;
    unsigned int prev;
    int i;

    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handler;
    sigemptyset(&sa.sa_mask);
    CONF_CHECK(sigaction(SIGALRM, &sa, NULL) == 0, "install SIGALRM handler");
    prev = alarm(1);
    CONF_CHECK(prev == 0, "alarm returned no previous timer");
    for (i = 0; i < 300 && !fired; i++) {
        struct timespec ts;
        ts.tv_sec = 0;
        ts.tv_nsec = 10000000;
        nanosleep(&ts, NULL);
    }
    CONF_CHECK(fired == 1, "alarm(1) delivered SIGALRM");
    CONF_CHECK(alarm(0) < 10, "alarm(0) cancels remaining timer");
    return conf_finish();
}
