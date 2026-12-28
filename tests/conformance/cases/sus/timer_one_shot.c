/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <signal.h>
#include <time.h>

static volatile int fired = 0;
static void handler(int sig) { (void)sig; fired++; }

int main(void)
{
    struct sigaction sa;
    struct sigevent sev;
    struct itimerspec its, cur;
    timer_t tid;
    int i;

    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handler;
    sigemptyset(&sa.sa_mask);
    CONF_CHECK(sigaction(SIGALRM, &sa, NULL) == 0, "install SIGALRM handler");
    memset(&sev, 0, sizeof(sev));
    sev.sigev_notify = SIGEV_SIGNAL;
    sev.sigev_signo = SIGALRM;
    CONF_CHECK(timer_create(CLOCK_MONOTONIC, &sev, &tid) == 0, "timer_create");
    its.it_value.tv_sec = 0;
    its.it_value.tv_nsec = 40000000;
    its.it_interval.tv_sec = 0;
    its.it_interval.tv_nsec = 0;
    CONF_CHECK(timer_settime(tid, 0, &its, NULL) == 0, "timer_settime one-shot");
    for (i = 0; i < 200 && !fired; i++) {
        struct timespec p;
        p.tv_sec = 0;
        p.tv_nsec = 5000000;
        nanosleep(&p, NULL);
    }
    CONF_CHECK(fired == 1, "one-shot timer delivered exactly once");
    CONF_CHECK(timer_gettime(tid, &cur) == 0, "timer_gettime");
    CONF_CHECK(cur.it_value.tv_sec == 0 && cur.it_value.tv_nsec == 0,
               "disarmed after fire");
    CONF_CHECK(timer_delete(tid) == 0, "timer_delete");
    errno = 0;
    CONF_CHECK(timer_delete(tid) == -1 && errno == EINVAL,
               "timer_delete invalid -> EINVAL");
    return conf_finish();
}
