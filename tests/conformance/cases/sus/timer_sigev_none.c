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
    struct itimerspec its;
    timer_t tid;
    int i;

    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handler;
    sigaction(SIGALRM, &sa, NULL);
    memset(&sev, 0, sizeof(sev));
    sev.sigev_notify = SIGEV_NONE;
    CONF_CHECK(timer_create(CLOCK_MONOTONIC, &sev, &tid) == 0, "timer_create SIGEV_NONE");
    its.it_value.tv_sec = 0;
    its.it_value.tv_nsec = 20000000;
    its.it_interval.tv_sec = 0;
    its.it_interval.tv_nsec = 0;
    CONF_CHECK(timer_settime(tid, 0, &its, NULL) == 0, "arm SIGEV_NONE timer");
    for (i = 0; i < 80; i++) {
        struct timespec p;
        p.tv_sec = 0;
        p.tv_nsec = 5000000;
        nanosleep(&p, NULL);
    }
    CONF_CHECK(fired == 0, "SIGEV_NONE delivers no signal");
    CONF_CHECK(timer_delete(tid) == 0, "timer_delete SIGEV_NONE");
    return conf_finish();
}
