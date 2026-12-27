/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <time.h>
#include <signal.h>

static volatile int got_signal = 0;

static void on_signal(int sig)
{
    (void)sig;
    got_signal++;
}

static long long nanos_between(const struct timespec *a, const struct timespec *b)
{
    return (long long)(b->tv_sec - a->tv_sec) * 1000000000LL +
           (long long)(b->tv_nsec - a->tv_nsec);
}

int main(void)
{
    struct timespec t0, t1, res, req, rem;
    struct sigevent sev;
    struct itimerspec its, cur, old;
    struct sigaction sa;
    timer_t tid;
    long long elapsed;
    int before;
    int i;

    CONF_CHECK(clock_gettime(CLOCK_REALTIME, &t0) == 0, "clock_gettime realtime");
    CONF_CHECK(t0.tv_sec > 0 && t0.tv_nsec >= 0 && t0.tv_nsec < 1000000000,
               "realtime epoch and nsec range");
    CONF_CHECK(clock_gettime(CLOCK_MONOTONIC, &t0) == 0 && t0.tv_nsec >= 0 &&
               t0.tv_nsec < 1000000000, "clock_gettime monotonic");
    CONF_CHECK(clock_getres(CLOCK_MONOTONIC, &res) == 0 && res.tv_sec == 0 &&
               res.tv_nsec > 0 && res.tv_nsec <= 1000000000, "clock_getres");
    CONF_CHECK(clock_gettime(99, &t1) == -1 && errno == EINVAL,
               "invalid clock id EINVAL");

    req.tv_sec = 0;
    req.tv_nsec = 60000000;
    rem.tv_sec = 0;
    rem.tv_nsec = 0;
    CONF_CHECK(nanosleep(&req, &rem) == 0, "nanosleep");
    CONF_CHECK(clock_gettime(CLOCK_MONOTONIC, &t1) == 0, "monotonic after sleep");
    elapsed = nanos_between(&t0, &t1);
    CONF_CHECK(elapsed >= 20000000LL, "nanosleep consumed at least a tick");

    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_signal;
    CONF_CHECK(sigaction(SIGUSR1, &sa, NULL) == 0, "sigaction SIGUSR1");

    memset(&sev, 0, sizeof(sev));
    sev.sigev_notify = SIGEV_SIGNAL;
    sev.sigev_signo = SIGUSR1;
    sev.sigev_value.sival_int = 7;
    CONF_CHECK(timer_create(CLOCK_MONOTONIC, &sev, &tid) == 0,
               "timer_create SIGEV_SIGNAL");
    its.it_interval.tv_sec = 0;
    its.it_interval.tv_nsec = 0;
    its.it_value.tv_sec = 0;
    its.it_value.tv_nsec = 50000000;
    old.it_interval.tv_sec = 0;
    old.it_interval.tv_nsec = 0;
    old.it_value.tv_sec = 0;
    old.it_value.tv_nsec = 0;
    CONF_CHECK(timer_settime(tid, 0, &its, &old) == 0, "timer_settime");
    memset(&cur, 0, sizeof(cur));
    CONF_CHECK(timer_gettime(tid, &cur) == 0 &&
               (cur.it_value.tv_sec > 0 || cur.it_value.tv_nsec > 0),
               "timer_gettime reports armed timer");

    for (i = 0; i < 80 && got_signal == 0; i++) {
        struct timespec wait;
        wait.tv_sec = 0;
        wait.tv_nsec = 25000000;
        nanosleep(&wait, NULL);
    }
    CONF_CHECK(got_signal > 0, "timer delivered SIGUSR1");
    memset(&cur, 0, sizeof(cur));
    CONF_CHECK(timer_gettime(tid, &cur) == 0 && cur.it_value.tv_sec == 0 &&
               cur.it_value.tv_nsec == 0, "one-shot timer disarmed");
    CONF_CHECK(timer_getoverrun(tid) == 0, "timer_getoverrun");
    CONF_CHECK(timer_delete(tid) == 0, "timer_delete");
    errno = 0;
    CONF_CHECK(timer_delete(tid) == -1 && errno == EINVAL,
               "deleted timer id is rejected");

    before = got_signal;
    memset(&sev, 0, sizeof(sev));
    sev.sigev_notify = SIGEV_NONE;
    CONF_CHECK(timer_create(CLOCK_MONOTONIC, &sev, &tid) == 0,
               "timer_create SIGEV_NONE");
    its.it_value.tv_nsec = 30000000;
    CONF_CHECK(timer_settime(tid, 0, &its, NULL) == 0,
               "timer_settime SIGEV_NONE");
    {
        struct timespec wait;
        wait.tv_sec = 0;
        wait.tv_nsec = 100000000;
        nanosleep(&wait, NULL);
    }
    CONF_CHECK(got_signal == before, "SIGEV_NONE timer delivers no signal");
    CONF_CHECK(timer_delete(tid) == 0, "timer_delete SIGEV_NONE");

    req.tv_sec = 0;
    req.tv_nsec = 20000000;
    CONF_CHECK(clock_nanosleep(CLOCK_MONOTONIC, 0, &req, NULL) == 0,
               "clock_nanosleep relative");
    CONF_CHECK(clock_gettime(CLOCK_MONOTONIC, &req) == 0, "clock_gettime for abtime");
    req.tv_nsec += 20000000;
    if (req.tv_nsec >= 1000000000) {
        req.tv_nsec -= 1000000000;
        req.tv_sec += 1;
    }
    CONF_CHECK(clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &req, NULL) == 0,
               "clock_nanosleep TIMER_ABSTIME");
    return conf_finish();
}
