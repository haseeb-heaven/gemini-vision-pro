/* ReUnix project code; not part of original Research Unix V7. */
/*
 * POSIX realtime library over the ReUnix kernel realtime syscall
 * (v7_rtcall): clocks, nanosleep, and POSIX timers with signal
 * notification. The kernel runs the timers from the 60 Hz clock interrupt.
 */

#include <errno.h>
#include <signal.h>
#include <stddef.h>
#include <time.h>
#include <sys/time.h>
#include "v7_sys.h"

static int rt_call(int op, int a0, int a1, int a2, int a3, int a4)
{
    int r = v7_rtcall(op, a0, a1, a2, a3, a4);

    if (r < 0)
        errno = v7_errno;
    return r;
}

int clock_gettime(int clk_id, struct timespec *tp)
{
    if (tp == NULL) {
        errno = EFAULT;
        return -1;
    }
#ifdef REUNIX_SVR4
    if (clk_id == CLOCK_MONOTONIC) {
        long tms[4];
        long ticks = v7_times(tms);

        if (ticks >= 0) {
            tp->tv_sec = (time_t)(ticks / 100L);
            tp->tv_nsec = (long)((ticks % 100L) * 10000000L);
            return 0;
        }
    }
#endif
    if (rt_call(V7_RT_CLOCK_GETTIME, clk_id, (int)(size_t)tp, 0, 0, 0) == 0)
        return 0;
    if (clk_id == CLOCK_REALTIME || clk_id == CLOCK_MONOTONIC) {
        struct timeval tv;

        if (gettimeofday(&tv, NULL) == 0) {
            tp->tv_sec = tv.tv_sec;
            tp->tv_nsec = (int32_t)tv.tv_usec * 1000;
            return 0;
        }
    }
    return -1;
}

int clock_settime(int clk_id, const struct timespec *tp)
{
    if (tp == NULL) {
        errno = EFAULT;
        return -1;
    }
    return rt_call(V7_RT_CLOCK_SETTIME, clk_id, (int)(size_t)tp, 0, 0, 0) < 0 ? -1 : 0;
}

int clock_getres(int clk_id, struct timespec *res)
{
    return rt_call(V7_RT_CLOCK_GETRES, clk_id, (int)(size_t)res, 0, 0, 0) < 0 ? -1 : 0;
}

clock_t clock(void)
{
    struct timespec ts;

    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) == 0)
        return (clock_t)(ts.tv_sec * CLOCKS_PER_SEC +
                         ts.tv_nsec / (1000000000L / CLOCKS_PER_SEC));
    {
        struct timeval tv;
        if (gettimeofday(&tv, NULL) == 0)
            return (clock_t)(tv.tv_sec * CLOCKS_PER_SEC +
                             (tv.tv_usec * CLOCKS_PER_SEC) / 1000000L);
    }
    return (clock_t)0;
}

int nanosleep(const struct timespec *request, struct timespec *remaining)
{
    if (request == NULL) {
        errno = EFAULT;
        return -1;
    }
    if (request->tv_sec < 0 || request->tv_nsec < 0 ||
        request->tv_nsec >= 1000000000) {
        errno = EINVAL;
        return -1;
    }
#ifdef REUNIX_SVR4
    {
        long ms = (long)request->tv_sec * 1000L +
                  (long)(request->tv_nsec + 999999L) / 1000000L;

        if (ms > 0)
            v7_poll(NULL, 0U, (int32_t)ms);
        if (remaining != NULL) {
            remaining->tv_sec = 0;
            remaining->tv_nsec = 0;
        }
        return 0;
    }
#endif
    return rt_call(V7_RT_NANOSLEEP, 0, 0, (int)(size_t)request,
                   (int)(size_t)remaining, 0) < 0 ? -1 : 0;
}

int clock_nanosleep(clockid_t clock_id, int flags, const struct timespec *rqtp,
                    struct timespec *rmtp)
{
    if (rqtp == NULL)
        return EFAULT;
    if (clock_id != CLOCK_REALTIME && clock_id != CLOCK_MONOTONIC)
        return EINVAL;
    if (rqtp->tv_sec < 0 || rqtp->tv_nsec < 0 || rqtp->tv_nsec >= 1000000000)
        return EINVAL;
    if ((flags & TIMER_ABSTIME) == 0) {
        if (nanosleep(rqtp, rmtp) == 0)
            return 0;
        return errno;
    }
    for (;;) {
        struct timespec now;
        struct timespec delta;

        if (clock_gettime(clock_id, &now) != 0)
            return errno;
        if (now.tv_sec > rqtp->tv_sec ||
            (now.tv_sec == rqtp->tv_sec && now.tv_nsec >= rqtp->tv_nsec))
            return 0;
        delta.tv_sec = rqtp->tv_sec - now.tv_sec;
        delta.tv_nsec = rqtp->tv_nsec - now.tv_nsec;
        if (delta.tv_nsec < 0) {
            delta.tv_nsec += 1000000000;
            delta.tv_sec -= 1;
        }
        if (nanosleep(&delta, NULL) != 0)
            return errno;
    }
}

int timer_create(clockid_t clockid, const struct sigevent *sevp, timer_t *timerid)
{
    int notify = SIGEV_SIGNAL;
    int signo = SIGALRM;
    int value = 0;
    int r;

    if (timerid == NULL) {
        errno = EFAULT;
        return -1;
    }
    if (sevp != NULL) {
        notify = sevp->sigev_notify;
        if (notify == SIGEV_THREAD) {
            errno = ENOTSUP;
            return -1;
        }
        if (notify == SIGEV_SIGNAL) {
            signo = sevp->sigev_signo;
            value = sevp->sigev_value.sival_int;
        }
    }
    r = rt_call(V7_RT_TIMER_CREATE, notify, signo, value, (int)clockid,
                (int)(size_t)timerid);
    return r < 0 ? -1 : 0;
}

int timer_settime(timer_t timerid, int flags, const struct itimerspec *new_value,
                  struct itimerspec *old_value)
{
    if (new_value == NULL) {
        errno = EINVAL;
        return -1;
    }
    return rt_call(V7_RT_TIMER_SETTIME, (int)timerid, flags,
                   (int)(size_t)new_value, (int)(size_t)old_value, 0) < 0 ? -1 : 0;
}

int timer_gettime(timer_t timerid, struct itimerspec *curr_value)
{
    if (curr_value == NULL) {
        errno = EFAULT;
        return -1;
    }
    return rt_call(V7_RT_TIMER_GETTIME, (int)timerid, (int)(size_t)curr_value,
                   0, 0, 0) < 0 ? -1 : 0;
}

int timer_delete(timer_t timerid)
{
    return rt_call(V7_RT_TIMER_DELETE, (int)timerid, 0, 0, 0, 0) < 0 ? -1 : 0;
}

int timer_getoverrun(timer_t timerid)
{
    int r = rt_call(V7_RT_TIMER_GETOVERRUN, (int)timerid, 0, 0, 0, 0);

    return r < 0 ? -1 : r;
}
