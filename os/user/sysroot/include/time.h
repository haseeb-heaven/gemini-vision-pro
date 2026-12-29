/* ReUnix project code; not part of original Research Unix V7. */
#ifndef _TRUEUNIX_TIME_H
#define _TRUEUNIX_TIME_H

#ifdef __cplusplus
extern "C" {
#endif

#include <sys/types.h>

struct timespec {
    time_t tv_sec;
    int32_t tv_nsec;
};

#define CLOCK_REALTIME  0
#define CLOCK_MONOTONIC 1
#define CLOCK_PROCESS_CPUTIME_ID 2

#define TIMER_ABSTIME 1

typedef int clockid_t;
typedef int timer_t;

union sigval {
    int sival_int;
    void *sival_ptr;
};

#define SIGEV_SIGNAL 0
#define SIGEV_NONE   1
#define SIGEV_THREAD 2

struct sigevent {
    int sigev_notify;
    int sigev_signo;
    union sigval sigev_value;
    void (*sigev_notify_function)(union sigval);
    void *sigev_notify_attributes;
};

struct itimerspec {
    struct timespec it_interval;
    struct timespec it_value;
};

#define CLOCKS_PER_SEC 1000000L
clock_t clock(void);
int clock_gettime(int clk_id, struct timespec *tp);
int clock_getres(int clk_id, struct timespec *res);
int clock_settime(int clk_id, const struct timespec *tp);
int clock_nanosleep(clockid_t clock_id, int flags, const struct timespec *rqtp, struct timespec *rmtp);
int nanosleep(const struct timespec *req, struct timespec *rem);
int timer_create(clockid_t clockid, const struct sigevent *sevp, timer_t *timerid);
int timer_settime(timer_t timerid, int flags, const struct itimerspec *new_value,
                  struct itimerspec *old_value);
int timer_gettime(timer_t timerid, struct itimerspec *curr_value);
int timer_delete(timer_t timerid);
int timer_getoverrun(timer_t timerid);

struct tm {
    int tm_sec;
    int tm_min;
    int tm_hour;
    int tm_mday;
    int tm_mon;
    int tm_year;
    int tm_wday;
    int tm_yday;
    int tm_isdst;
};

time_t time(time_t *tloc);
struct tm *localtime(const time_t *timep);
struct tm *gmtime(const time_t *timep);
time_t mktime(struct tm *tm);

size_t strftime(char *output, size_t capacity, const char *format, const struct tm *tm_pointer);
struct tm *gmtime_r(const time_t *timep, struct tm *result);
struct tm *localtime_r(const time_t *timep, struct tm *result);
char *ctime(const time_t *timep);
char *asctime(const struct tm *tm_pointer);
double difftime(time_t end, time_t beginning);
time_t mktime(struct tm *tm);
time_t timegm(struct tm *tm);
int clock_settime(int clk_id, const struct timespec *tp);
extern long timezone;
extern int daylight;
extern char *tzname[2];
void tzset(void);

#ifdef __cplusplus
}
#endif
#endif
