/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <time.h>
#include <sys/time.h>

int main(void)
{
    struct timespec a, b, res;
    struct timeval tv;
    time_t now;

    CONF_CHECK(clock_gettime(CLOCK_MONOTONIC, &a) == 0, "CLOCK_MONOTONIC");
    {
        struct timespec d;
        d.tv_sec = 0;
        d.tv_nsec = 12000000;
        nanosleep(&d, NULL);
    }
    CONF_CHECK(clock_gettime(CLOCK_MONOTONIC, &b) == 0, "CLOCK_MONOTONIC second");
    CONF_CHECK(b.tv_sec > a.tv_sec || (b.tv_sec == a.tv_sec && b.tv_nsec > a.tv_nsec),
               "monotonic clock advances");
    CONF_CHECK(clock_getres(CLOCK_REALTIME, &res) == 0, "clock_getres");
    CONF_CHECK(res.tv_sec > 0 || res.tv_nsec > 0, "resolution positive");
    now = time(NULL);
    CONF_CHECK(now > 0, "time() positive");
    CONF_CHECK(gettimeofday(&tv, NULL) == 0, "gettimeofday");
    CONF_CHECK(tv.tv_sec > 0, "gettimeofday epoch");
    return conf_finish();
}
