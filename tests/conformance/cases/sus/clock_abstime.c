/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <time.h>

int main(void)
{
    struct timespec target, now;
    int r;

    CONF_CHECK(clock_gettime(CLOCK_REALTIME, &now) == 0, "clock_gettime");
    target = now;
    r = clock_nanosleep(CLOCK_REALTIME, TIMER_ABSTIME, &target, NULL);
    CONF_CHECK(r == 0, "clock_nanosleep TIMER_ABSTIME returns 0 when due");
    target.tv_nsec = 1000000000;
    r = clock_nanosleep(CLOCK_REALTIME, 0, &target, NULL);
    CONF_CHECK(r == EINVAL, "clock_nanosleep invalid nsec -> EINVAL");
    return conf_finish();
}
