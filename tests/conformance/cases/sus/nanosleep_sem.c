/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <time.h>

int main(void)
{
    struct timespec req, a, b, rem;
    int r;

    req.tv_sec = 0;
    req.tv_nsec = 1000000000;
    errno = 0;
    r = nanosleep(&req, NULL);
    CONF_CHECK(r == -1 && errno == EINVAL, "nanosleep nsec == 1e9 -> EINVAL");
    req.tv_nsec = -1;
    errno = 0;
    r = nanosleep(&req, NULL);
    CONF_CHECK(r == -1 && errno == EINVAL, "nanosleep negative nsec -> EINVAL");
    req.tv_sec = 0;
    req.tv_nsec = 20000000;
    clock_gettime(CLOCK_MONOTONIC, &a);
    CONF_CHECK(nanosleep(&req, &rem) == 0, "nanosleep 20ms");
    clock_gettime(CLOCK_MONOTONIC, &b);
    CONF_CHECK(b.tv_sec > a.tv_sec || b.tv_nsec >= a.tv_nsec, "time elapsed");
    return conf_finish();
}
