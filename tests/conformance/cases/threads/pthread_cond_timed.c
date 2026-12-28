/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <pthread.h>
#include <time.h>

int main(void)
{
    pthread_mutex_t m;
    pthread_cond_t c;
    struct timespec ts;
    int r;

    CONF_CHECK(pthread_mutex_init(&m, NULL) == 0, "mutex init");
    CONF_CHECK(pthread_cond_init(&c, NULL) == 0, "cond init");
    CONF_CHECK(clock_gettime(CLOCK_REALTIME, &ts) == 0, "clock_gettime");
    if (ts.tv_sec == 0)
        ts.tv_sec = 1;
    ts.tv_sec -= 1;
    ts.tv_nsec = 0;
    CONF_CHECK(pthread_mutex_lock(&m) == 0, "mutex lock");
    r = pthread_cond_timedwait(&c, &m, &ts);
    CONF_CHECK(r == ETIMEDOUT, "cond_timedwait past deadline -> ETIMEDOUT");
    CONF_CHECK(pthread_mutex_unlock(&m) == 0, "mutex reacquired and unlocked");
    CONF_CHECK(pthread_cond_destroy(&c) == 0, "cond destroy");
    CONF_CHECK(pthread_mutex_destroy(&m) == 0, "mutex destroy");
    return conf_finish();
}
