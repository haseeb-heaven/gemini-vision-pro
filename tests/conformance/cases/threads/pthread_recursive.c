/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <pthread.h>

int main(void)
{
    pthread_mutex_t m;
    pthread_mutexattr_t attr;

    CONF_CHECK(pthread_mutexattr_init(&attr) == 0, "mutexattr init");
    CONF_CHECK(pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE) == 0,
               "set recursive type");
    CONF_CHECK(pthread_mutex_init(&m, &attr) == 0, "recursive mutex init");
    CONF_CHECK(pthread_mutex_lock(&m) == 0, "first lock");
    CONF_CHECK(pthread_mutex_lock(&m) == 0, "recursive lock");
    CONF_CHECK(pthread_mutex_unlock(&m) == 0, "inner unlock");
    CONF_CHECK(pthread_mutex_trylock(&m) == EBUSY, "still held after inner unlock");
    CONF_CHECK(pthread_mutex_unlock(&m) == 0, "outer unlock");
    CONF_CHECK(pthread_mutex_trylock(&m) == 0, "free after outer unlock");
    CONF_CHECK(pthread_mutex_unlock(&m) == 0, "final unlock");
    CONF_CHECK(pthread_mutex_destroy(&m) == 0, "destroy");
    CONF_CHECK(pthread_mutexattr_destroy(&attr) == 0, "mutexattr destroy");
    return conf_finish();
}
