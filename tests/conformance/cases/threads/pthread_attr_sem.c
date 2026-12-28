/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <pthread.h>

static void *noop(void *arg) { return arg; }

int main(void)
{
    pthread_attr_t attr;
    size_t size = 0;
    pthread_t t;
    int r;

    CONF_CHECK(pthread_attr_init(&attr) == 0, "pthread_attr_init");
    CONF_CHECK(pthread_attr_getstacksize(&attr, &size) == 0 && size > 0,
               "default stack size positive");
    CONF_CHECK(pthread_attr_setstacksize(&attr, 65536) == 0, "set stack size");
    size = 0;
    CONF_CHECK(pthread_attr_getstacksize(&attr, &size) == 0 && size == 65536,
               "get stack size matches");
    CONF_CHECK(pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_JOINABLE) == 0,
               "set detachstate");
    r = pthread_create(&t, &attr, noop, (void *)1);
    CONF_CHECK(r == 0, "create with attr");
    if (r == 0) {
        void *res = NULL;
        CONF_CHECK(pthread_join(t, &res) == 0 && res == (void *)1,
                   "join with attr returns value");
    }
    CONF_CHECK(pthread_attr_destroy(&attr) == 0, "pthread_attr_destroy");
    return conf_finish();
}
