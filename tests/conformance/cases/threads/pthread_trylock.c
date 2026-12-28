/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <pthread.h>

int main(void)
{
    pthread_mutex_t m;
    int r;

    CONF_CHECK(pthread_mutex_init(&m, NULL) == 0, "mutex init");
    CONF_CHECK(pthread_mutex_lock(&m) == 0, "mutex lock");
    r = pthread_mutex_trylock(&m);
    CONF_CHECK(r == EBUSY, "trylock held mutex -> EBUSY");
    CONF_CHECK(pthread_mutex_unlock(&m) == 0, "mutex unlock");
    CONF_CHECK(pthread_mutex_trylock(&m) == 0, "trylock free mutex succeeds");
    CONF_CHECK(pthread_mutex_unlock(&m) == 0, "unlock after trylock");
    CONF_CHECK(pthread_mutex_destroy(&m) == 0, "mutex destroy");
    return conf_finish();
}
