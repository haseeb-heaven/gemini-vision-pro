/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <pthread.h>

int main(void)
{
    pthread_rwlock_t rw;

    CONF_CHECK(pthread_rwlock_init(&rw, NULL) == 0, "rwlock init");
    CONF_CHECK(pthread_rwlock_tryrdlock(&rw) == 0, "tryrdlock free");
    CONF_CHECK(pthread_rwlock_trywrlock(&rw) == EBUSY,
               "trywrlock while read-held -> EBUSY");
    CONF_CHECK(pthread_rwlock_unlock(&rw) == 0, "unlock read");
    CONF_CHECK(pthread_rwlock_trywrlock(&rw) == 0, "trywrlock after release");
    CONF_CHECK(pthread_rwlock_tryrdlock(&rw) == EBUSY,
               "tryrdlock while write-held -> EBUSY");
    CONF_CHECK(pthread_rwlock_unlock(&rw) == 0, "unlock write");
    CONF_CHECK(pthread_rwlock_destroy(&rw) == 0, "rwlock destroy");
    return conf_finish();
}
