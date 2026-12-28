/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <pthread.h>

static int once_calls = 0;
static void init_once(void) { once_calls++; }

int main(void)
{
    pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_t self = pthread_self();

    CONF_CHECK(self != 0, "pthread_self nonzero");
    CONF_CHECK(pthread_equal(self, pthread_self()) != 0, "pthread_equal self");
    CONF_CHECK(pthread_once(&once, init_once) == 0, "pthread_once first");
    CONF_CHECK(pthread_once(&once, init_once) == 0, "pthread_once second");
    CONF_CHECK(once_calls == 1, "initializer ran exactly once");
    CONF_CHECK(pthread_yield() == 0, "pthread_yield");
    return conf_finish();
}
