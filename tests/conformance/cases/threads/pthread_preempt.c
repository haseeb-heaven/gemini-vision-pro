/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <pthread.h>

static volatile int started;
static int counter;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_key_t tls_key;

static void *spinner(void *arg)
{
    while (!started)
        ;
    return arg;
}

static void *worker(void *arg)
{
    int i;
    int id = (int)(long)arg;

    started = 1;
    pthread_setspecific(tls_key, (void *)(long)(id * 100));
    for (i = 0; i < 100; i++) {
        pthread_mutex_lock(&lock);
        counter++;
        pthread_mutex_unlock(&lock);
        pthread_yield();
    }
    return (void *)(long)(id * 10 + (int)(long)pthread_getspecific(tls_key));
}

int main(void)
{
    pthread_t spin_thread;
    pthread_t first;
    pthread_t second;
    void *ret1 = NULL;
    void *ret2 = NULL;

    CONF_CHECK(pthread_key_create(&tls_key, NULL) == 0, "pthread_key_create");
    CONF_CHECK(pthread_create(&spin_thread, NULL, spinner, (void *)5) == 0, "spawn spun thread");
    CONF_CHECK(pthread_create(&first, NULL, worker, (void *)1) == 0, "spawn worker 1");
    CONF_CHECK(pthread_create(&second, NULL, worker, (void *)2) == 0, "spawn worker 2");
    CONF_CHECK(pthread_join(spin_thread, NULL) == 0, "join spun thread");
    CONF_CHECK(pthread_join(first, &ret1) == 0, "join worker 1");
    CONF_CHECK(pthread_join(second, &ret2) == 0, "join worker 2");
    CONF_CHECK(counter == 200, "mutex-protected counter");
    CONF_CHECK((long)ret1 == 110L && (long)ret2 == 220L, "per-thread TLS values");
    return conf_finish();
}
