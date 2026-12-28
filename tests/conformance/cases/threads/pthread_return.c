/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <pthread.h>

static void *worker(void *arg)
{
    int v = *(int *)arg;
    return (void *)(long)(v * 3);
}

int main(void)
{
    pthread_t t;
    void *result = NULL;
    int arg = 14;
    int r;

    r = pthread_create(&t, NULL, worker, &arg);
    CONF_CHECK(r == 0, "pthread_create");
    if (r != 0)
        return conf_finish();
    r = pthread_join(t, &result);
    CONF_CHECK(r == 0, "pthread_join");
    CONF_CHECK((long)result == 42, "thread return value delivered");
    return conf_finish();
}
