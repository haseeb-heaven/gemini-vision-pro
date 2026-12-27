/* ReUnix project code; not part of original Research Unix V7. */
/* SVR4.2 user-space cooperative thread layer probe: two worker threads share
 * a mutex-protected counter, each has per-thread TLS, and both are joined
 * inside the UnixWare 1.0 guest under the 64 MiB memory cap. */

#include <stdio.h>
#include <pthread.h>
#include <sched.h>

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_key_t tls_key;
static int counter;

static void *worker(void *arg)
{
    int id = (int)(long)arg;

    for (int i = 0; i < 100; i++) {
        pthread_mutex_lock(&lock);
        counter++;
        pthread_mutex_unlock(&lock);
        sched_yield();
    }
    pthread_setspecific(tls_key, (void *)(long)(id * 100));
    return (void *)(long)(id * 10 + (int)(long)pthread_getspecific(tls_key));
}

int main(void)
{
    pthread_t first = 0;
    pthread_t second = 0;
    void *ret1 = NULL;
    void *ret2 = NULL;
    int rc1;
    int rc2;

    if (pthread_key_create(&tls_key, NULL) != 0) {
        printf("REUNIX_S4_THREAD_FAIL key\n");
        return 1;
    }
    rc1 = pthread_create(&first, NULL, worker, (void *)1L);
    rc2 = pthread_create(&second, NULL, worker, (void *)2L);
    if (rc1 != 0 || rc2 != 0) {
        printf("REUNIX_S4_THREAD_FAIL create rc1=%d rc2=%d\n", rc1, rc2);
        return 1;
    }
    pthread_join(first, &ret1);
    pthread_join(second, &ret2);
    printf("REUNIX_S4_THREADS counter=%d ret1=%ld ret2=%ld self=%u\n",
           counter, (long)ret1, (long)ret2, (unsigned)pthread_self());
    if (counter != 200 || (long)ret1 != 110L || (long)ret2 != 220L) {
        printf("REUNIX_S4_THREAD_FAIL state\n");
        return 1;
    }
    printf("REUNIX_S4_THREADS_OK\n");
    fflush(stdout);
    return 0;
}
