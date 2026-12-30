/* ReUnix project code; not part of original Research Unix V7. */
/* SVR4.2 user-space cooperative thread layer probe: two worker threads share
 * a mutex-protected counter, each has per-thread TLS, both are joined, and a
 * pthread_cond_timedwait blocked waiter is signalled by another thread inside
 * the UnixWare 1.0 guest under the 64 MiB memory cap. */

#include <stdio.h>
#include <pthread.h>
#include <sched.h>
#include <time.h>

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_key_t tls_key;
static int counter;

static pthread_mutex_t wait_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t wait_cond = PTHREAD_COND_INITIALIZER;
static int wait_signalled;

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

static void *timed_waiter(void *arg)
{
    struct timespec deadline;
    int rc = 0;

    (void)arg;
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_sec += 3;
    pthread_mutex_lock(&wait_lock);
    while (!wait_signalled) {
        rc = pthread_cond_timedwait(&wait_cond, &wait_lock, &deadline);
        if (rc != 0)
            break;
    }
    pthread_mutex_unlock(&wait_lock);
    return (void *)(long)rc;
}

static void *timed_signaller(void *arg)
{
    (void)arg;
    for (int i = 0; i < 20; i++)
        sched_yield();
    pthread_mutex_lock(&wait_lock);
    wait_signalled = 1;
    pthread_cond_broadcast(&wait_cond);
    pthread_mutex_unlock(&wait_lock);
    return NULL;
}

int main(void)
{
    pthread_t first = 0;
    pthread_t second = 0;
    pthread_t waiter = 0;
    pthread_t signaller = 0;
    void *ret1 = NULL;
    void *ret2 = NULL;
    void *wait_rc = NULL;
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
    if (pthread_create(&waiter, NULL, timed_waiter, NULL) != 0 ||
        pthread_create(&signaller, NULL, timed_signaller, NULL) != 0) {
        printf("REUNIX_S4_THREAD_FAIL timedcreate\n");
        return 1;
    }
    pthread_join(waiter, &wait_rc);
    pthread_join(signaller, NULL);
    printf("REUNIX_S4_TIMEDWAIT rc=%ld\n", (long)wait_rc);
    if ((long)wait_rc != 0L) {
        printf("REUNIX_S4_THREAD_FAIL timedwait\n");
        return 1;
    }
    printf("REUNIX_S4_THREADS_OK\n");
    fflush(stdout);
    return 0;
}
