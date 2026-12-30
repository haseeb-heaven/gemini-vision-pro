/* ReUnix project code; not part of original Research Unix V7. */
/*
 * Compiler TLS probe for the AT&T SVR4.2 guest.  Built with -femulated-tls
 * (tools/w3/i386-reunix-cc) because the UnixWare 1.0 guest has no per-thread
 * %gs base; checks that _Thread_local storage is isolated per user-space
 * thread and initialized from its static template.
 */

#include <pthread.h>
#include <stdio.h>
#include <string.h>

static _Thread_local int tls_counter = 7;
static _Thread_local char tls_tag[16] = "main";
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cond = PTHREAD_COND_INITIALIZER;
static int done;
static int errors;

static void *worker(void *arg)
{
    int id = (int)(long)arg;

    if (tls_counter != 7 || strcmp(tls_tag, "main") != 0)
        errors++;
    tls_counter = id * 100;
    snprintf(tls_tag, sizeof(tls_tag), "w%d", id);
    pthread_mutex_lock(&lock);
    done++;
    pthread_cond_broadcast(&cond);
    pthread_mutex_unlock(&lock);
    /* Give the other thread a chance to overwrite its own copy. */
    for (int i = 0; i < 50; i++)
        pthread_yield();
    pthread_mutex_lock(&lock);
    if (tls_counter != id * 100 || strcmp(tls_tag, id == 1 ? "w1" : "w2") != 0)
        errors++;
    done++;
    pthread_cond_broadcast(&cond);
    pthread_mutex_unlock(&lock);
    return (void *)(long)(tls_counter + 1);
}

int main(void)
{
    pthread_t t1;
    pthread_t t2;
    void *r1 = NULL;
    void *r2 = NULL;

    if (tls_counter != 7 || strcmp(tls_tag, "main") != 0) {
        printf("REUNIX_S4_TLS_FAIL initial\n");
        return 1;
    }
    if (pthread_create(&t1, NULL, worker, (void *)1L) != 0 ||
        pthread_create(&t2, NULL, worker, (void *)2L) != 0) {
        printf("REUNIX_S4_TLS_FAIL create\n");
        return 1;
    }
    pthread_mutex_lock(&lock);
    while (done < 4)
        pthread_cond_wait(&cond, &lock);
    pthread_mutex_unlock(&lock);
    pthread_join(t1, &r1);
    pthread_join(t2, &r2);
    if (tls_counter != 7 || strcmp(tls_tag, "main") != 0)
        errors++;
    printf("REUNIX_S4_TLS main=%d tag=%s r1=%ld r2=%ld errors=%d\n",
           tls_counter, tls_tag, (long)r1, (long)r2, errors);
    if (errors != 0 || (long)r1 != 101L || (long)r2 != 201L) {
        printf("REUNIX_S4_TLS_FAIL state\n");
        return 1;
    }
    printf("REUNIX_S4_TLS_OK\n");
    fflush(stdout);
    return 0;
}
