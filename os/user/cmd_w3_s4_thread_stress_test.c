/* ReUnix project code; not part of original Research Unix V7. */
/* SVR4.2 guest probe for the user-space thread layer and the heap.
 *
 * Creates detached and joinable threads in a loop so slot exhaustion and
 * stack-allocation failures show up as EAGAIN or ENOMEM, reports the thread
 * slot limit and active slots, keeps worker threads alive for the callers'
 * liveness checks, and verifies that heap chunks obtained past the UnixWare
 * anonymous-memory ceiling do not alias each other.
 */

#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
extern int v7_thread_active_count(void);
extern int v7_thread_slot_limit(void);

static volatile int quick_done;
static volatile int alive_count;
static volatile int alive_stop;

static void *quick_worker(void *arg)
{
    (void)arg;
    quick_done++;
    return NULL;
}

static void *alive_worker(void *arg)
{
    (void)arg;
    alive_count++;
    while (!alive_stop)
        sched_yield();
    return NULL;
}

static int spin_until_quick(int target)
{
    int spins = 0;

    while (quick_done < target && spins < 5000000) {
        sched_yield();
        spins++;
    }
    return quick_done;
}

int main(void)
{
    pthread_t th;
    int rc;
    int i;
    int detached_ok = 0;
    int join_ok = 0;
    int fail_rc = 0;
    int fail_iter = -1;
    long fail_errno = 0;
    long bytes = 0;
    int heap_blocks = 0;
    int heap_ok = 1;

    printf("REUNIX_S4_THREAD_STRESS slots=%d active=%d\n",
           v7_thread_slot_limit(), v7_thread_active_count());

    for (i = 0; i < 200; i++) {
        rc = pthread_create(&th, NULL, quick_worker, NULL);
        if (rc != 0) {
            fail_rc = rc;
            fail_errno = errno;
            fail_iter = i;
            break;
        }
        pthread_detach(th);
        spin_until_quick(i + 1);
        detached_ok++;
    }
    printf("REUNIX_S4_THREAD_STRESS detached=%d iter=%d rc=%d errno=%ld str=%s active=%d\n",
           detached_ok, fail_iter, fail_rc, fail_errno,
           fail_rc != 0 ? strerror(fail_rc) : "ok", v7_thread_active_count());

    for (i = 0; i < 200; i++) {
        rc = pthread_create(&th, NULL, quick_worker, NULL);
        if (rc != 0) {
            fail_rc = rc;
            fail_errno = errno;
            fail_iter = i;
            break;
        }
        if (pthread_join(th, NULL) != 0) {
            fail_rc = -2;
            fail_iter = i;
            break;
        }
        join_ok++;
    }
    printf("REUNIX_S4_THREAD_STRESS joined=%d iter=%d rc=%d errno=%ld active=%d\n",
           join_ok, fail_iter, fail_rc, fail_errno, v7_thread_active_count());

    for (i = 0; i < 3; i++) {
        rc = pthread_create(&th, NULL, alive_worker, NULL);
        printf("REUNIX_S4_THREAD_STRESS alive_create=%d rc=%d errno=%ld\n",
               i, rc, errno);
        pthread_detach(th);
    }
    for (i = 0; i < 2000 && alive_count < 3; i++)
        sched_yield();
    printf("REUNIX_S4_THREAD_STRESS alive=%d active=%d\n",
           alive_count, v7_thread_active_count());

    {
        void *blocks[8];
        int ok = 1;
        int j;

        for (j = 0; j < 8; j++) {
            unsigned char *b = (unsigned char *)malloc(1024U * 1024U);
            blocks[j] = b;
            if (b == NULL) {
                printf("REUNIX_S4_HEAP 1m index=%d NULL errno=%d\n", j, errno);
                ok = 0;
                break;
            }
            memset(b, (unsigned char)(0x40 + j), 1024U * 1024U);
        }
        if (ok) {
            for (j = 0; j < 8; j++) {
                unsigned char *b = (unsigned char *)blocks[j];
                int k;
                for (k = 0; k < 1024 * 1024; k += 4096) {
                    if (b[k] != (unsigned char)(0x40 + j)) {
                        printf("REUNIX_S4_HEAP alias block=%d off=%d got=%02x want=%02x\n",
                               j, k, b[k], (unsigned char)(0x40 + j));
                        ok = 0;
                        break;
                    }
                }
                if (!ok)
                    break;
            }
            printf("REUNIX_S4_HEAP 8m alias_check=%s\n", ok ? "ok" : "BAD");
            if (!ok)
                heap_ok = 0;
        }
        for (j = 0; j < 8; j++)
            free(blocks[j]);
    }

    for (i = 0; i < 480; i++) {
        unsigned char *p = (unsigned char *)malloc(64U * 1024U);
        if (p == NULL) {
            printf("REUNIX_S4_HEAP 64k_fail_at=%d errno=%d\n", i, errno);
            break;
        }
        memset(p, (unsigned char)(i & 0xff), 64U * 1024U);
        bytes += 64 * 1024;
        heap_blocks++;
    }
    printf("REUNIX_S4_HEAP 64k_blocks=%d allocated=%ld\n", heap_blocks, bytes);
    fflush(stdout);
    if (heap_blocks < 480)
        heap_ok = 0;

    alive_stop = 1;
    for (i = 0; i < 10000 && alive_count > 0; i++)
        sched_yield();
    printf("REUNIX_S4_THREAD_STRESS done alive=%d active=%d\n",
           alive_count, v7_thread_active_count());
    if (!heap_ok) {
        printf("REUNIX_S4_THREAD_STRESS_FAIL heap\n");
        fflush(stdout);
        return 1;
    }
    printf("REUNIX_S4_THREAD_STRESS_OK\n");
    fflush(stdout);
    return 0;
}
