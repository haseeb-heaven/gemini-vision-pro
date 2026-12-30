/* ReUnix project code; not part of original Research Unix V7. */
/*
 * GLib thread machinery probe for the AT&T SVR4.2 (UnixWare 1.0) guest.
 * Exercises g_thread_new, GPrivate TLS (more keys than the old 16-slot
 * table), GMutex/GCond and pthread_join, a GThreadPool work queue and a
 * GTask delivered through the thread-default GMainContext.
 */

#include <glib.h>
#include <gio/gio.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>

#define TASK_KEYS 40

static GPrivate key_table[TASK_KEYS];
static GMutex worker_mutex;
static GCond worker_cond;
static int workers_finished;

static GPrivate pool_key;
static GMutex pool_mutex;
static GCond pool_cond;
static int pool_finished;
static int pool_tls_sum;

static GPrivate gtask_key;
static int gtask_done;
static int gtask_value;

static gpointer worker_main(gpointer data)
{
    int id = GPOINTER_TO_INT(data);
    int i;

    for (i = 0; i < TASK_KEYS; i++)
        g_private_set(&key_table[i], GINT_TO_POINTER(id * 1000 + i));
    g_thread_yield();
    for (i = 0; i < TASK_KEYS; i++) {
        int value = GPOINTER_TO_INT(g_private_get(&key_table[i]));
        if (value != id * 1000 + i)
            return GINT_TO_POINTER(-1);
    }
    g_mutex_lock(&worker_mutex);
    workers_finished++;
    g_cond_broadcast(&worker_cond);
    g_mutex_unlock(&worker_mutex);
    return GINT_TO_POINTER(id * 11);
}

static void pool_task(gpointer data, gpointer user_data)
{
    int id = GPOINTER_TO_INT(data);
    int value;
    (void)user_data;

    g_private_set(&pool_key, GINT_TO_POINTER(id + 100));
    value = GPOINTER_TO_INT(g_private_get(&pool_key));
    g_mutex_lock(&pool_mutex);
    pool_finished++;
    pool_tls_sum += value;
    g_cond_broadcast(&pool_cond);
    g_mutex_unlock(&pool_mutex);
}

static void gtask_work(GTask *task, gpointer source_object, gpointer data,
                       GCancellable *cancellable)
{
    (void)source_object;
    (void)data;
    (void)cancellable;
    g_private_set(&gtask_key, GINT_TO_POINTER(77));
    g_thread_yield();
    g_task_return_int(task, 1000 + GPOINTER_TO_INT(g_private_get(&gtask_key)));
}

static void gtask_complete(GObject *source_object, GAsyncResult *result,
                           gpointer data)
{
    GMainLoop *loop = (GMainLoop *)data;
    (void)source_object;
    gtask_value = g_task_propagate_int(G_TASK(result), NULL);
    gtask_done = 1;
    g_main_loop_quit(loop);
}

int main(void)
{
    GThread *threads[4];
    gpointer results[4];
    GThreadPool *pool;
    GMainContext *context;
    GMainLoop *loop;
    GTask *task;
    pthread_key_t stress_keys[80];
    sigset_t all_signals;
    sigset_t old_signals;
    int i;
    int failed = 0;

    for (i = 0; i < TASK_KEYS; i++)
        key_table[i] = (GPrivate)G_PRIVATE_INIT(NULL);
    pool_key = (GPrivate)G_PRIVATE_INIT(NULL);
    gtask_key = (GPrivate)G_PRIVATE_INIT(NULL);

    sigfillset(&all_signals);
    if (pthread_sigmask(SIG_SETMASK, &all_signals, &old_signals) != 0) {
        printf("REUNIX_GLIB_THREADS_FAIL sigmask\n");
        return 1;
    }
    sigemptyset(&all_signals);
    pthread_sigmask(SIG_SETMASK, &all_signals, &old_signals);
    printf("REUNIX_GLIB_THREADS sigmask=ok\n");

    for (i = 0; i < 80; i++) {
        if (pthread_key_create(&stress_keys[i], NULL) != 0) {
            printf("REUNIX_GLIB_THREADS_FAIL key_create i=%d\n", i);
            return 1;
        }
    }
    for (i = 0; i < 80; i++) {
        if (pthread_key_delete(stress_keys[i]) != 0) {
            printf("REUNIX_GLIB_THREADS_FAIL key_delete i=%d\n", i);
            return 1;
        }
    }
    for (i = 0; i < 80; i++) {
        if (pthread_key_create(&stress_keys[i], NULL) != 0) {
            printf("REUNIX_GLIB_THREADS_FAIL key_recreate i=%d\n", i);
            return 1;
        }
        pthread_key_delete(stress_keys[i]);
    }
    printf("REUNIX_GLIB_THREADS keys=ok\n");
    fflush(stdout);

    g_mutex_init(&worker_mutex);
    g_cond_init(&worker_cond);
    for (i = 0; i < 4; i++)
        threads[i] = g_thread_new("worker", worker_main, GINT_TO_POINTER(i + 1));
    g_mutex_lock(&worker_mutex);
    while (workers_finished < 4)
        g_cond_wait(&worker_cond, &worker_mutex);
    g_mutex_unlock(&worker_mutex);
    for (i = 0; i < 4; i++)
        results[i] = g_thread_join(threads[i]);
    for (i = 0; i < 4; i++) {
        if (GPOINTER_TO_INT(results[i]) != (i + 1) * 11)
            failed = 1;
    }
    printf("REUNIX_GLIB_THREADS join r1=%ld r2=%ld r3=%ld r4=%ld\n",
           (long)GPOINTER_TO_INT(results[0]), (long)GPOINTER_TO_INT(results[1]),
           (long)GPOINTER_TO_INT(results[2]), (long)GPOINTER_TO_INT(results[3]));
    fflush(stdout);

    g_mutex_init(&pool_mutex);
    g_cond_init(&pool_cond);
    pool = g_thread_pool_new(pool_task, NULL, 4, FALSE, NULL);
    for (i = 0; i < 8; i++)
        g_thread_pool_push(pool, GINT_TO_POINTER(i + 1), NULL);
    g_mutex_lock(&pool_mutex);
    while (pool_finished < 8)
        g_cond_wait(&pool_cond, &pool_mutex);
    g_mutex_unlock(&pool_mutex);
    printf("REUNIX_GLIB_THREADS pool count=%d tls_sum=%d\n",
           pool_finished, pool_tls_sum);
    fflush(stdout);
    g_thread_pool_free(pool, TRUE, TRUE);

    context = g_main_context_new();
    g_main_context_push_thread_default(context);
    loop = g_main_loop_new(context, FALSE);
    task = g_task_new(NULL, NULL, gtask_complete, loop);
    g_task_run_in_thread(task, gtask_work);
    g_main_loop_run(loop);
    g_object_unref(task);
    g_main_loop_unref(loop);
    g_main_context_pop_thread_default(context);
    g_main_context_unref(context);
    printf("REUNIX_GLIB_THREADS gtask done=%d value=%d\n",
           gtask_done, gtask_value);
    fflush(stdout);

    if (failed || workers_finished != 4 || pool_finished != 8 ||
        pool_tls_sum != 836 || !gtask_done || gtask_value != 1077) {
        printf("REUNIX_GLIB_THREADS_FAIL state\n");
        return 1;
    }
    printf("REUNIX_GLIB_THREADS_OK\n");
    fflush(stdout);
    return 0;
}
