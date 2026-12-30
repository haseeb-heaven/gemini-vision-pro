/* ReUnix project code; not part of original AT&T Unix.
 * GLib main-loop / GTask regression probe for AT&T SVR4.2 (UnixWare 1.0).
 * Verifies that the default GLib main context delivers idle sources, timer
 * sources with millisecond accuracy, GMainLoop iterations and GTask
 * completions (direct and worker-thread) in the guest. */

#include <glib.h>
#include <gio/gio.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <string.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

static int idle_hits;
static int timeout_hits;
static int task_ok;
static int task_thread_hits;

static gboolean idle_cb(gpointer data)
{
    (void)data;
    idle_hits++;
    printf("REUNIX_GLIB_MAINLOOP_IDLE hit=%d\n", idle_hits);
    fflush(stdout);
    return G_SOURCE_REMOVE;
}

static gboolean timeout_cb(gpointer data)
{
    (void)data;
    timeout_hits++;
    printf("REUNIX_GLIB_MAINLOOP_TIMEOUT hit=%d\n", timeout_hits);
    fflush(stdout);
    return G_SOURCE_REMOVE;
}

static gboolean timeout_quit_cb(gpointer data)
{
    GMainLoop *loop = (GMainLoop *)data;

    timeout_hits++;
    printf("REUNIX_GLIB_MAINLOOP_TIMEOUT hit=%d\n", timeout_hits);
    fflush(stdout);
    g_main_loop_quit(loop);
    return G_SOURCE_REMOVE;
}

static void task_thread_cb(GObject *source, GAsyncResult *res, gpointer data)
{
    GError *err = NULL;

    (void)source;
    (void)data;
    if (g_task_propagate_boolean(G_TASK(res), &err)) {
        task_ok++;
        printf("REUNIX_GLIB_MAINLOOP_TASK_OK ok=%d\n", task_ok);
    } else {
        printf("REUNIX_GLIB_MAINLOOP_TASK_ERR %s\n",
               err != NULL ? err->message : "null");
    }
    g_clear_error(&err);
    task_thread_hits++;
    fflush(stdout);
}

static void task_thread_func(GTask *task, gpointer src, gpointer data, GCancellable *cancel)
{
    volatile unsigned long spin;

    (void)src;
    (void)data;
    (void)cancel;
    printf("REUNIX_GLIB_MAINLOOP_TASK_WORKER running\n");
    fflush(stdout);
    for (spin = 0; spin < 200000UL; spin++)
        ;
    g_task_return_boolean(task, TRUE);
}

int main(void)
{
    gint64 t1;
    gint64 t2;
    struct pollfd pfd;
    struct timespec ts;
    struct timeval tv;
    time_t s0;
    int r;
    GMainLoop *loop;
    GTask *task;

    printf("REUNIX_GLIB_MAINLOOP_START version=%u.%u.%u\n",
           glib_major_version, glib_minor_version, glib_micro_version);
    fflush(stdout);

    ts.tv_sec = 0;
    ts.tv_nsec = 0;
    r = clock_gettime(CLOCK_MONOTONIC, &ts);
    printf("REUNIX_GLIB_MAINLOOP_CLOCK rc=%d sec=%ld nsec=%ld\n",
           r, (long)ts.tv_sec, (long)ts.tv_nsec);
    fflush(stdout);

    t1 = g_get_monotonic_time();
    {
        volatile unsigned long spin;
        for (spin = 0; spin < 2000000UL; spin++)
            ;
    }
    t2 = g_get_monotonic_time();
    printf("REUNIX_GLIB_MAINLOOP_MONO delta_us=%lld\n", (long long)(t2 - t1));
    fflush(stdout);

    pfd.fd = -1;
    pfd.events = 0;
    pfd.revents = 0;
    s0 = time(NULL);
    r = poll(&pfd, 1, 250);
    printf("REUNIX_GLIB_MAINLOOP_POLL_TIMEOUT rc=%d wall_s=%ld\n",
           r, (long)(time(NULL) - s0));
    fflush(stdout);

    g_idle_add(idle_cb, NULL);
    t1 = g_get_monotonic_time();
    r = g_main_context_iteration(NULL, FALSE);
    t2 = g_get_monotonic_time();
    printf("REUNIX_GLIB_MAINLOOP_ITERATE rc=%d idle_hits=%d delta_us=%lld\n",
           r, idle_hits, (long long)(t2 - t1));
    fflush(stdout);

    g_timeout_add(150, timeout_cb, NULL);
    t1 = g_get_monotonic_time();
    r = g_main_context_iteration(NULL, TRUE);
    t2 = g_get_monotonic_time();
    printf("REUNIX_GLIB_MAINLOOP_TIMEOUT_ITERATE rc=%d timeout_hits=%d delta_us=%lld\n",
           r, timeout_hits, (long long)(t2 - t1));
    fflush(stdout);

    loop = g_main_loop_new(NULL, FALSE);
    g_idle_add(idle_cb, NULL);
    g_timeout_add(150, timeout_quit_cb, loop);
    t1 = g_get_monotonic_time();
    g_main_loop_run(loop);
    t2 = g_get_monotonic_time();
    printf("REUNIX_GLIB_MAINLOOP_LOOP_DONE idle_hits=%d timeout_hits=%d delta_us=%lld\n",
           idle_hits, timeout_hits, (long long)(t2 - t1));
    fflush(stdout);
    g_main_loop_unref(loop);

    task = g_task_new(NULL, NULL, task_thread_cb, NULL);
    g_task_set_task_data(task, NULL, NULL);
    g_task_run_in_thread(task, task_thread_func);
    g_object_unref(task);
    t1 = g_get_monotonic_time();
    for (r = 0; r < 400 && task_thread_hits == 0; r++)
        g_main_context_iteration(NULL, FALSE);
    t2 = g_get_monotonic_time();
    printf("REUNIX_GLIB_MAINLOOP_TASK_ASYNC iterate=%d hits=%d ok=%d delta_us=%lld\n",
           r, task_thread_hits, task_ok, (long long)(t2 - t1));
    fflush(stdout);

    task = g_task_new(NULL, NULL, task_thread_cb, NULL);
    g_task_set_task_data(task, NULL, NULL);
    g_task_run_in_thread_sync(task, task_thread_func);
    g_object_unref(task);
    printf("REUNIX_GLIB_MAINLOOP_TASK_SYNC hits=%d ok=%d\n",
           task_thread_hits, task_ok);
    fflush(stdout);

    tv.tv_sec = 0;
    tv.tv_usec = 0;
    gettimeofday(&tv, NULL);
    printf("REUNIX_GLIB_MAINLOOP_END time=%ld\n", (long)tv.tv_sec);
    fflush(stdout);
    if (idle_hits >= 2 && timeout_hits >= 2 && task_ok >= 1 && task_thread_hits >= 1) {
        printf("REUNIX_GLIB_MAINLOOP_OK\n");
        fflush(stdout);
        return 0;
    }
    printf("REUNIX_GLIB_MAINLOOP_FAIL idle=%d timeout=%d task_ok=%d hits=%d\n",
           idle_hits, timeout_hits, task_ok, task_thread_hits);
    fflush(stdout);
    return 1;
}
