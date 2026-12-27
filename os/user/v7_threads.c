/* ReUnix project code; not part of original Research Unix V7. */
/*
 * User-space threads for the ReUnix freestanding C11 libc on the V7 track.
 *
 * Each thread owns a malloc'd stack and a setjmp/longjmp context
 * (os/user/setjmp_i386.S).  Context switches happen when a thread blocks in a
 * lock/condition operation (cooperative) and when the kernel's timer tick
 * delivers SIGUSR1 to the process (preemptive); the tick is armed through the
 * ReUnix thread-timer syscall in os/kernel/sys/sys_thrtick.c.  All threads of
 * a process share the single original address space, file table and signal
 * dispositions, like clone(CLONE_VM) user-level pthreads.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <setjmp.h>
#include "v7_pthread.h"
#include "v7_sys.h"

#define V7_THREAD_MAX 8
#define V7_THREAD_STACK (64U * 1024U)
#define V7_THREAD_TLS 16
#define V7_THREAD_TICK_SLICE 2
#define V7_SIGTHREAD 16

enum v7_thread_state {
    V7_THREAD_UNUSED = 0,
    V7_THREAD_RUNNING = 1,
    V7_THREAD_RUNNABLE = 2,
    V7_THREAD_BLOCKED = 3,
    V7_THREAD_DONE = 4
};

struct v7_thread_slot {
    jmp_buf env;
    unsigned char *stack;
    size_t stack_size;
    void *(*fn)(void *);
    void *arg;
    void *ret;
    int state;
    int used;
    int in_tick;
    uint32_t id;
    void *tls[V7_THREAD_TLS];
};

static struct v7_thread_slot v7_threads[V7_THREAD_MAX];
static int v7_current = -1;
static int v7_thread_count = 0;
static int v7_tick_armed = 0;

static void v7_thread_trampoline(void);
static void v7_thread_tick_handler(int sig);

static void v7_thread_init_locked(void)
{
    if (v7_current >= 0)
        return;
    memset(&v7_threads[0], 0, sizeof(v7_threads[0]));
    v7_threads[0].used = 1;
    v7_threads[0].state = V7_THREAD_RUNNING;
    v7_threads[0].id = 1U;
    v7_current = 0;
    v7_thread_count = 1;
}

static int v7_thread_pick_next(int cur)
{
    int i;

    for (i = 1; i < V7_THREAD_MAX; i++) {
        int j = (cur + i) % V7_THREAD_MAX;
        if (v7_threads[j].used && v7_threads[j].state == V7_THREAD_RUNNABLE)
            return j;
    }
    return -1;
}

static void v7_thread_switch_to(int cur, int next)
{
    if (v7_threads[cur].state == V7_THREAD_RUNNING)
        v7_threads[cur].state = V7_THREAD_RUNNABLE;
    v7_current = next;
    v7_threads[next].state = V7_THREAD_RUNNING;
    longjmp(v7_threads[next].env, 1);
}

static void v7_thread_arm_tick(void)
{
    if (v7_tick_armed)
        return;
    v7_signal(V7_SIGTHREAD, (int)(intptr_t)&v7_thread_tick_handler);
    if (v7_thrtick(V7_THREAD_TICK_SLICE) == 0)
        v7_tick_armed = 1;
}

static void v7_thread_disarm_tick(void)
{
    if (!v7_tick_armed)
        return;
    v7_thrtick(0);
    v7_tick_armed = 0;
}

static void v7_thread_tick_handler(int sig)
{
    int cur;
    int next;

    (void)sig;
    v7_thread_init_locked();
    cur = v7_current;
    if (cur < 0 || v7_threads[cur].in_tick)
        return;
    if (v7_thread_count <= 1) {
        if (v7_threads[cur].state == V7_THREAD_RUNNABLE)
            v7_threads[cur].state = V7_THREAD_RUNNING;
        return;
    }
    v7_threads[cur].in_tick = 1;
    if (setjmp(v7_threads[cur].env) != 0) {
        v7_threads[cur].in_tick = 0;
        return;
    }
    next = v7_thread_pick_next(cur);
    if (next < 0) {
        v7_threads[cur].in_tick = 0;
        return;
    }
    v7_thread_switch_to(cur, next);
}

uint32_t v7_thread_self(void)
{
    v7_thread_init_locked();
    return v7_threads[v7_current].id;
}

int v7_thread_multi(void)
{
    v7_thread_init_locked();
    return v7_thread_count > 1;
}

void v7_thread_yield(void)
{
    int cur;
    int next;

    v7_thread_init_locked();
    cur = v7_current;
    if (v7_thread_count <= 1)
        return;
    if (setjmp(v7_threads[cur].env) != 0)
        return;
    next = v7_thread_pick_next(cur);
    if (next < 0) {
        if (v7_threads[cur].state == V7_THREAD_RUNNABLE)
            v7_threads[cur].state = V7_THREAD_RUNNING;
        return;
    }
    v7_thread_switch_to(cur, next);
}

void v7_thread_yield_if_multi(void)
{
    if (v7_thread_multi())
        v7_thread_yield();
}

int v7_thread_create(uint32_t *thread, void *(*start)(void *), void *arg, unsigned int stacksize)
{
    int i;

    v7_thread_init_locked();
    if (thread == NULL || start == NULL)
        return EINVAL;
    for (i = 1; i < V7_THREAD_MAX; i++) {
        if (!v7_threads[i].used)
            break;
    }
    if (i >= V7_THREAD_MAX)
        return EAGAIN;

    memset(&v7_threads[i], 0, sizeof(v7_threads[i]));
    if (stacksize < 16384U)
        stacksize = V7_THREAD_STACK;
    v7_threads[i].stack = (unsigned char *)malloc(stacksize);
    if (v7_threads[i].stack == NULL)
        return ENOMEM;
    v7_threads[i].stack_size = stacksize;
    v7_threads[i].fn = start;
    v7_threads[i].arg = arg;
    v7_threads[i].used = 1;
    v7_threads[i].state = V7_THREAD_RUNNABLE;
    v7_threads[i].id = (uint32_t)i + 1U;

    {
        uintptr_t top = (uintptr_t)(v7_threads[i].stack + stacksize);
        top &= ~(uintptr_t)15U;
        memset(v7_threads[i].env, 0, sizeof(v7_threads[i].env));
        v7_threads[i].env[4] = (int)(top - 16U);
        v7_threads[i].env[5] = (int)(uintptr_t)&v7_thread_trampoline;
    }
    v7_thread_count++;
    v7_thread_arm_tick();
    *thread = v7_threads[i].id;
    return 0;
}

static void v7_thread_trampoline(void)
{
    int cur = v7_current;
    struct v7_thread_slot *t = &v7_threads[cur];

    t->ret = t->fn(t->arg);
    t->state = V7_THREAD_DONE;
    for (;;) {
        int next = v7_thread_pick_next(cur);
        if (next >= 0) {
            v7_current = next;
            v7_threads[next].state = V7_THREAD_RUNNING;
            longjmp(v7_threads[next].env, 1);
        }
        {
            struct v7_pollfd empty;
            empty.fd = -1;
            empty.events = 0;
            empty.revents = 0;
            v7_poll(&empty, 0U, 5);
        }
    }
}

int v7_thread_join(uint32_t thread, void **result)
{
    int i;

    v7_thread_init_locked();
    for (i = 1; i < V7_THREAD_MAX; i++) {
        if (v7_threads[i].used && v7_threads[i].id == thread)
            break;
    }
    if (i >= V7_THREAD_MAX)
        return ESRCH;
    while (v7_threads[i].state != V7_THREAD_DONE && v7_threads[i].used) {
        if (v7_current == i)
            return EDEADLK;
        v7_thread_yield();
    }
    if (result != NULL)
        *result = v7_threads[i].ret;
    free(v7_threads[i].stack);
    v7_threads[i].stack = NULL;
    v7_threads[i].used = 0;
    v7_threads[i].state = V7_THREAD_UNUSED;
    if (v7_thread_count > 0)
        v7_thread_count--;
    if (v7_thread_count <= 1)
        v7_thread_disarm_tick();
    return 0;
}

void v7_thread_exit(void *result)
{
    int cur;
    int next;

    v7_thread_init_locked();
    cur = v7_current;
    if (cur == 0)
        v7_exit(0);
    v7_threads[cur].ret = result;
    v7_threads[cur].state = V7_THREAD_DONE;
    for (;;) {
        next = v7_thread_pick_next(cur);
        if (next >= 0) {
            v7_current = next;
            v7_threads[next].state = V7_THREAD_RUNNING;
            longjmp(v7_threads[next].env, 1);
        }
        v7_thread_yield();
    }
}

int v7_thread_tls_create_key(void)
{
    static int next_key = 0;

    if (next_key >= V7_THREAD_TLS)
        return -1;
    return next_key++;
}

int v7_thread_tls_set(uint32_t key, void *value)
{
    v7_thread_init_locked();
    if (key >= V7_THREAD_TLS)
        return -1;
    v7_threads[v7_current].tls[key] = value;
    return 0;
}

void *v7_thread_tls_get(uint32_t key)
{
    v7_thread_init_locked();
    if (key >= V7_THREAD_TLS)
        return NULL;
    return v7_threads[v7_current].tls[key];
}
