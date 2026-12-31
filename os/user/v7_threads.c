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

#define V7_THREAD_MAX 32
#define V7_THREAD_STACK (2U * 1024U * 1024U)
#define V7_THREAD_TLS 128
#define V7_THREAD_TICK_SLICE 2
#define V7_SIGTHREAD 16

struct v7_emutls_entry {
    void *key;
    void *mem;
    void *raw;
};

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
    int detached;
    uint32_t id;
    void *tls[V7_THREAD_TLS];
    struct v7_emutls_entry *emutls;
    unsigned int emutls_count;
    unsigned int emutls_cap;
};

static struct v7_thread_slot v7_threads[V7_THREAD_MAX];
static void (*v7_tls_destructors[V7_THREAD_TLS])(void *);
static unsigned char v7_tls_key_used[V7_THREAD_TLS];
static int v7_current = -1;
static int v7_thread_count = 0;
static int v7_tick_armed = 0;
int v7_thread_preempt_disabled = 0;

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

static void v7_thread_free_emutls(int slot)
{
    struct v7_thread_slot *t = &v7_threads[slot];
    unsigned int i;

    for (i = 0; i < t->emutls_count; i++)
        free(t->emutls[i].raw);
    free(t->emutls);
    t->emutls = NULL;
    t->emutls_count = 0U;
    t->emutls_cap = 0U;
}

static void v7_thread_tls_cleanup(int slot)
{
    struct v7_thread_slot *t = &v7_threads[slot];
    int pass;
    unsigned int key;

    for (pass = 0; pass < 4; pass++) {
        int ran = 0;

        for (key = 0; key < V7_THREAD_TLS; key++) {
            void *value;

            if (!v7_tls_key_used[key] || v7_tls_destructors[key] == NULL)
                continue;
            value = t->tls[key];
            if (value == NULL)
                continue;
            t->tls[key] = NULL;
            v7_tls_destructors[key](value);
            ran = 1;
        }
        if (!ran)
            break;
    }
    memset(t->tls, 0, sizeof(t->tls));
    v7_thread_free_emutls(slot);
}

static void v7_thread_tick_handler(int sig)
{
    int cur;
    int next;

    (void)sig;
    v7_thread_init_locked();
    if (v7_thread_preempt_disabled > 0)
        return;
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

int v7_thread_active_count(void)
{
    int i;
    int used = 0;

    v7_thread_init_locked();
    for (i = 0; i < V7_THREAD_MAX; i++) {
        if (v7_threads[i].used)
            used++;
    }
    return used;
}

int v7_thread_slot_limit(void)
{
    return V7_THREAD_MAX;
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
        if (v7_threads[i].detached && v7_threads[i].state == V7_THREAD_DONE) {
            v7_thread_free_emutls(i);
            free(v7_threads[i].stack);
            memset(&v7_threads[i], 0, sizeof(v7_threads[i]));
            if (v7_thread_count > 0)
                v7_thread_count--;
            break;
        }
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
        v7_threads[i].env[4] = (int)(top - 4U);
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
    v7_thread_tls_cleanup(cur);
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
    v7_thread_free_emutls(i);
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

int v7_thread_detach(uint32_t thread)
{
    int i;

    v7_thread_init_locked();
    for (i = 1; i < V7_THREAD_MAX; i++) {
        if (v7_threads[i].used && v7_threads[i].id == thread) {
            v7_threads[i].detached = 1;
            return 0;
        }
    }
    return ESRCH;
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
    v7_thread_tls_cleanup(cur);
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

int v7_thread_tls_create_key_dtor(void (*destructor)(void *value))
{
    unsigned int i;

    for (i = 0; i < V7_THREAD_TLS; i++) {
        if (!v7_tls_key_used[i]) {
            v7_tls_key_used[i] = 1;
            v7_tls_destructors[i] = destructor;
            return (int)i;
        }
    }
    return -1;
}

int v7_thread_tls_create_key(void)
{
    return v7_thread_tls_create_key_dtor(NULL);
}

int v7_thread_tls_delete_key(uint32_t key)
{
    if (key >= V7_THREAD_TLS)
        return -1;
    v7_tls_key_used[key] = 0;
    v7_tls_destructors[key] = NULL;
    return 0;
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

/*
 * Emulated TLS runtime (clang -femulated-tls).  On the SVR4.2 guest there is
 * no per-thread %gs base, so compiler-generated __thread access calls this
 * instead of reading %gs-relative storage.  The variable descriptor is
 * { size, align, object, template } and each user-space thread owns its own
 * copy of the storage, initialized from the template on first use.
 */
void *__emutls_get_address(void *variable)
{
    struct v7_thread_slot *t;
    struct v7_emutls_entry *entry;
    unsigned int *desc = (unsigned int *)variable;
    unsigned int size;
    unsigned int align;
    void *templ;
    void *raw;
    uintptr_t aligned;
    unsigned int i;

    v7_thread_init_locked();
    t = &v7_threads[v7_current];
    for (i = 0; i < t->emutls_count; i++) {
        if (t->emutls[i].key == variable)
            return t->emutls[i].mem;
    }
    if (t->emutls_count == t->emutls_cap) {
        unsigned int new_cap = t->emutls_cap == 0U ? 8U : t->emutls_cap * 2U;
        struct v7_emutls_entry *grown =
            (struct v7_emutls_entry *)realloc(t->emutls, new_cap * sizeof(*grown));

        if (grown == NULL)
            return NULL;
        t->emutls = grown;
        t->emutls_cap = new_cap;
    }
    size = desc[0];
    align = desc[1];
    templ = ((void **)variable)[3];
    if (align < sizeof(void *))
        align = sizeof(void *);
    raw = malloc(size + align);
    if (raw == NULL)
        return NULL;
    aligned = ((uintptr_t)raw + (align - 1U)) & ~(uintptr_t)(align - 1U);
    if (templ != NULL)
        memcpy((void *)aligned, templ, size);
    else
        memset((void *)aligned, 0, size);
    entry = &t->emutls[t->emutls_count++];
    entry->key = variable;
    entry->mem = (void *)aligned;
    entry->raw = raw;
    return (void *)aligned;
}
