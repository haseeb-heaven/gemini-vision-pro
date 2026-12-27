/* ReUnix project code; not part of original Research Unix V7. */
#ifndef _TRUEUNIX_PTHREAD_H
#define _TRUEUNIX_PTHREAD_H

#include <stdint.h>
#include <signal.h>
#include <time.h>

typedef struct {
    uint32_t state;
    uint32_t type;
    uint32_t owner;
    uint32_t depth;
} pthread_mutex_t;

typedef struct {
    int flags;
} pthread_mutexattr_t;

typedef struct {
    uint32_t seq;
} pthread_cond_t;

typedef struct {
    int flags;
} pthread_condattr_t;

typedef uint32_t pthread_key_t;

typedef struct {
    uint32_t state;
    int32_t readers;
    int32_t writer;
    uint32_t seq;
} pthread_rwlock_t;

#define PTHREAD_MUTEX_INITIALIZER { 0U, 0U, 0U, 0U }
#define PTHREAD_COND_INITIALIZER  { 0U }
#define PTHREAD_RWLOCK_INITIALIZER { 0U, 0, 0, 0U }

int pthread_mutex_init(pthread_mutex_t *mutex, const pthread_mutexattr_t *attr);
int pthread_mutex_destroy(pthread_mutex_t *mutex);
int pthread_mutex_lock(pthread_mutex_t *mutex);
int pthread_mutex_unlock(pthread_mutex_t *mutex);

int pthread_cond_init(pthread_cond_t *cond, const pthread_condattr_t *attr);
int pthread_cond_destroy(pthread_cond_t *cond);
int pthread_cond_wait(pthread_cond_t *cond, pthread_mutex_t *mutex);
int pthread_cond_signal(pthread_cond_t *cond);
int pthread_cond_broadcast(pthread_cond_t *cond);

int pthread_key_create(pthread_key_t *key, void (*destructor)(void *));
int pthread_setspecific(pthread_key_t key, const void *value);
void *pthread_getspecific(pthread_key_t key);

int pthread_rwlock_init(pthread_rwlock_t *rwlock, const void *attr);
int pthread_rwlock_destroy(pthread_rwlock_t *rwlock);
int pthread_rwlock_rdlock(pthread_rwlock_t *rwlock);
int pthread_rwlock_wrlock(pthread_rwlock_t *rwlock);
int pthread_rwlock_unlock(pthread_rwlock_t *rwlock);

typedef uint32_t pthread_t;
typedef struct {
    int flags;
    size_t stacksize;
} pthread_attr_t;
typedef int pthread_once_t;
typedef struct {
    uint32_t state;
} pthread_spinlock_t;
#define PTHREAD_ONCE_INIT 0
#define PTHREAD_CREATE_JOINABLE 0
#define PTHREAD_CREATE_DETACHED 1
#define PTHREAD_MUTEX_NORMAL 0
#define PTHREAD_MUTEX_RECURSIVE 1
#define PTHREAD_MUTEX_ERRORCHECK 2
#define PTHREAD_CANCEL_ENABLE 0
#define PTHREAD_CANCEL_DISABLE 1
#define PTHREAD_INHERIT_SCHED 0
#define PTHREAD_EXPLICIT_SCHED 1
typedef void *(*pthread_start_routine_t)(void *);
pthread_t pthread_self(void);
int pthread_equal(pthread_t left, pthread_t right);
int pthread_once(pthread_once_t *once, void (*initializer)(void));
int pthread_mutex_trylock(pthread_mutex_t *mutex);
int pthread_mutexattr_init(pthread_mutexattr_t *attr);
int pthread_mutexattr_destroy(pthread_mutexattr_t *attr);
int pthread_mutexattr_settype(pthread_mutexattr_t *attr, int type);
int pthread_condattr_init(pthread_condattr_t *attr);
int pthread_condattr_destroy(pthread_condattr_t *attr);
int pthread_condattr_setclock(pthread_condattr_t *attr, int clock_id);
int pthread_cond_timedwait(pthread_cond_t *cond, pthread_mutex_t *mutex, const struct timespec *abstime);
int pthread_condattr_getclock(const pthread_condattr_t *attr, int *clock_id);
int pthread_attr_init(pthread_attr_t *attr);
int pthread_attr_destroy(pthread_attr_t *attr);
int pthread_attr_setstacksize(pthread_attr_t *attr, size_t size);
int pthread_attr_getstacksize(const pthread_attr_t *attr, size_t *size);
int pthread_attr_setdetachstate(pthread_attr_t *attr, int state);
int pthread_create(pthread_t *thread, const pthread_attr_t *attr, void *(*start)(void *), void *arg);
int pthread_join(pthread_t thread, void **result);
int pthread_detach(pthread_t thread);
int pthread_yield(void);
void pthread_exit(void *result);
int pthread_yield(void);
int pthread_sigmask(int how, const sigset_t *set, sigset_t *oldset);
int pthread_setname_np(pthread_t thread, const char *name);
pid_t gettid(void);
struct timespec;
int pthread_rwlock_tryrdlock(pthread_rwlock_t *rwlock);
int pthread_rwlock_trywrlock(pthread_rwlock_t *rwlock);
int pthread_key_delete(pthread_key_t key);
#endif
