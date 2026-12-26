/* ReUnix project code; not part of original Research Unix V7. */
#ifndef REUNIX_V7_PTHREAD_H
#define REUNIX_V7_PTHREAD_H

#include <stdint.h>

typedef struct {
    uint32_t state;
} v7_mutex_t;

typedef struct {
    uint32_t seq;
} v7_cond_t;

void v7_mutex_init(v7_mutex_t *m);
void v7_mutex_lock(v7_mutex_t *m);
void v7_mutex_unlock(v7_mutex_t *m);

void v7_cond_init(v7_cond_t *c);
void v7_cond_wait(v7_cond_t *c, v7_mutex_t *m);
void v7_cond_signal(v7_cond_t *c);
void v7_cond_broadcast(v7_cond_t *c);

int v7_tls_set(uint32_t key, void *val);
void *v7_tls_get(uint32_t key);

/* User-space thread layer (os/user/v7_threads.c). */
uint32_t v7_thread_self(void);
int v7_thread_multi(void);
void v7_thread_yield(void);
void v7_thread_yield_if_multi(void);
int v7_thread_create(uint32_t *thread, void *(*start)(void *), void *arg, unsigned int stacksize);
int v7_thread_join(uint32_t thread, void **result);
void v7_thread_exit(void *result);

int v7_thread_tls_create_key(void);
int v7_thread_tls_set(uint32_t key, void *val);
void *v7_thread_tls_get(uint32_t key);

#endif

/* User-space cooperative thread layer (os/user/v7_threads.c). */
uint32_t v7_thread_self(void);
int v7_thread_multi(void);
void v7_thread_yield(void);
void v7_thread_yield_if_multi(void);
int v7_thread_create(uint32_t *thread, void *(*start)(void *), void *arg);
int v7_thread_join(uint32_t thread, void **result);
void v7_thread_exit(void *result);
int v7_thread_set_blocked(void);
int v7_thread_set_runnable(int index);
int v7_thread_tls_set(uint32_t key, void *value);
void *v7_thread_tls_get(uint32_t key);
