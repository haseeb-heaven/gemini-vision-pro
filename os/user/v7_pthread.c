/* ReUnix project code; not part of original Research Unix V7. */

#include "v7_pthread.h"
#include "v7_sys.h"

void v7_mutex_init(v7_mutex_t *m)
{
	__atomic_store_n(&m->state, 0U, __ATOMIC_SEQ_CST);
}

void v7_mutex_lock(v7_mutex_t *m)
{
	while (__sync_val_compare_and_swap(&m->state, 0U, 1U) != 0U) {
		if (v7_thread_multi()) {
			v7_thread_yield();
			continue;
		}
		v7_futex(&m->state, V7_FUTEX_WAIT, 1U);
	}
}

void v7_mutex_unlock(v7_mutex_t *m)
{
	__atomic_store_n(&m->state, 0U, __ATOMIC_SEQ_CST);
	v7_futex(&m->state, V7_FUTEX_WAKE, 1U);
}

void v7_cond_init(v7_cond_t *c)
{
	__atomic_store_n(&c->seq, 0U, __ATOMIC_SEQ_CST);
}

void v7_cond_wait(v7_cond_t *c, v7_mutex_t *m)
{
	uint32_t seq = __atomic_load_n(&c->seq, __ATOMIC_SEQ_CST);

	v7_mutex_unlock(m);
	while (__atomic_load_n(&c->seq, __ATOMIC_SEQ_CST) == seq) {
		if (v7_thread_multi())
			v7_thread_yield();
		else
			v7_futex(&c->seq, V7_FUTEX_WAIT, seq);
	}
	v7_mutex_lock(m);
}

void v7_cond_signal(v7_cond_t *c)
{
	__sync_fetch_and_add(&c->seq, 1U);
	v7_futex(&c->seq, V7_FUTEX_WAKE, 1U);
}

void v7_cond_broadcast(v7_cond_t *c)
{
	__sync_fetch_and_add(&c->seq, 1U);
	v7_futex(&c->seq, V7_FUTEX_WAKE, 1U);
}

int v7_tls_set(uint32_t key, void *val)
{
	return v7_thread_tls_set(key, val) == 0 ? 0 : -1;
}

void *v7_tls_get(uint32_t key)
{
	return v7_thread_tls_get(key);
}

int v7_tls_create_key_dtor(void (*destructor)(void *))
{
	return v7_thread_tls_create_key_dtor(destructor);
}

int v7_tls_delete_key(uint32_t key)
{
	return v7_thread_tls_delete_key(key);
}
