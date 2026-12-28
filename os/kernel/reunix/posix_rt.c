/* ReUnix project code; not part of original Research Unix V7. */
/*
 * POSIX.1-2017 realtime extensions on the V7/x86 kernel: high-resolution
 * clock_gettime/clock_getres/clock_settime, nanosleep, and per-process
 * POSIX timers with signal notification (syscall 75).
 *
 * Time is derived from the 60 Hz V7 clock interrupt: `time` holds wall-clock
 * seconds and `rt_ticks` counts ticks since boot for CLOCK_MONOTONIC.
 */

#include "../h/param.h"
#include "../h/systm.h"
#include "../h/dir.h"
#include "../h/user.h"
#include "../h/proc.h"

#define K_RT_CLOCK_GETTIME      1
#define K_RT_CLOCK_SETTIME      2
#define K_RT_CLOCK_GETRES       3
#define K_RT_NANOSLEEP          4
#define K_RT_TIMER_CREATE       5
#define K_RT_TIMER_SETTIME      6
#define K_RT_TIMER_GETTIME      7
#define K_RT_TIMER_DELETE       8
#define K_RT_TIMER_GETOVERRUN   9

#define K_CLOCK_REALTIME        0
#define K_CLOCK_MONOTONIC       1
#define K_CLOCK_PROCESS_CPUTIME 2

#define K_TIMER_ABSTIME         1
#define K_SIGEV_SIGNAL          0
#define K_SIGEV_NONE            1

#define K_MAX_TIMERS            32

struct k_rt_ts {
	int sec;
	int nsec;
};

struct k_rt_its {
	struct k_rt_ts interval;
	struct k_rt_ts value;
};

struct k_rt_timer {
	int used;
	int owner;
	int notify;
	int sig;
	int value;
	int clockid;
	int armed;
	long expire;
	int interval;
	int overrun;
};

static struct k_rt_timer k_timers[K_MAX_TIMERS];
static long rt_sleep_chan;
static long rt_ticks;

static void rt_wakeup(caddr_t arg)
{
	wakeup(arg);
}

static int rt_valid_clock(int clockid)
{
	return clockid == K_CLOCK_REALTIME || clockid == K_CLOCK_MONOTONIC ||
	       clockid == K_CLOCK_PROCESS_CPUTIME;
}

static int rt_to_ticks(int sec, int nsec)
{
	long ticks;
	long millis;

	if (sec < 0 || nsec < 0 || nsec >= 1000000000)
		return -1;
	if (sec > 30000000)
		sec = 30000000;
	/* Round sub-tick requests up to the next 60 Hz tick. */
	millis = ((long)nsec / 1000L) * HZ;
	ticks = (long)sec * HZ + (millis + 999999L) / 1000000L;
	if (ticks <= 0 && (sec != 0 || nsec != 0))
		ticks = 1;
	if (ticks > 2000000000L)
		ticks = 2000000000L;
	return (int)ticks;
}

static void rt_from_ticks(long ticks, struct k_rt_ts *ts)
{
	if (ticks < 0)
		ticks = 0;
	ts->sec = (int)(ticks / HZ);
	ts->nsec = (int)((ticks % HZ) * 1000000L / HZ) * 1000;
}

static long rt_now_ticks(int clockid)
{
	if (clockid == K_CLOCK_MONOTONIC)
		return rt_ticks;
	if (clockid == K_CLOCK_PROCESS_CPUTIME)
		return (long)u.u_utime + (long)u.u_stime;
	return (long)time * HZ + lbolt;
}

static int rt_clock_read(int clockid, struct k_rt_ts *ts)
{
	if (clockid == K_CLOCK_PROCESS_CPUTIME) {
		rt_from_ticks((long)u.u_utime + (long)u.u_stime, ts);
		return 0;
	}
	if (clockid == K_CLOCK_MONOTONIC) {
		rt_from_ticks(rt_ticks, ts);
		return 0;
	}
	if (clockid == K_CLOCK_REALTIME) {
		ts->sec = (int)time;
		ts->nsec = (int)((long)lbolt * 1000000L / HZ) * 1000;
		return 0;
	}
	return -1;
}

static struct k_rt_timer *rt_find(int id)
{
	if (id < 1 || id > K_MAX_TIMERS)
		return NULL;
	if (!k_timers[id - 1].used)
		return NULL;
	if (k_timers[id - 1].owner != u.u_procp->p_pid)
		return NULL;
	return &k_timers[id - 1];
}

void posix_rt_release_proc(int pid)
{
	int i;

	for (i = 0; i < K_MAX_TIMERS; i++)
		if (k_timers[i].used && k_timers[i].owner == pid)
			k_timers[i].used = 0;
}

void posix_rt_tick(void)
{
	struct proc *p;
	int i;

	rt_ticks++;
	for (i = 0; i < K_MAX_TIMERS; i++) {
		struct k_rt_timer *t = &k_timers[i];
		int missed = 0;

		if (!t->used || !t->armed)
			continue;
		if ((long)(rt_ticks - t->expire) < 0)
			continue;
		if (t->notify == K_SIGEV_SIGNAL) {
			for (p = &proc[0]; p < &proc[NPROC]; p++)
				if (p->p_stat != 0 && p->p_pid == t->owner) {
					psignal(p, t->sig);
					break;
				}
		}
		if (t->interval > 0) {
			t->expire += t->interval;
			while ((long)(rt_ticks - t->expire) >= 0 && missed < 1000) {
				t->expire += t->interval;
				missed++;
			}
			t->overrun += missed;
		} else {
			t->armed = 0;
		}
	}
}

static void rt_do_clock_gettime(int clockid, int ptr)
{
	struct k_rt_ts ts;

	if (!rt_valid_clock(clockid)) {
		u.u_error = EINVAL;
		return;
	}
	if (ptr == 0) {
		u.u_error = EFAULT;
		return;
	}
	if (rt_clock_read(clockid, &ts) < 0) {
		u.u_error = EINVAL;
		return;
	}
	if (copyout((caddr_t)&ts, (caddr_t)ptr, sizeof(ts))) {
		u.u_error = EFAULT;
		return;
	}
	u.u_r.r_val1 = 0;
}

static void rt_do_clock_settime(int clockid, int ptr)
{
	struct k_rt_ts ts;

	if (clockid != K_CLOCK_REALTIME) {
		u.u_error = EINVAL;
		return;
	}
	if (ptr == 0) {
		u.u_error = EFAULT;
		return;
	}
	if (u.u_uid != 0) {
		u.u_error = EPERM;
		return;
	}
	if (copyin((caddr_t)ptr, (caddr_t)&ts, sizeof(ts))) {
		u.u_error = EFAULT;
		return;
	}
	if (ts.nsec < 0 || ts.nsec >= 1000000000 || ts.sec < 0) {
		u.u_error = EINVAL;
		return;
	}
	time = (time_t)ts.sec;
	u.u_r.r_val1 = 0;
}

static void rt_do_clock_getres(int clockid, int ptr)
{
	struct k_rt_ts ts;

	if (!rt_valid_clock(clockid)) {
		u.u_error = EINVAL;
		return;
	}
	ts.sec = 0;
	ts.nsec = 1000000000L / HZ;
	if (ptr != 0 && copyout((caddr_t)&ts, (caddr_t)ptr, sizeof(ts))) {
		u.u_error = EFAULT;
		return;
	}
	u.u_r.r_val1 = 0;
}

static void rt_do_nanosleep(int reqptr, int remptr)
{
	struct k_rt_ts req;
	struct k_rt_ts rem;
	long deadline;
	int ticks;

	if (reqptr == 0) {
		u.u_error = EFAULT;
		return;
	}
	if (copyin((caddr_t)reqptr, (caddr_t)&req, sizeof(req))) {
		u.u_error = EFAULT;
		return;
	}
	ticks = rt_to_ticks(req.sec, req.nsec);
	if (ticks < 0) {
		u.u_error = EINVAL;
		return;
	}
	if (ticks == 0) {
		u.u_r.r_val1 = 0;
		return;
	}
	deadline = rt_ticks + ticks;
	while ((long)(rt_ticks - deadline) < 0) {
		long remain = deadline - rt_ticks;

		if (remptr != 0) {
			rt_from_ticks(remain, &rem);
			if (copyout((caddr_t)&rem, (caddr_t)remptr,
			    sizeof(rem))) {
				u.u_error = EFAULT;
				return;
			}
		}
		spl6();
		timeout(rt_wakeup, (caddr_t)&rt_sleep_chan,
		    remain > 0 && remain < 2000000000L ? (int)remain : 1);
		sleep((caddr_t)&rt_sleep_chan, PPIPE);
		spl0();
	}
	u.u_r.r_val1 = 0;
}

static void rt_do_timer_create(int notify, int sig, int value, int clockid,
    int outptr)
{
	int i;

	if (outptr == 0) {
		u.u_error = EFAULT;
		return;
	}
	if (!rt_valid_clock(clockid)) {
		u.u_error = EINVAL;
		return;
	}
	if (notify != K_SIGEV_SIGNAL && notify != K_SIGEV_NONE) {
		u.u_error = EINVAL;
		return;
	}
	if (notify == K_SIGEV_SIGNAL && (sig <= 0 || sig >= NSIG)) {
		u.u_error = EINVAL;
		return;
	}
	for (i = 0; i < K_MAX_TIMERS; i++)
		if (!k_timers[i].used)
			break;
	if (i >= K_MAX_TIMERS) {
		u.u_error = EAGAIN;
		return;
	}
	k_timers[i].used = 1;
	k_timers[i].owner = u.u_procp->p_pid;
	k_timers[i].notify = notify;
	k_timers[i].sig = sig;
	k_timers[i].value = value;
	k_timers[i].clockid = clockid;
	k_timers[i].armed = 0;
	k_timers[i].expire = 0;
	k_timers[i].interval = 0;
	k_timers[i].overrun = 0;
	u.u_r.r_val1 = i + 1;
	if (copyout((caddr_t)&u.u_r.r_val1, (caddr_t)outptr, sizeof(int))) {
		k_timers[i].used = 0;
		u.u_error = EFAULT;
		return;
	}
}

static void rt_do_timer_settime(int id, int flags, int newptr, int oldptr)
{
	struct k_rt_timer *t;
	struct k_rt_its its;
	int value_ticks;
	int interval_ticks;

	t = rt_find(id);
	if (t == NULL) {
		u.u_error = EINVAL;
		return;
	}
	if (oldptr != 0) {
		struct k_rt_its old;
		long remain = 0;

		if (t->armed && (long)(t->expire - rt_ticks) > 0)
			remain = t->expire - rt_ticks;
		rt_from_ticks(t->interval, &old.interval);
		rt_from_ticks(remain, &old.value);
		if (copyout((caddr_t)&old, (caddr_t)oldptr, sizeof(old))) {
			u.u_error = EFAULT;
			return;
		}
	}
	if (newptr == 0) {
		u.u_r.r_val1 = 0;
		return;
	}
	if (copyin((caddr_t)newptr, (caddr_t)&its, sizeof(its))) {
		u.u_error = EFAULT;
		return;
	}
	interval_ticks = rt_to_ticks(its.interval.sec, its.interval.nsec);
	if (interval_ticks < 0) {
		u.u_error = EINVAL;
		return;
	}
	if (its.value.sec == 0 && its.value.nsec == 0) {
		t->armed = 0;
		t->interval = interval_ticks;
		t->expire = 0;
		u.u_r.r_val1 = 0;
		return;
	}
	value_ticks = rt_to_ticks(its.value.sec, its.value.nsec);
	if (value_ticks < 0) {
		u.u_error = EINVAL;
		return;
	}
	if (flags & K_TIMER_ABSTIME) {
		if (t->clockid == K_CLOCK_REALTIME) {
			long diff_sec = (long)its.value.sec - (long)time;
			long frac = ((long)its.value.nsec / 1000L) * HZ / 1000000L;

			if (diff_sec < 0)
				value_ticks = 0;
			else if (diff_sec > 30000000L)
				value_ticks = 2000000000L;
			else {
				long remain = diff_sec * HZ + frac - lbolt;
				value_ticks = remain > 0 ? (int)remain : 0;
			}
		} else {
			long now = rt_now_ticks(t->clockid);
			long remain = (long)its.value.sec * HZ +
			    ((long)its.value.nsec / 1000L) * HZ / 1000000L - now;
			value_ticks = remain > 0 ? (int)remain : 0;
		}
	}
	t->interval = interval_ticks;
	t->expire = rt_ticks + value_ticks;
	t->armed = 1;
	t->overrun = 0;
	u.u_r.r_val1 = 0;
}

static void rt_do_timer_gettime(int id, int ptr)
{
	struct k_rt_timer *t;
	struct k_rt_its its;
	long remain = 0;

	t = rt_find(id);
	if (t == NULL) {
		u.u_error = EINVAL;
		return;
	}
	if (ptr == 0) {
		u.u_error = EFAULT;
		return;
	}
	if (t->armed && (long)(t->expire - rt_ticks) > 0)
		remain = t->expire - rt_ticks;
	rt_from_ticks(t->interval, &its.interval);
	rt_from_ticks(remain, &its.value);
	if (copyout((caddr_t)&its, (caddr_t)ptr, sizeof(its))) {
		u.u_error = EFAULT;
		return;
	}
	u.u_r.r_val1 = 0;
}

static void rt_do_timer_delete(int id)
{
	struct k_rt_timer *t;

	t = rt_find(id);
	if (t == NULL) {
		u.u_error = EINVAL;
		return;
	}
	t->used = 0;
	t->armed = 0;
	u.u_r.r_val1 = 0;
}

static void rt_do_timer_getoverrun(int id)
{
	struct k_rt_timer *t;

	t = rt_find(id);
	if (t == NULL) {
		u.u_error = EINVAL;
		return;
	}
	u.u_r.r_val1 = t->overrun;
}

void sys_rtcall(void)
{
	struct a {
		int op;
		int a0;
		int a1;
		int a2;
		int a3;
		int a4;
	} *uap;

	uap = (struct a *)u.u_ap;
	switch (uap->op) {
	case K_RT_CLOCK_GETTIME:
		rt_do_clock_gettime(uap->a0, uap->a1);
		break;
	case K_RT_CLOCK_SETTIME:
		rt_do_clock_settime(uap->a0, uap->a1);
		break;
	case K_RT_CLOCK_GETRES:
		rt_do_clock_getres(uap->a0, uap->a1);
		break;
	case K_RT_NANOSLEEP:
		rt_do_nanosleep(uap->a2, uap->a3);
		break;
	case K_RT_TIMER_CREATE:
		rt_do_timer_create(uap->a0, uap->a1, uap->a2, uap->a3,
		    uap->a4);
		break;
	case K_RT_TIMER_SETTIME:
		rt_do_timer_settime(uap->a0, uap->a1, uap->a2, uap->a3);
		break;
	case K_RT_TIMER_GETTIME:
		rt_do_timer_gettime(uap->a0, uap->a1);
		break;
	case K_RT_TIMER_DELETE:
		rt_do_timer_delete(uap->a0);
		break;
	case K_RT_TIMER_GETOVERRUN:
		rt_do_timer_getoverrun(uap->a0);
		break;
	default:
		u.u_error = EINVAL;
		break;
	}
}
