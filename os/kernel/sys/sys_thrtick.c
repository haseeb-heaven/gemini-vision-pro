/* ReUnix project code; not part of original Research Unix V7. */
/* Per-process user-thread preemption timer: deliver SIGUSR1 (16) every
 * slice clock ticks while the process runs in user mode.  A slice of 0
 * disarms the timer. */

#include "../h/param.h"
#include "../h/systm.h"
#include "../h/dir.h"
#include "../h/user.h"
#include "../h/proc.h"

void sys_thrtick(void)
{
	register struct a {
		int slice;
	} *uap;

	uap = (struct a *)u.u_ap;
	if (uap->slice < 0) {
		u.u_error = EINVAL;
		return;
	}
	u.u_thread_slice = uap->slice;
	u.u_thread_ticks = uap->slice;
	u.u_r.r_val1 = 0;
}
