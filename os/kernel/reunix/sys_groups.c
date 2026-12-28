/* ReUnix project code; not part of original Research Unix V7.
 * Supplementary group membership (setgroups/getgroups) for the V7 kernel.
 * The effective group id remains u_gid; the supplementary list is consulted
 * by groupmember() in every filesystem and device permission check. */

#define REUNIX_KERNEL
#include "../h/param.h"
#include "../h/systm.h"
#include "../h/dir.h"
#include "../h/user.h"

void sys_setgroups(void)
{
	struct a {
		int size;
		int *list;
	} *uap;
	int gids[REUNIX_NGROUPS];
	int i;

	uap = (struct a *)u.u_ap;
	if (!suser())
		return;
	if (uap->size < 0 || uap->size > REUNIX_NGROUPS) {
		u.u_error = EINVAL;
		return;
	}
	if (uap->size > 0 && uap->list == NULL) {
		u.u_error = EFAULT;
		return;
	}
	for (i = 0; i < uap->size; i++) {
		if (copyin((caddr_t)uap->list + i * sizeof(int),
		    (caddr_t)&gids[i], sizeof(int)) < 0) {
			u.u_error = EFAULT;
			return;
		}
		if (gids[i] < 0 || gids[i] > 0x7fff) {
			u.u_error = EINVAL;
			return;
		}
	}
	for (i = 0; i < uap->size; i++)
		u.u_groups[i] = (short)gids[i];
	u.u_ngroups = (short)uap->size;
}

void sys_getgroups(void)
{
	struct a {
		int size;
		int *list;
	} *uap;
	int count = u.u_ngroups;
	int i;

	uap = (struct a *)u.u_ap;
	if (uap->size < 0) {
		u.u_error = EINVAL;
		return;
	}
	u.u_r.r_val1 = count;
	if (uap->size == 0)
		return;
	if (uap->size < count) {
		u.u_error = EINVAL;
		return;
	}
	for (i = 0; i < count; i++) {
		int gid = (int)u.u_groups[i];
		if (copyout((caddr_t)&gid,
		    (caddr_t)uap->list + i * sizeof(int), sizeof(int)) < 0) {
			u.u_error = EFAULT;
			return;
		}
	}
}
