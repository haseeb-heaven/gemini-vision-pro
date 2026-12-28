/* ReUnix project code; not part of original Research Unix V7. */
/*
 * POSIX/SVR4 poll() I/O multiplexing syscall (syscall 45).
 */

#include "../h/param.h"
#include "../h/systm.h"
#include "../h/dir.h"
#include "../h/user.h"
#include "../h/file.h"
#include "../h/inode.h"
#include "../h/net.h"

#define K_POLLIN   0x0001
#define K_POLLOUT  0x0004
#define K_POLLERR  0x0008
#define K_POLLHUP  0x0010
#define K_POLLNVAL 0x0020
#define K_MAX_POLL 32U
#define K_PIPSIZ   4096

struct k_pollfd {
	int fd;
	short events;
	short revents;
};

static int poll_chan;

static void poll_wakeup(caddr_t arg)
{
	wakeup(arg);
}

static int scan_pollfds(struct k_pollfd *fds, unsigned int nfds)
{
	unsigned int i;
	int ready = 0;

	net_kernel_poll();
	for (i = 0; i < nfds; i++) {
		struct file *fp;
		short rev = 0;

		fds[i].revents = 0;
		if (fds[i].fd < 0)
			continue;
		fp = getf(fds[i].fd);
		if (fp == NULL) {
			u.u_error = 0;
			fds[i].revents = K_POLLNVAL;
			ready++;
			continue;
		}
		if (fp->f_flag & FSOCK) {
			rev = (short)sock_poll_ready(fp, fds[i].events);
		} else if (fp->f_flag & FPIPE) {
			struct inode *ip = fp->f_inode;
			/* A V7 pipe inode is referenced by both ends while the
			 * peer is open, so i_count drops below 2 once the writer
			 * (or reader) closes. Readable means buffered data or
			 * writer closed; writable means space and a live reader. */
			if ((fds[i].events & K_POLLIN) && ip != NULL &&
			    (ip->i_size > 0 || ip->i_count < 2))
				rev |= K_POLLIN;
			if ((fds[i].events & K_POLLOUT) && ip != NULL &&
			    ip->i_size < K_PIPSIZ && ip->i_count >= 2)
				rev |= K_POLLOUT;
			if (ip != NULL && ip->i_count < 2)
				rev |= K_POLLHUP;
		} else if (fp->f_inode != NULL &&
		    (fp->f_inode->i_mode & IFMT) == IFCHR &&
		    major(fp->f_inode->i_un.i_rdev) == 11) {
			rev = (short)pty_poll_ready(fp->f_inode->i_un.i_rdev,
			    fds[i].events);
		} else {
			if (fds[i].events & K_POLLIN)
				rev |= K_POLLIN;
			if (fds[i].events & K_POLLOUT)
				rev |= K_POLLOUT;
		}
		fds[i].revents = rev;
		if (rev != 0)
			ready++;
	}
	return ready;
}

void sys_poll(void)
{
	struct a {
		struct k_pollfd *fds;
		unsigned int nfds;
		int timeout_ms;
	} *uap;
	struct k_pollfd kfdrs[K_MAX_POLL];
	int ready;
	time_t deadline;
	int infinite;

	uap = (struct a *)u.u_ap;
	if (uap->nfds > K_MAX_POLL) {
		u.u_error = EINVAL;
		return;
	}
	if (uap->nfds > 0 && uap->fds == NULL) {
		u.u_error = EFAULT;
		return;
	}
	if (uap->nfds > 0 &&
	    copyin((caddr_t)uap->fds, (caddr_t)kfdrs,
	        uap->nfds * sizeof(struct k_pollfd))) {
		u.u_error = EFAULT;
		return;
	}

	ready = scan_pollfds(kfdrs, uap->nfds);
	if (ready == 0 && uap->timeout_ms != 0) {
		infinite = (uap->timeout_ms < 0);
		deadline = (time_t)((uap->timeout_ms * HZ + 999) / 1000);
		while (ready == 0) {
			if (!infinite && deadline <= 0)
				break;
			net_kernel_poll();
			spl6();
			timeout(poll_wakeup, (caddr_t)&poll_chan, 2);
			sleep((caddr_t)&poll_chan, PPIPE);
			spl0();
			if (!infinite) {
				deadline -= 2;
				if (deadline < 0)
					deadline = 0;
			}
			ready = scan_pollfds(kfdrs, uap->nfds);
		}
	}

	if (uap->nfds > 0 &&
	    copyout((caddr_t)kfdrs, (caddr_t)uap->fds,
	        uap->nfds * sizeof(struct k_pollfd))) {
		u.u_error = EFAULT;
		return;
	}
	u.u_r.r_val1 = ready;
}
