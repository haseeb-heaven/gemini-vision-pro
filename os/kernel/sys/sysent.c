/* UNIX V7 source code: see /COPYRIGHT or www.tuhs.org for details. */
/* Changed Codebase (ReUnix project): Mechanically modernized to C11. */

#include "../h/param.h"
#include "../h/systm.h"

/*
 * This table is the switch used to transfer
 * to the appropriate routine for processing a system call.
 * Each row contains the number of arguments expected
 * and a pointer to the routine.
 */
void	alarm(void);
void	mpxchan(void);
void	chdir(void);
void	chmod(void);
void	chown(void);
void	setprio(void);
void	chroot(void);
void	close(void);
void	creat(void);
void	dup(void);
void	exec(void);
void	exece(void);
void	fork(void);
void	fstat(void);
void	getgid(void);
void	getpid(void);
void	getuid(void);
void	gtime(void);
void	gtty(void);
void	ioctl(void);
void	kill(void);
void	link(void);
void	mknod(void);
void	nice(void);
void	nosys(void);
void	nullsys(void);
void	open(void);
void	pause(void);
void	pipe(void);
void	profil(void);
void	sys_poll(void);
void	ptrace(void);
void	read(void);
void	rexit(void);
void	saccess(void);
void	sbreak(void);
void	seek(void);
void	setgid(void);
void	setuid(void);
void	smount(void);
void	ssig(void);
void	sys_mmap(void);
void	sys_munmap(void);
void	sys_mprotect(void);
void	sys_socketcall(void);
void	sys_futex(void);
void	stat(void);
void	stime(void);
void	stty(void);
void	sumount(void);
void	ftime(void);
void	sync(void);
void	sysacct(void);
void	syslock(void);
void	sysphys(void);
void	times(void);
void	umask(void);
void	unlink(void);
void	utime(void);
void	wait(void);
void	sys_waitpid(void);
void	write(void);

void	sys_w5sys(void);
void	sys_setgroups(void);
void	sys_getgroups(void);
void	sys_thrtick(void);
void	sys_rtcall(void);

struct sysent sysent[128] =
{
	{ 0, 0, nullsys },			/*  0 = indir */
	{ 1, 1, rexit },			/*  1 = exit */
	{ 0, 0, fork },				/*  2 = fork */
	{ 3, 1, read },				/*  3 = read */
	{ 3, 1, write },			/*  4 = write */
	{ 2, 0, open },				/*  5 = open */
	{ 1, 1, close },			/*  6 = close */
	{ 0, 0, wait },				/*  7 = wait */
	{ 2, 0, creat },			/*  8 = creat */
	{ 2, 0, link },				/*  9 = link */
	{ 1, 0, unlink },			/* 10 = unlink */
	{ 2, 0, exec },				/* 11 = exec */
	{ 1, 0, chdir },			/* 12 = chdir */
	{ 0, 0, gtime },			/* 13 = time */
	{ 3, 0, mknod },			/* 14 = mknod */
	{ 2, 0, chmod },			/* 15 = chmod */
	{ 3, 0, chown },			/* 16 = chown; now 3 args */
	{ 1, 0, sbreak },			/* 17 = break */
	{ 2, 0, stat },				/* 18 = stat */
	{ 4, 1, seek },				/* 19 = seek; now 3 args */
	{ 0, 0, getpid },			/* 20 = getpid */
	{ 3, 0, smount },			/* 21 = mount */
	{ 1, 0, sumount },			/* 22 = umount */
	{ 1, 1, setuid },			/* 23 = setuid */
	{ 0, 0, getuid },			/* 24 = getuid */
	{ 2, 2, stime },			/* 25 = stime */
	{ 4, 1, ptrace },			/* 26 = ptrace */
	{ 1, 1, alarm },			/* 27 = alarm */
	{ 2, 1, fstat },			/* 28 = fstat */
	{ 0, 0, pause },			/* 29 = pause */
	{ 2, 0, utime },			/* 30 = utime */
	{ 2, 1, stty },				/* 31 = stty */
	{ 2, 1, gtty },				/* 32 = gtty */
	{ 2, 0, saccess },			/* 33 = access */
	{ 1, 1, nice },				/* 34 = nice */
	{ 1, 0, ftime },			/* 35 = ftime; formerly sleep */
	{ 0, 0, sync },				/* 36 = sync */
	{ 2, 1, kill },				/* 37 = kill */
	{ 0, 0, nullsys },			/* 38 = switch; inoperative */
	{ 0, 0, nullsys },			/* 39 = setpgrp (not in yet) */
	{ 1, 1, nosys },			/* 40 = tell (obsolete) */
	{ 2, 2, dup },				/* 41 = dup */
	{ 0, 0, pipe },				/* 42 = pipe */
	{ 1, 0, times },			/* 43 = times */
	{ 4, 0, profil },			/* 44 = prof */
	{ 3, 0, sys_poll },			/* 45 = poll */
	{ 1, 1, setgid },			/* 46 = setgid */
	{ 0, 0, getgid },			/* 47 = getgid */
	{ 2, 0, ssig },				/* 48 = sig */
	{ 1, 0, sys_mmap },			/* 49 = mmap */
	{ 2, 0, sys_munmap },			/* 50 = munmap */
	{ 1, 0, sysacct },			/* 51 = turn acct off/on */
	{ 3, 0, sysphys },			/* 52 = set user physical addresses */
	{ 1, 0, syslock },			/* 53 = lock user in core */
	{ 3, 0, ioctl },			/* 54 = ioctl */
	{ 0, 0, nosys },			/* 55 = readwrite (in abeyance) */
	{ 4, 0, mpxchan },			/* 56 = creat mpx comm channel */
	{ 3, 0, sys_mprotect },			/* 57 = mprotect */
	{ 1, 0, sys_socketcall },		/* 58 = socketcall (AF_UNIX) */
	{ 3, 0, exece },			/* 59 = exece */
	{ 1, 0, umask },			/* 60 = umask */
	{ 1, 0, chroot },			/* 61 = chroot */
	{ 2, 0, setprio },			/* 62 = setprio (ReUnix extension) */
	{ 3, 0, sys_futex },			/* 63 = futex (ReUnix sync) */
	{ 0, 0, sys_getpgrp },			/* 64 = getpgrp (POSIX) */
	{ 2, 0, sys_setpgid },			/* 65 = setpgid (POSIX) */
	{ 0, 0, sys_setsid },			/* 66 = setsid (POSIX) */
	{ 3, 0, sys_sigprocmask },		/* 67 = sigprocmask (POSIX) */
	{ 3, 0, sys_fcntl },			/* 68 = fcntl (POSIX) */
	{ 2, 0, sys_symlink },			/* 69 = symlink (POSIX) */
	{ 1, 0, sys_ipccall },			/* 70 = SysV IPC multiplexed */
	{ 3, 0, sys_readlink },			/* 71 = readlink (POSIX) */
	{ 2, 0, sys_lstat },			/* 72 = lstat (POSIX) */
	{ 1, 0, sys_w5sys },			/* 73 = W5 system services multiplexed */
	{ 1, 0, sys_thrtick },			/* 74 = user-thread timer (ReUnix) */
	{ 6, 0, sys_rtcall },			/* 75 = POSIX realtime (ReUnix) */
	{ 2, 0, sys_setgroups },		/* 76 = setgroups (ReUnix) */
	{ 2, 0, sys_getgroups },		/* 77 = getgroups (ReUnix) */
	{ 3, 0, sys_waitpid },			/* 78 = waitpid (ReUnix) */
	{ 0, 0, nosys },			/* 79..127 = unassigned */
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys },
	{ 0, 0, nosys }
};
