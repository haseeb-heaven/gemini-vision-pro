/* UNIX V7 source code: see /COPYRIGHT or www.tuhs.org for details. */
/* Changed Codebase (ReUnix project): Mechanically modernized to C11. */

#include "../h/param.h"
#include "../h/systm.h"
#include "../h/dir.h"
#include "../h/user.h"
#include "../h/reg.h"
#include "../h/inode.h"
#include "../h/proc.h"
#include "../h/timeb.h"
#include "../h/buf.h"

static void chdirec(struct inode **ipp);

/*
 * Everything in this file is a routine implementing a system call.
 */

/*
 * return the current time (old-style entry)
 */
void gtime(void)
{
	u.u_r.r_time = time;
}

/*
 * New time entry-- return TOD with milliseconds, timezone,
 * DST flag
 */
void ftime(void)
{
	register struct a {
		struct	timeb	*tp;
	} *uap;
	struct timeb t;
	register unsigned ms;

	uap = (struct a *)u.u_ap;
	spl7();
	t.time = time;
	ms = lbolt;
	spl0();
	if (ms > HZ) {
		ms -= HZ;
		t.time++;
	}
	t.millitm = (1000*ms)/HZ;
	t.timezone = TIMEZONE;
	t.dstflag = DSTFLAG;
	if (copyout((caddr_t)&t, (caddr_t)uap->tp, sizeof(t)) < 0)
		u.u_error = EFAULT;
}

/*
 * Set the time
 */
void stime(void)
{
	register struct a {
		time_t	time;
	} *uap;

	uap = (struct a *)u.u_ap;
	if(suser())
		time = uap->time;
}

void setuid(void)
{
	register int uid;
	register struct a {
		int	uid;
	} *uap;

	uap = (struct a *)u.u_ap;
	uid = uap->uid;
	if (uid < 0 || uid > 0x7fff) {
		u.u_error = EINVAL;
		return;
	}
	if(u.u_ruid == uid || suser()) {
		u.u_uid = uid;
		u.u_procp->p_uid = uid;
		u.u_ruid = uid;
	}
}

void getuid(void)
{

	u.u_r.r_val1 = u.u_ruid;
	u.u_r.r_val2 = u.u_uid;
}

void setgid(void)
{
	register int gid;
	register struct a {
		int	gid;
	} *uap;

	uap = (struct a *)u.u_ap;
	gid = uap->gid;
	if (gid < 0 || gid > 0x7fff) {
		u.u_error = EINVAL;
		return;
	}
	if(u.u_rgid == gid || suser()) {
		u.u_gid = gid;
		u.u_rgid = gid;
	}
}

void getgid(void)
{

	u.u_r.r_val1 = u.u_rgid;
	u.u_r.r_val2 = u.u_gid;
}

void getpid(void)
{
	u.u_r.r_val1 = u.u_procp->p_pid;
	u.u_r.r_val2 = u.u_procp->p_ppid;
}

void sync(void)
{

	update();
}

void nice(void)
{
	register int n;
	register struct a {
		int	niceness;
	} *uap;

	uap = (struct a *)u.u_ap;
	n = uap->niceness;
	if(n < 0 && !suser())
		n = 0;
	n += u.u_procp->p_nice;
	if(n >= 2*NZERO)
		n = 2*NZERO -1;
	if(n < 0)
		n = 0;
	u.u_procp->p_nice = n;
}

/* ReUnix project code; not part of original Research Unix V7.
 * setprio(pid, nice): re-nice another process for renice(1) (#55).
 * Root may change any non-kernel process. A process owned by the caller
 * may only be made less favourable (a larger nice value). */
void setprio(void)
{
	register struct proc *p;
	register struct a {
		int	pid;
		int	nice;
	} *uap;
	int n;

	uap = (struct a *)u.u_ap;
	n = uap->nice;
	if(n < 0)
		n = 0;
	if(n >= 2*NZERO)
		n = 2*NZERO - 1;
	for(p = &proc[0]; p < &proc[NPROC]; p++) {
		if(p->p_stat == NULL || p->p_pid != uap->pid)
			continue;
		if(p <= &proc[1] || (p->p_flag&SSYS) ||
		   p->p_stat == SZOMB || p->p_stat == SIDL) {
			u.u_error = EPERM;
			return;
		}
		if(u.u_uid != 0) {
			if(u.u_uid != p->p_uid || n < p->p_nice) {
				u.u_error = EPERM;
				return;
			}
		}
		p->p_nice = n;
		return;
	}
	u.u_error = ESRCH;
}

/* ReUnix project code; not part of original Research Unix V7.
 * True when a directory entry name equals `name`, which is NUL padded to
 * DIRSIZ in the on-disk directory entry. */
static int reunix_dent_is(const char *name)
{
	int i;

	for (i = 0; i < DIRSIZ; i++) {
		if (name[i] != u.u_dent.d_name[i])
			return 0;
		if (name[i] == '\0')
			return 1;
	}
	return name[DIRSIZ] == '\0';
}

/* ReUnix project code; not part of original Research Unix V7.
 * True when a directory contains a ".." entry that points at pp. */
static int reunix_dir_has_parent(struct inode *ip, struct inode *pp)
{
	struct buf *bp = NULL;
	struct direct dent;
	off_t off;

	for (off = 0; off < ip->i_size; off += sizeof(struct direct)) {
		if ((off&BMASK) == 0) {
			if (bp != NULL)
				brelse(bp);
			bp = bread(ip->i_dev,
				bmap(ip, (daddr_t)(off>>BSHIFT), B_READ));
			if (bp->b_flags & B_ERROR) {
				brelse(bp);
				return 0;
			}
		}
		bcopy(bp->b_un.b_addr+(off&BMASK), (caddr_t)&dent,
			sizeof(struct direct));
		if (dent.d_ino == pp->i_number &&
		    dent.d_name[0] == '.' && dent.d_name[1] == '.' &&
		    dent.d_name[2] == '\0') {
			brelse(bp);
			return 1;
		}
	}
	if (bp != NULL)
		brelse(bp);
	return 0;
}

/* ReUnix project code; not part of original Research Unix V7.
 * True when the directory has an entry other than "." and "..". */
static int reunix_dir_nonempty(struct inode *ip)
{
	struct buf *bp = NULL;
	struct direct dent;
	off_t off;

	for (off = 0; off < ip->i_size; off += sizeof(struct direct)) {
		if ((off&BMASK) == 0) {
			if (bp != NULL)
				brelse(bp);
			bp = bread(ip->i_dev,
				bmap(ip, (daddr_t)(off>>BSHIFT), B_READ));
			if (bp->b_flags & B_ERROR) {
				brelse(bp);
				return 1;
			}
		}
		bcopy(bp->b_un.b_addr+(off&BMASK), (caddr_t)&dent,
			sizeof(struct direct));
		if (dent.d_ino == 0)
			continue;
		if (dent.d_name[0] == '.' && dent.d_name[1] == '\0')
			continue;
		if (dent.d_name[0] == '.' && dent.d_name[1] == '.' &&
		    dent.d_name[2] == '\0')
			continue;
		brelse(bp);
		return 1;
	}
	if (bp != NULL)
		brelse(bp);
	return 0;
}

/* ReUnix project code; not part of original Research Unix V7.
 * Names directly under the root of the root filesystem that nobody,
 * including root, may unlink (issue #54, phase 3). */
static int reunix_protected_entry(struct inode *pp, struct inode *ip)
{
	static const char *const names[] = {
		"bin", "etc", "dev", "usr", "lib", "tmp", "unix", "boot",
		"kernel", 0
	};
	int i;

	if (ip->i_number == ROOTINO)
		return 1;
	if (pp->i_dev != rootdev || pp->i_number != ROOTINO)
		return 0;
	for (i = 0; names[i]; i++)
		if (reunix_dent_is(names[i]))
			return 1;
	return 0;
}

/* ReUnix project code; not part of original Research Unix V7.
 * Inode-identity protection for critical system objects (issue #54).
 * The table is filled once at boot while the system is single threaded. */

enum {
	RP_BIN, RP_ETC, RP_DEV, RP_USR, RP_LIB, RP_TMP, RP_UNIX, RP_BOOT,
	RP_KERNEL, RP_PASSWD, RP_GROUP, RP_COUNT
};

static struct {
	dev_t dev;
	ino_t ino;
} reunix_prot[RP_COUNT];

static int reunix_name_eq(const char *name, const char *dent_name)
{
	int i;

	for (i = 0; i < DIRSIZ; i++) {
		if (dent_name[i] != name[i])
			return 0;
		if (name[i] == '\0')
			return 1;
	}
	return name[DIRSIZ] == '\0';
}

/* Find `name` in directory `dirino` on `dev` and return its inode number. */
static ino_t reunix_dir_find(dev_t dev, ino_t dirino, const char *name)
{
	struct inode *dp;
	struct buf *bp = NULL;
	struct direct dent;
	off_t off;
	ino_t found = 0;

	dp = iget(dev, dirino);
	if (dp == NULL)
		return 0;
	for (off = 0; off < dp->i_size && found == 0;
	     off += sizeof(struct direct)) {
		if ((off&BMASK) == 0) {
			if (bp != NULL)
				brelse(bp);
			bp = bread(dev, bmap(dp, (daddr_t)(off>>BSHIFT), B_READ));
			if (bp->b_flags & B_ERROR) {
				brelse(bp);
				bp = NULL;
				break;
			}
		}
		bcopy(bp->b_un.b_addr+(off&BMASK), (caddr_t)&dent,
		      sizeof(struct direct));
		if (dent.d_ino != 0 && reunix_name_eq(name, dent.d_name))
			found = dent.d_ino;
	}
	if (bp != NULL)
		brelse(bp);
	iput(dp);
	return found;
}

static void reunix_prot_add(int slot, dev_t dev, ino_t ino)
{
	if (ino != 0) {
		reunix_prot[slot].dev = dev;
		reunix_prot[slot].ino = ino;
	}
}

void reunix_protect_init(void)
{
	static const char *const top[] = {
		"bin", "etc", "dev", "usr", "lib", "tmp", "unix", "boot", "kernel"
	};
	int i;

	for (i = 0; i <= RP_KERNEL; i++) {
		/* /tmp is shared scratch space; its own unlink is still blocked by
		 * name in reunix_protected_entry(), and inode protection there would
		 * break mkdir()'s link of ".." to the parent directory. */
		if (i == RP_TMP)
			continue;
		reunix_prot_add(i, rootdev, reunix_dir_find(rootdev, (ino_t)ROOTINO, top[i]));
	}
	if (reunix_prot[RP_ETC].ino != 0) {
		reunix_prot_add(RP_PASSWD, rootdev,
			reunix_dir_find(rootdev, reunix_prot[RP_ETC].ino, "passwd"));
		reunix_prot_add(RP_GROUP, rootdev,
			reunix_dir_find(rootdev, reunix_prot[RP_ETC].ino, "group"));
	}
}

int reunix_inode_protected(struct inode *ip)
{
	int i;

	for (i = 0; i < RP_COUNT; i++)
		if (reunix_prot[i].ino != 0 && reunix_prot[i].dev == ip->i_dev &&
		    reunix_prot[i].ino == ip->i_number)
			return 1;
	return 0;
}

static int reunix_parent_is(struct inode *pp, int slot)
{
	return reunix_prot[slot].ino != 0 && reunix_prot[slot].dev == pp->i_dev &&
	       reunix_prot[slot].ino == pp->i_number;
}

/*
 * Unlink system call.
 * Hard to avoid races here, especially
 * in unlinking directories.
 */
void unlink(void)
{
	register struct inode *ip, *pp;
	struct a {
		char	*fname;
	};

	pp = namei(uchar, 2);
	if(pp == NULL)
		return;
	/*
	 * Check for unlink(".")
	 * to avoid hanging on the iget
	 */
	if (pp->i_number == u.u_dent.d_ino) {
		ip = pp;
		ip->i_count++;
	} else
		ip = iget(pp->i_dev, u.u_dent.d_ino);
	if(ip == NULL)
		goto out1;
	if (ip->i_mode == 0) {
		u.u_error = ENOENT;
		goto out;
	}
	/* Removing "." or ".." corrupts the directory tree. */
	if (reunix_dent_is(".") || reunix_dent_is("..")) {
		u.u_error = EPERM;
		goto out;
	}
	/* ReUnix: sticky directories (e.g. /tmp) let only the file owner, the
	 * directory owner or root remove an entry (#54). */
	if ((pp->i_mode&ISVTX) && u.u_uid != 0 &&
	    u.u_uid != ip->i_uid && u.u_uid != pp->i_uid) {
		u.u_error = EPERM;
		goto out;
	}
	if (reunix_protected_entry(pp, ip) || reunix_inode_protected(ip) ||
	    reunix_parent_is(pp, RP_BIN) || reunix_parent_is(pp, RP_DEV) ||
	    reunix_parent_is(pp, RP_BOOT) ||
	    (reunix_parent_is(pp, RP_ETC) &&
	     (reunix_dent_is("passwd") || reunix_dent_is("group")))) {
		u.u_error = EPERM;
		goto out;
	}
	if((ip->i_mode&IFMT)==IFDIR) {
		if(!suser()) {
			u.u_error = EPERM;
			goto out;
		}
		if (ip->i_size < 0 ||
		    (ip->i_size & (off_t)(sizeof(struct direct) - 1)) != 0) {
			u.u_error = EIO;
			goto out;
		}
		/* Even root must not unlink a non-empty directory. */
		if (reunix_dir_nonempty(ip)) {
			u.u_error = EEXIST;
			goto out;
		}
	}
	/*
	 * Don't unlink a mounted file.
	 */
	if (ip->i_dev != pp->i_dev) {
		u.u_error = EBUSY;
		goto out;
	}
	if (ip->i_flag&ITEXT)
		xrele(ip);	/* try once to free text */
	if (ip->i_flag&ITEXT && ip->i_nlink==1) {
		u.u_error = ETXTBSY;
		goto out;
	}
	u.u_offset -= sizeof(struct direct);
	u.u_base = (caddr_t)&u.u_dent;
	u.u_count = sizeof(struct direct);
	u.u_dent.d_ino = 0;
	writei(pp);
	ip->i_nlink--;
	ip->i_flag |= ICHG;
	/*
	 * ReUnix project code; not part of original Research Unix V7.
	 * rmdir(1) unlinks ".." and "." inside the directory before the
	 * directory entry itself. Those dot unlinks are refused to protect
	 * the tree, so an empty directory removal finishes the V7 bookkeeping
	 * here: drop the parent link held by ".." and release the inode.
	 */
	if(u.u_error == 0 && (ip->i_mode&IFMT) == IFDIR && ip->i_nlink == 1) {
		if (reunix_dir_has_parent(ip, pp) && pp->i_nlink > 0) {
			pp->i_nlink--;
			pp->i_flag |= ICHG;
		}
		ip->i_nlink = 0;
		ip->i_flag |= ICHG;
	}

out:
	iput(ip);
out1:
	iput(pp);
}
void chdir(void)
{
	chdirec(&u.u_cdir);
}

void chroot(void)
{
	if (suser())
		chdirec(&u.u_rdir);
}

static void chdirec(register struct inode **ipp)
{
	register struct inode *ip;
	struct a {
		char	*fname;
	};

	ip = namei(uchar, 0);
	if(ip == NULL)
		return;
	if((ip->i_mode&IFMT) != IFDIR) {
		u.u_error = ENOTDIR;
		goto bad;
	}
	if(access(ip, IEXEC))
		goto bad;
	prele(ip);
	if (*ipp) {
		plock(*ipp);
		iput(*ipp);
	}
	*ipp = ip;
	return;

bad:
	iput(ip);
}

void chmod(void)
{
	register struct inode *ip;
	register struct a {
		char	*fname;
		int	fmode;
	} *uap;

	uap = (struct a *)u.u_ap;
	if ((ip = owner()) == NULL)
		return;
	if (reunix_inode_protected(ip)) {
		u.u_error = EPERM;
		iput(ip);
		return;
	}
	ip->i_mode &= ~07777;
	if (u.u_uid)
		uap->fmode &= ~ISVTX;
	ip->i_mode |= uap->fmode&07777;
	ip->i_flag |= ICHG;
	if (ip->i_flag&ITEXT && (ip->i_mode&ISVTX)==0)
		xrele(ip);
	iput(ip);
}

void chown(void)
{
	register struct inode *ip;
	register struct a {
		char	*fname;
		int	uid;
		int	gid;
	} *uap;

	uap = (struct a *)u.u_ap;
	if (!suser() || (ip = owner()) == NULL)
		return;
	if (reunix_inode_protected(ip)) {
		u.u_error = EPERM;
		iput(ip);
		return;
	}
	ip->i_uid = uap->uid;
	ip->i_gid = uap->gid;
	ip->i_flag |= ICHG;
	iput(ip);
}

void ssig(void)
{
	register int a;
	struct a {
		int	signo;
		int	fun;
	} *uap;

	uap = (struct a *)u.u_ap;
	a = uap->signo;
	if(a<=0 || a>=NSIG || a==SIGKIL) {
		u.u_error = EINVAL;
		return;
	}
	u.u_r.r_val1 = u.u_signal[a] & ~SIGDISPATCH;
	u.u_signal[a] = uap->fun;
	u.u_procp->p_sig &= ~(1<<(a-1));
}

void kill(void)
{
	register struct proc *p, *q;
	register int a;
	register struct a {
		int	pid;
		int	signo;
	} *uap;
	int f, priv;

	uap = (struct a *)u.u_ap;
	if (uap->signo < 0 || uap->signo >= NSIG) {
		u.u_error = EINVAL;
		return;
	}
	f = 0;
	a = uap->pid;
	priv = 0;
	if (a==-1 && u.u_uid==0) {
		priv++;
		a = 0;
	}
	q = u.u_procp;
	for(p = &proc[0]; p < &proc[NPROC]; p++) {
		if(p->p_stat == NULL)
			continue;
		if (a > 0) {
			if (p->p_pid != a)
				continue;
		} else if (a == 0) {
			if (p <= &proc[1])
				continue;
			if (priv == 0 && p->p_pgrp != q->p_pgrp)
				continue;
		} else if (a < -1) {
			if (p <= &proc[1] || p->p_pgrp != -a)
				continue;
		} else {
			continue;
		}
		if(u.u_uid != 0 && u.u_uid != p->p_uid)
			continue;
		/* ReUnix: never signal kernel (SSYS) processes or non-live slots (#54). */
		if (p <= &proc[1] || (p->p_flag&SSYS) ||
		    p->p_stat == SZOMB || p->p_stat == SIDL) {
			u.u_error = EPERM;
			if (a != 0)
				return;
			continue;
		}
		f++;
		psignal(p, uap->signo);
	}
	if(f == 0)
		u.u_error = ESRCH;
}

void times(void)
{
	register struct a {
		time_t	(*times)[4];
	} *uap;

	uap = (struct a *)u.u_ap;
	if (copyout((caddr_t)&u.u_utime, (caddr_t)uap->times, sizeof(*uap->times)) < 0)
		u.u_error = EFAULT;
}

void profil(void)
{
	register struct a {
		short	*bufbase;
		unsigned bufsize;
		unsigned pcoffset;
		unsigned pcscale;
	} *uap;

	uap = (struct a *)u.u_ap;
	/* ReUnix: the clock handler increments profile slots directly in kernel
	 * mode (addupc). A base outside the 64 MiB user window would let any
	 * caller corrupt kernel memory, so validate before arming profiling. */
	if (uap->pcscale != 0) {
		unsigned long base = (unsigned long)(unsigned int)uap->bufbase;
		unsigned long size = (unsigned long)uap->bufsize;

		if (base >= 0x4000000UL || size == 0 ||
		    size > 0x4000000UL - base) {
			u.u_error = EINVAL;
			return;
		}
	}
	u.u_prof.pr_base = uap->bufbase;
	u.u_prof.pr_size = uap->bufsize;
	u.u_prof.pr_off = uap->pcoffset;
	u.u_prof.pr_scale = uap->pcscale;
}

/*
 * alarm clock signal
 */
void alarm(void)
{
	register struct proc *p;
	register int c;
	register struct a {
		int	deltat;
	} *uap;

	uap = (struct a *)u.u_ap;
	p = u.u_procp;
	c = p->p_clktim;
	p->p_clktim = uap->deltat;
	u.u_r.r_val1 = c;
}

/*
 * indefinite wait.
 * no one should wakeup(&u)
 */
void pause(void)
{

	for(;;)
		sleep((caddr_t)&u, PSLEP);
}

/*
 * mode mask for creation of files
 */
void umask(void)
{
	register struct a {
		int	mask;
	} *uap;
	register int t;

	uap = (struct a *)u.u_ap;
	t = u.u_cmask;
	u.u_cmask = uap->mask & 0777;
	u.u_r.r_val1 = t;
}

/*
 * Set IUPD and IACC times on file.
 * Can't set ICHG.
 */
void utime(void)
{
	register struct a {
		char	*fname;
		time_t	*tptr;
	} *uap;
	register struct inode *ip;
	time_t tv[2];

	uap = (struct a *)u.u_ap;
	if ((ip = owner()) == NULL)
		return;
	if (copyin((caddr_t)uap->tptr, (caddr_t)tv, sizeof(tv))) {
		u.u_error = EFAULT;
		return;
	}
	ip->i_flag |= IACC|IUPD|ICHG;
	iupdat(ip, &tv[0], &tv[1]);
	iput(ip);
}
