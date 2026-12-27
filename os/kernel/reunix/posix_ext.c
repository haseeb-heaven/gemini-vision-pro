/* ReUnix project code; not part of original Research Unix V7. */
/*
 * POSIX.1-2017 compatibility syscall extensions on the V7/x86 kernel:
 * process groups and sessions, signal masks, fcntl record locks,
 * symbolic links, and SysV IPC (shm/msg/sem).
 */

#include "../h/param.h"
#include "../h/systm.h"
#include "../h/dir.h"
#include "../h/user.h"
#include "../h/proc.h"
#include "../h/file.h"
#include "../h/inode.h"
#include "../h/reg.h"
#include "../h/map.h"
#include "../h/seg.h"

#define K_IPC_PRIVATE 0
#define K_IPC_CREAT   01000
#define K_IPC_EXCL    02000
#define K_IPC_RMID    0
#define K_IPC_SET     1
#define K_IPC_STAT    2

#define K_SHM_RDONLY  010000
#define K_PROT_READ   1
#define K_PROT_WRITE  2
#define V7_MAP_SYSV   0x40

#define K_IPC_SHMGET  1
#define K_IPC_SHMAT   2
#define K_IPC_SHMDT   3
#define K_IPC_SHMCTL  4
#define K_IPC_MSGGET  5
#define K_IPC_MSGSND  6
#define K_IPC_MSGRCV  7
#define K_IPC_MSGCTL  8
#define K_IPC_SEMGET  9
#define K_IPC_SEMOP   10
#define K_IPC_SEMCTL  11

#define K_MSG_NOERROR 04000

#define K_MAX_SHM_SEGS 8
#define K_MAX_MSGQ     8
#define K_MAX_MSG      8
#define K_MSG_MAX_LEN  256
#define K_MAX_SEMSET   8
#define K_MAX_NSEM     8

struct k_ipc_req {
	int op;
	int a0;
	int a1;
	int a2;
	int a3;
	int a4;
	int a5;
	void *buf;
	unsigned int len;
	int out[4];
};

struct k_shm_seg {
	int used;
	int key;
	int mode;
	int size;
	unsigned int paddr;
	unsigned int npages;
	int attach;
	int removed;
	short uid;
	short gid;
};

struct k_msg_entry {
	int used;
	int type;
	int len;
	char data[K_MSG_MAX_LEN];
};

struct k_msg_queue {
	int used;
	int key;
	int mode;
	int nmsg;
	struct k_msg_entry msgs[K_MAX_MSG];
	short uid;
	short gid;
};

struct k_sem_set {
	int used;
	int key;
	int mode;
	int nsems;
	int val[K_MAX_NSEM];
	short uid;
	short gid;
};

struct k_sembuf {
	short sem_num;
	short sem_op;
	short sem_flg;
};

static struct k_shm_seg k_shms[K_MAX_SHM_SEGS];
static struct k_msg_queue k_msgqs[K_MAX_MSGQ];
static struct k_sem_set k_semsets[K_MAX_SEMSET];

/* ---- fcntl record locks ---- */

#define K_MAX_LOCKS 32
#define K_F_RDLCK 1
#define K_F_WRLCK 2

struct k_lock {
	int used;
	int dev;
	int ino;
	int pid;
	int type;
};

static struct k_lock k_locks[K_MAX_LOCKS];

struct k_flock {
	short l_type;
	short l_whence;
	int l_start;
	int l_len;
	int l_pid;
};

void posix_release_proc(int pid)
{
	int i;

	posix_rt_release_proc(pid);
	for (i = 0; i < K_MAX_LOCKS; i++)
		if (k_locks[i].used && k_locks[i].pid == pid)
			k_locks[i].used = 0;
}

static int lock_conflict(struct inode *ip, int pid, int type)
{
	int i;

	for (i = 0; i < K_MAX_LOCKS; i++) {
		if (!k_locks[i].used)
			continue;
		if (k_locks[i].dev != (int)ip->i_dev ||
		    k_locks[i].ino != (int)ip->i_number)
			continue;
		if (k_locks[i].pid == pid)
			continue;
		if (type == K_F_RDLCK && k_locks[i].type == K_F_RDLCK)
			continue;
		return i;
	}
	return -1;
}

/* ---- process groups and sessions ---- */

void sys_getpgrp(void)
{
	struct proc *p = u.u_procp;

	if (p->p_pgrp == 0)
		p->p_pgrp = p->p_pid;
	u.u_r.r_val1 = p->p_pgrp;
}

void sys_setsid(void)
{
	struct proc *p = u.u_procp;

	if (p->p_pgrp == p->p_pid) {
		u.u_error = EPERM;
		return;
	}
	p->p_sess = p->p_pid;
	p->p_pgrp = p->p_pid;
	u.u_r.r_val1 = p->p_sess;
}

void sys_setpgid(void)
{
	struct a {
		int pid;
		int pgid;
	} *uap;
	struct proc *p, *target;
	int pgid;

	uap = (struct a *)u.u_ap;
	p = u.u_procp;
	target = p;
	if (uap->pid != 0 && uap->pid != p->p_pid) {
		for (target = &proc[0]; target < &proc[NPROC]; target++)
			if (target->p_stat != 0 && target->p_pid == uap->pid)
				break;
		if (target >= &proc[NPROC]) {
			u.u_error = ESRCH;
			return;
		}
		if (u.u_uid != 0 && u.u_uid != target->p_uid) {
			u.u_error = EPERM;
			return;
		}
	}
	pgid = uap->pgid;
	if (pgid == 0)
		pgid = target->p_pid;
	if (pgid < 0) {
		u.u_error = EINVAL;
		return;
	}
	target->p_pgrp = (short)pgid;
	u.u_r.r_val1 = 0;
}

/* ---- signal mask ---- */

void sys_sigprocmask(void)
{
	struct a {
		int how;
		unsigned int *set;
		unsigned int *oldset;
	} *uap;
	unsigned int cur = u.u_sigmask;
	unsigned int set = 0;
	unsigned int saved;

	uap = (struct a *)u.u_ap;
	if (uap->set != NULL) {
		if (copyin((caddr_t)uap->set, (caddr_t)&set, sizeof(set))) {
			u.u_error = EFAULT;
			return;
		}
		switch (uap->how) {
		case 0: /* SIG_BLOCK */
			saved = cur | set;
			break;
		case 1: /* SIG_UNBLOCK */
			saved = cur & ~set;
			break;
		case 2: /* SIG_SETMASK */
			saved = set;
			break;
		default:
			u.u_error = EINVAL;
			return;
		}
		/* ReUnix (#577): SIGKILL can never be blocked. */
		saved &= ~(1U << (SIGKIL - 1));
		u.u_sigmask = saved;
	}
	if (uap->oldset != NULL &&
	    copyout((caddr_t)&cur, (caddr_t)uap->oldset, sizeof(cur))) {
		u.u_error = EFAULT;
		return;
	}
	u.u_r.r_val1 = 0;
}

/* ---- fcntl ---- */

void sys_fcntl(void)
{
	struct a {
		int fd;
		int cmd;
		int arg;
	} *uap;
	struct file *fp;
	struct inode *ip;
	struct k_flock fl;
	int i;

	uap = (struct a *)u.u_ap;
	fp = getf(uap->fd);
	if (fp == NULL)
		return;
	switch (uap->cmd) {
	case 0: { /* F_DUPFD */
		int newfd = uap->arg;
		if (newfd < 0)
			newfd = 0;
		for (i = newfd; i < NOFILE; i++)
			if (u.u_ofile[i] == NULL)
				break;
		if (i >= NOFILE) {
			u.u_error = EMFILE;
			return;
		}
		u.u_ofile[i] = fp;
		fp->f_count++;
		u.u_pofile[i] = 0;
		u.u_r.r_val1 = i;
		break;
	}
	case 1: /* F_GETFD */
		u.u_r.r_val1 = (u.u_pofile[uap->fd] & EXCLOSE) ? 1 : 0;
		break;
	case 2: /* F_SETFD */
		if (uap->arg & 1)
			u.u_pofile[uap->fd] |= EXCLOSE;
		else
			u.u_pofile[uap->fd] &= ~EXCLOSE;
		u.u_r.r_val1 = 0;
		break;
	case 3: /* F_GETFL */
		if ((fp->f_flag & FREAD) && (fp->f_flag & FWRITE))
			u.u_r.r_val1 = 2;
		else if (fp->f_flag & FWRITE)
			u.u_r.r_val1 = 1;
		else
			u.u_r.r_val1 = 0;
		break;
	case 4: /* F_SETFL */
		u.u_r.r_val1 = 0;
		break;
	case 5: /* F_GETLK */
		if (fp->f_inode == NULL) {
			u.u_error = EBADF;
			return;
		}
		if (copyin((caddr_t)uap->arg, (caddr_t)&fl, sizeof(fl))) {
			u.u_error = EFAULT;
			return;
		}
		if (fl.l_type != 0) {
			int type = (fl.l_type == K_F_WRLCK) ? K_F_WRLCK : K_F_RDLCK;
			int c = lock_conflict(fp->f_inode, u.u_procp->p_pid, type);
			if (c >= 0) {
				fl.l_type = (short)k_locks[c].type;
				fl.l_pid = k_locks[c].pid;
			} else {
				fl.l_type = 0; /* F_UNLCK */
				fl.l_pid = 0;
			}
		} else {
			fl.l_type = 0;
		}
		if (copyout((caddr_t)&fl, (caddr_t)uap->arg, sizeof(fl))) {
			u.u_error = EFAULT;
			return;
		}
		u.u_r.r_val1 = 0;
		break;
	case 6: /* F_SETLK */
	case 7: /* F_SETLKW */
		if (fp->f_inode == NULL) {
			u.u_error = EBADF;
			return;
		}
		if (copyin((caddr_t)uap->arg, (caddr_t)&fl, sizeof(fl))) {
			u.u_error = EFAULT;
			return;
		}
		ip = fp->f_inode;
		if (fl.l_type == 0) {
			/* F_UNLCK: drop this process's lock on the inode. */
			for (i = 0; i < K_MAX_LOCKS; i++)
				if (k_locks[i].used &&
				    k_locks[i].pid == u.u_procp->p_pid &&
				    k_locks[i].dev == (int)ip->i_dev &&
				    k_locks[i].ino == (int)ip->i_number)
					k_locks[i].used = 0;
			u.u_r.r_val1 = 0;
			break;
		}
		if (fl.l_type != K_F_RDLCK && fl.l_type != K_F_WRLCK) {
			u.u_error = EINVAL;
			return;
		}
		if (lock_conflict(ip, u.u_procp->p_pid, fl.l_type) >= 0) {
			u.u_error = EAGAIN;
			return;
		}
		for (i = 0; i < K_MAX_LOCKS; i++)
			if (k_locks[i].used &&
			    k_locks[i].pid == u.u_procp->p_pid &&
			    k_locks[i].dev == (int)ip->i_dev &&
			    k_locks[i].ino == (int)ip->i_number)
				break;
		if (i >= K_MAX_LOCKS) {
			for (i = 0; i < K_MAX_LOCKS; i++)
				if (!k_locks[i].used)
					break;
		}
		if (i >= K_MAX_LOCKS) {
			u.u_error = ENOLCK;
			return;
		}
		k_locks[i].used = 1;
		k_locks[i].dev = (int)ip->i_dev;
		k_locks[i].ino = (int)ip->i_number;
		k_locks[i].pid = u.u_procp->p_pid;
		k_locks[i].type = fl.l_type;
		u.u_r.r_val1 = 0;
		break;
	default:
		u.u_error = EINVAL;
		break;
	}
}

/* ---- symbolic links ---- */

void sys_symlink(void)
{
	struct a {
		char *target;
		char *linkname;
	} *uap;
	struct inode *ip;
	char kbuf[512];
	int len = 0;
	int ch;
	int old_nofollow;

	uap = (struct a *)u.u_ap;
	for (;;) {
		ch = fubyte((caddr_t)uap->target + len);
		if (ch < 0) {
			u.u_error = EFAULT;
			return;
		}
		if (ch == 0)
			break;
		if (len >= (int)sizeof(kbuf) - 1) {
			u.u_error = ENAMETOOLONG;
			return;
		}
		kbuf[len++] = (char)ch;
	}
	kbuf[len] = '\0';
	if (len == 0) {
		u.u_error = ENOENT;
		return;
	}
	old_nofollow = namei_nofollow;
	namei_nofollow = 1;
	u.u_dirp = (caddr_t)uap->linkname;
	ip = namei(uchar, 1);
	if (ip != NULL) {
		u.u_error = EEXIST;
		iput(ip);
		namei_nofollow = old_nofollow;
		return;
	}
	if (u.u_error) {
		namei_nofollow = old_nofollow;
		return;
	}
	ip = maknode(IFLNK | 0777);
	if (ip != NULL) {
		u.u_base = kbuf;
		u.u_count = (unsigned)len;
		u.u_offset = 0;
		u.u_segflg = 1;
		writei(ip);
		ip->i_flag |= IUPD|ICHG;
		iput(ip);
		u.u_r.r_val1 = 0;
	}
	namei_nofollow = old_nofollow;
}

void sys_readlink(void)
{
	struct a {
		char *path;
		char *buf;
		int bufsiz;
	} *uap;
	struct inode *ip;
	int len, n;
	caddr_t sbase;
	unsigned int scount;
	off_t soff;
	char sseg;
	int old_nofollow;

	uap = (struct a *)u.u_ap;
	if (uap->bufsiz <= 0) {
		u.u_error = EINVAL;
		return;
	}
	old_nofollow = namei_nofollow;
	namei_nofollow = 1;
	u.u_dirp = (caddr_t)uap->path;
	ip = namei(uchar, 0);
	namei_nofollow = old_nofollow;
	if (ip == NULL)
		return;
	if ((ip->i_mode & IFMT) != IFLNK) {
		u.u_error = EINVAL;
		iput(ip);
		return;
	}
	len = (int)ip->i_size;
	if (len > uap->bufsiz)
		len = uap->bufsiz;
	if (len < 0)
		len = 0;
	sbase = u.u_base;
	scount = u.u_count;
	soff = u.u_offset;
	sseg = u.u_segflg;
	u.u_base = uap->buf;
	u.u_count = (unsigned)len;
	u.u_offset = 0;
	u.u_segflg = 0;
	readi(ip);
	u.u_base = sbase;
	u.u_count = scount;
	u.u_offset = soff;
	u.u_segflg = sseg;
	n = len;
	u.u_r.r_val1 = n;
	iput(ip);
}

void sys_lstat(void)
{
	struct a {
		char *fname;
		struct stat *sb;
	} *uap;
	struct inode *ip;
	int old_nofollow;

	uap = (struct a *)u.u_ap;
	old_nofollow = namei_nofollow;
	namei_nofollow = 1;
	u.u_dirp = (caddr_t)uap->fname;
	ip = namei(uchar, 0);
	namei_nofollow = old_nofollow;
	if (ip == NULL)
		return;
	stat1(ip, uap->sb, (off_t)0);
	iput(ip);
}

/* ---- SysV IPC ---- */

/* ReUnix: SysV IPC ownership and permission check (read/write classes). */
static int ipc_permitted(short owner_uid, short owner_gid, int mode, int need)
{
	if (u.u_uid == 0)
		return 1;
	if (u.u_uid == owner_uid) {
		if ((mode & (need << 6)) == (need << 6))
			return 1;
		return 0;
	}
	if (groupmember(owner_gid)) {
		if ((mode & (need << 3)) == (need << 3))
			return 1;
		return 0;
	}
	return (mode & need) == need;
}

static int ipc_owner_or_root(short owner_uid)
{
	return u.u_uid == 0 || u.u_uid == owner_uid;
}


static int shm_find_key(int key)
{
	int i;

	for (i = 0; i < K_MAX_SHM_SEGS; i++)
		if (k_shms[i].used && !k_shms[i].removed && k_shms[i].key == key)
			return i;
	return -1;
}

static int shm_do_get(int key, int size, int flags)
{
	int i, npages;
	unsigned paddr, j;

	if (key != K_IPC_PRIVATE) {
		i = shm_find_key(key);
		if (i >= 0) {
			if ((flags & (K_IPC_CREAT|K_IPC_EXCL)) ==
			    (K_IPC_CREAT|K_IPC_EXCL)) {
				u.u_error = EEXIST;
				return -1;
			}
			if (size > k_shms[i].size) {
				u.u_error = EINVAL;
				return -1;
			}
			if (!ipc_permitted(k_shms[i].uid, k_shms[i].gid,
			    k_shms[i].mode, 6)) {
				u.u_error = EACCES;
				return -1;
			}
			return i + 1;
		}
	}
	if ((flags & K_IPC_CREAT) == 0) {
		u.u_error = ENOENT;
		return -1;
	}
	if (size <= 0 || size > 1024 * PGSZ) {
		u.u_error = EINVAL;
		return -1;
	}
	for (i = 0; i < K_MAX_SHM_SEGS; i++)
		if (!k_shms[i].used)
			break;
	if (i >= K_MAX_SHM_SEGS) {
		u.u_error = ENOSPC;
		return -1;
	}
	npages = (size + PGSZ - 1) / PGSZ;
	if (npages <= 0 || npages > 1024) {
		u.u_error = ENOMEM;
		return -1;
	}
	paddr = (unsigned)malloc(coremap, npages);
	if (paddr == 0) {
		u.u_error = ENOMEM;
		return -1;
	}
	for (j = 0; j < (unsigned)npages; j++)
		clearseg((int)(paddr + j));
	k_shms[i].used = 1;
	k_shms[i].key = key;
	k_shms[i].mode = flags & 0777;
	k_shms[i].size = size;
	k_shms[i].paddr = paddr;
	k_shms[i].npages = (unsigned)npages;
	k_shms[i].attach = 0;
	k_shms[i].removed = 0;
	k_shms[i].uid = u.u_uid;
	k_shms[i].gid = u.u_gid;
	return i + 1;
}

static int msgq_find_key(int key)
{
	int i;

	for (i = 0; i < K_MAX_MSGQ; i++)
		if (k_msgqs[i].used && k_msgqs[i].key == key)
			return i;
	return -1;
}

static int sem_find_key(int key)
{
	int i;

	for (i = 0; i < K_MAX_SEMSET; i++)
		if (k_semsets[i].used && k_semsets[i].key == key)
			return i;
	return -1;
}

static int ipc_do_shmat(int shmid, int addr, int flags)
{
	struct k_shm_seg *s;
	int r;

	(void)addr;
	if (shmid < 1 || shmid > K_MAX_SHM_SEGS)
		return -EINVAL;
	s = &k_shms[shmid - 1];
	if (!s->used || s->removed)
		return -EINVAL;
	if (!ipc_permitted(s->uid, s->gid, s->mode,
	    (flags & K_SHM_RDONLY) ? 4 : 6))
		return -EACCES;
	r = mmap_attach_phys(s->paddr, s->npages,
	    (flags & K_SHM_RDONLY) ? K_PROT_READ : (K_PROT_READ|K_PROT_WRITE));
	if (r < 0)
		return -ENOMEM;
	s->attach++;
	return r;
}

static int ipc_do_shmdt(unsigned int addr)
{
	unsigned int vpage;
	unsigned int paddr = 0;
	int j, i;

	if ((addr & (PGSZ - 1U)) != 0)
		return -EINVAL;
	vpage = addr / PGSZ;
	for (j = 0; j < U_MAX_MMAPS; j++)
		if (u.u_mmaps[j].npages != 0 &&
		    u.u_mmaps[j].vpage == (unsigned short)vpage &&
		    (u.u_mmaps[j].flags & V7_MAP_SYSV)) {
			paddr = u.u_mmaps[j].paddr;
			break;
		}
	if (paddr == 0)
		return -EINVAL;
	for (i = 0; i < K_MAX_SHM_SEGS; i++)
		if (k_shms[i].used && k_shms[i].paddr == paddr) {
			if (k_shms[i].attach > 0)
				k_shms[i].attach--;
			mmap_detach_phys(addr);
			if (k_shms[i].removed && k_shms[i].attach == 0) {
				mfree(coremap, (int)k_shms[i].npages,
				      (int)k_shms[i].paddr);
				k_shms[i].used = 0;
			}
			return 0;
		}
	return -EINVAL;
}

void sys_ipccall(void)
{
	struct a {
		struct k_ipc_req *req;
	} *uap;
	struct k_ipc_req req;
	int i;

	uap = (struct a *)u.u_ap;
	if (copyin((caddr_t)uap->req, (caddr_t)&req, sizeof(req))) {
		u.u_error = EFAULT;
		return;
	}
	req.out[0] = 0;
	switch (req.op) {
	case K_IPC_SHMGET:
		i = shm_do_get(req.a0, req.a1, req.a2);
		if (i < 0)
			return;
		req.out[0] = i;
		break;
	case K_IPC_SHMAT:
		i = ipc_do_shmat(req.a0, req.a1, req.a2);
		if (i < 0) {
			u.u_error = (char)(-i);
			return;
		}
		req.out[0] = i;
		break;
	case K_IPC_SHMDT:
		i = ipc_do_shmdt((unsigned int)req.a0);
		if (i < 0) {
			u.u_error = (char)(-i);
			return;
		}
		req.out[0] = 0;
		break;
	case K_IPC_SHMCTL:
		if (req.a0 < 1 || req.a0 > K_MAX_SHM_SEGS) {
			u.u_error = EINVAL;
			return;
		}
		{
			struct k_shm_seg *s = &k_shms[req.a0 - 1];
			if (!s->used) {
				u.u_error = EINVAL;
				return;
			}
			if (req.a1 == K_IPC_RMID) {
				if (!ipc_owner_or_root(s->uid)) {
					u.u_error = EPERM;
					return;
				}
				s->removed = 1;
				if (s->attach == 0) {
					mfree(coremap, (int)s->npages, (int)s->paddr);
					s->used = 0;
				}
				req.out[0] = 0;
			} else if (req.a1 == K_IPC_STAT) {
				int ds[11];
				if (!ipc_permitted(s->uid, s->gid, s->mode, 4)) {
					u.u_error = EACCES;
					return;
				}
				ds[0] = s->mode;
				ds[1] = s->size;
				ds[2] = s->attach;
				ds[3] = 0;
				ds[4] = 0;
				ds[5] = 0;
				ds[6] = 0;
				ds[7] = 0;
				ds[8] = 0;
				ds[9] = 0;
				ds[10] = 0;
				if (req.buf != NULL &&
				    copyout((caddr_t)ds, (caddr_t)req.buf, sizeof(ds))) {
					u.u_error = EFAULT;
					return;
				}
				req.out[0] = 0;
			} else {
				u.u_error = EINVAL;
				return;
			}
		}
		break;
	case K_IPC_MSGGET:
		if (req.a0 != K_IPC_PRIVATE) {
			i = msgq_find_key(req.a0);
			if (i >= 0) {
				if ((req.a1 & (K_IPC_CREAT|K_IPC_EXCL)) ==
				    (K_IPC_CREAT|K_IPC_EXCL)) {
					u.u_error = EEXIST;
					return;
				}
				req.out[0] = i + 1;
				break;
			}
		}
		if ((req.a1 & K_IPC_CREAT) == 0) {
			u.u_error = ENOENT;
			return;
		}
		for (i = 0; i < K_MAX_MSGQ; i++)
			if (!k_msgqs[i].used)
				break;
		if (i >= K_MAX_MSGQ) {
			u.u_error = ENOSPC;
			return;
		}
		k_msgqs[i].used = 1;
		k_msgqs[i].key = req.a0;
		k_msgqs[i].mode = req.a1 & 0777;
		k_msgqs[i].nmsg = 0;
		k_msgqs[i].uid = u.u_uid;
		k_msgqs[i].gid = u.u_gid;
		req.out[0] = i + 1;
		break;
	case K_IPC_MSGSND:
		if (req.a0 < 1 || req.a0 > K_MAX_MSGQ ||
		    !k_msgqs[req.a0 - 1].used) {
			u.u_error = EINVAL;
			return;
		}
		{
			struct k_msg_queue *q = &k_msgqs[req.a0 - 1];
			int mtype = 0;
			int len = req.a2;
			int j;
			if (!ipc_permitted(q->uid, q->gid, q->mode, 2)) {
				u.u_error = EACCES;
				return;
			}
			if (len < 0 || len > K_MSG_MAX_LEN) {
				u.u_error = EINVAL;
				return;
			}
			if (copyin((caddr_t)req.buf, (caddr_t)&mtype, sizeof(mtype))) {
				u.u_error = EFAULT;
				return;
			}
			if (mtype <= 0) {
				u.u_error = EINVAL;
				return;
			}
			for (j = 0; j < K_MAX_MSG; j++)
				if (!q->msgs[j].used)
					break;
			if (j >= K_MAX_MSG) {
				u.u_error = EAGAIN;
				return;
			}
			if (len > 0 &&
			    copyin((caddr_t)req.buf + sizeof(int),
			        (caddr_t)q->msgs[j].data, len)) {
				u.u_error = EFAULT;
				return;
			}
			q->msgs[j].used = 1;
			q->msgs[j].type = mtype;
			q->msgs[j].len = len;
			q->nmsg++;
			req.out[0] = 0;
		}
		break;
	case K_IPC_MSGRCV:
		if (req.a0 < 1 || req.a0 > K_MAX_MSGQ ||
		    !k_msgqs[req.a0 - 1].used) {
			u.u_error = EINVAL;
			return;
		}
		{
			struct k_msg_queue *q = &k_msgqs[req.a0 - 1];
			int msgtyp = req.a3;
			int msgsz = req.a2;
			int flags = req.a4;
			int j, found = -1;
			if (!ipc_permitted(q->uid, q->gid, q->mode, 4)) {
				u.u_error = EACCES;
				return;
			}
			if (msgsz < 0) {
				u.u_error = EINVAL;
				return;
			}
			for (j = 0; j < K_MAX_MSG; j++) {
				if (!q->msgs[j].used)
					continue;
				if (msgtyp == 0)
					found = j;
				else if (msgtyp > 0 && q->msgs[j].type == msgtyp)
					found = j;
				else if (msgtyp < 0 && q->msgs[j].type <= -msgtyp)
					found = j;
				if (found >= 0)
					break;
			}
			if (found < 0) {
				u.u_error = ENOMSG;
				return;
			}
			if (q->msgs[found].len > msgsz) {
				if ((flags & K_MSG_NOERROR) == 0) {
					u.u_error = E2BIG;
					return;
				}
				q->msgs[found].len = msgsz;
			}
			if (copyout((caddr_t)&q->msgs[found].type,
			        (caddr_t)req.buf, sizeof(int)) ||
			    (q->msgs[found].len > 0 &&
			     copyout((caddr_t)q->msgs[found].data,
			         (caddr_t)req.buf + sizeof(int),
			         q->msgs[found].len))) {
				u.u_error = EFAULT;
				return;
			}
			req.out[0] = q->msgs[found].len;
			q->msgs[found].used = 0;
			q->nmsg--;
		}
		break;
	case K_IPC_MSGCTL:
		if (req.a0 < 1 || req.a0 > K_MAX_MSGQ ||
		    !k_msgqs[req.a0 - 1].used) {
			u.u_error = EINVAL;
			return;
		}
		if (req.a1 == K_IPC_RMID) {
			if (!ipc_owner_or_root(k_msgqs[req.a0 - 1].uid)) {
				u.u_error = EPERM;
				return;
			}
			k_msgqs[req.a0 - 1].used = 0;
			k_msgqs[req.a0 - 1].nmsg = 0;
			req.out[0] = 0;
		} else {
			u.u_error = EINVAL;
			return;
		}
		break;
	case K_IPC_SEMGET:
		if (req.a0 != K_IPC_PRIVATE) {
			i = sem_find_key(req.a0);
			if (i >= 0) {
				if ((req.a2 & (K_IPC_CREAT|K_IPC_EXCL)) ==
				    (K_IPC_CREAT|K_IPC_EXCL)) {
					u.u_error = EEXIST;
					return;
				}
				req.out[0] = i + 1;
				break;
			}
		}
		if ((req.a2 & K_IPC_CREAT) == 0) {
			u.u_error = ENOENT;
			return;
		}
		if (req.a1 < 1 || req.a1 > K_MAX_NSEM) {
			u.u_error = EINVAL;
			return;
		}
		for (i = 0; i < K_MAX_SEMSET; i++)
			if (!k_semsets[i].used)
				break;
		if (i >= K_MAX_SEMSET) {
			u.u_error = ENOSPC;
			return;
		}
		k_semsets[i].used = 1;
		k_semsets[i].key = req.a0;
		k_semsets[i].mode = req.a2 & 0777;
		k_semsets[i].nsems = req.a1;
		k_semsets[i].uid = u.u_uid;
		k_semsets[i].gid = u.u_gid;
		{
			int k;
			for (k = 0; k < K_MAX_NSEM; k++)
				k_semsets[i].val[k] = 0;
		}
		req.out[0] = i + 1;
		break;
	case K_IPC_SEMOP:
		if (req.a0 < 1 || req.a0 > K_MAX_SEMSET ||
		    !k_semsets[req.a0 - 1].used) {
			u.u_error = EINVAL;
			return;
		}
		{
			struct k_sem_set *s = &k_semsets[req.a0 - 1];
			int nsops = req.a2;
			int j;
			if (!ipc_permitted(s->uid, s->gid, s->mode, 6)) {
				u.u_error = EACCES;
				return;
			}
			if (nsops <= 0 || nsops > 32) {
				u.u_error = EINVAL;
				return;
			}
			for (j = 0; j < nsops; j++) {
				struct k_sembuf sb;
				if (copyin((caddr_t)req.a1 + j * sizeof(sb),
				        (caddr_t)&sb, sizeof(sb))) {
					u.u_error = EFAULT;
					return;
				}
				if (sb.sem_num < 0 || sb.sem_num >= s->nsems) {
					u.u_error = EFBIG;
					return;
				}
				if (sb.sem_op < 0) {
					if (s->val[sb.sem_num] < -sb.sem_op) {
						u.u_error = EAGAIN;
						return;
					}
				}
				s->val[sb.sem_num] += sb.sem_op;
			}
			req.out[0] = 0;
		}
		break;
	case K_IPC_SEMCTL:
		if (req.a0 < 1 || req.a0 > K_MAX_SEMSET ||
		    !k_semsets[req.a0 - 1].used) {
			u.u_error = EINVAL;
			return;
		}
		{
			struct k_sem_set *s = &k_semsets[req.a0 - 1];
			int semnum = req.a1;
			int cmd = req.a2;
			if (cmd == K_IPC_RMID) {
				if (!ipc_owner_or_root(s->uid)) {
					u.u_error = EPERM;
					return;
				}
				s->used = 0;
				req.out[0] = 0;
			} else if (cmd == 12) { /* GETVAL */
				if (!ipc_permitted(s->uid, s->gid, s->mode, 4)) {
					u.u_error = EACCES;
					return;
				}
				if (semnum < 0 || semnum >= s->nsems) {
					u.u_error = EINVAL;
					return;
				}
				req.out[0] = s->val[semnum];
			} else if (cmd == 16) { /* SETVAL */
				if (!ipc_permitted(s->uid, s->gid, s->mode, 2)) {
					u.u_error = EACCES;
					return;
				}
				if (semnum < 0 || semnum >= s->nsems ||
				    req.a3 < 0 || req.a3 > 32767) {
					u.u_error = EINVAL;
					return;
				}
				s->val[semnum] = req.a3;
				req.out[0] = 0;
			} else if (cmd == 13) { /* GETPID */
				if (!ipc_permitted(s->uid, s->gid, s->mode, 4)) {
					u.u_error = EACCES;
					return;
				}
				req.out[0] = 0;
			} else if (cmd == 14 || cmd == 15) { /* GETNCNT/GETZCNT */
				if (!ipc_permitted(s->uid, s->gid, s->mode, 4)) {
					u.u_error = EACCES;
					return;
				}
				req.out[0] = 0;
			} else {
				u.u_error = EINVAL;
				return;
			}
		}
		break;
	default:
		u.u_error = EINVAL;
		return;
	}
	if (copyout((caddr_t)req.out,
	        (caddr_t)uap->req + ((char *)&req.out - (char *)&req),
	        sizeof(req.out))) {
		u.u_error = EFAULT;
		return;
	}
	u.u_r.r_val1 = 0;
}
