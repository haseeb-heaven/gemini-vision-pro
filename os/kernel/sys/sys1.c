/* UNIX V7 source code: see /COPYRIGHT or www.tuhs.org for details. */
/* Changes: Copyright (c) 1999 Robert Nordier. All rights reserved. */
/* Changed Codebase (ReUnix project): Mechanically modernized to C11. */

#include "../h/param.h"
#include "../h/systm.h"
#include "../h/map.h"
#include "../h/dir.h"
#include "../h/user.h"
#include "../h/proc.h"
#include "../h/buf.h"
#include "../h/reg.h"
#include "../h/inode.h"
#include "../h/seg.h"
#include "../h/acct.h"

#define K_ELF_MAGIC  0x464c457fU
#define K_ET_EXEC    2U
#define K_EM_386     3U
#define K_PT_LOAD    1U
#define K_PT_INTERP  3U
#define K_PT_PHDR    6U
#define K_MAX_PHDRS  16U
#define K_RTLD_PAGE  1024U
#define K_RTLD_ADDR  0x00400000U
#define K_RTLD_MAGIC 0x52544c44U

struct k_rtld_info {
	unsigned int magic;
	unsigned int entry;
	unsigned int phdr;
	unsigned int phnum;
};

struct k_elf32_ehdr {
	unsigned char	e_ident[16];
	unsigned short	e_type;
	unsigned short	e_machine;
	unsigned int	e_version;
	unsigned int	e_entry;
	unsigned int	e_phoff;
	unsigned int	e_shoff;
	unsigned int	e_flags;
	unsigned short	e_ehsize;
	unsigned short	e_phentsize;
	unsigned short	e_phnum;
	unsigned short	e_shentsize;
	unsigned short	e_shnum;
	unsigned short	e_shstrndx;
};

struct k_elf32_phdr {
	unsigned int	p_type;
	unsigned int	p_offset;
	unsigned int	p_vaddr;
	unsigned int	p_paddr;
	unsigned int	p_filesz;
	unsigned int	p_memsz;
	unsigned int	p_flags;
	unsigned int	p_align;
};

static int getxfile(struct inode *ip, int nargc);
static int load_elf32(struct inode *ip, int nargc);
static void setregs(void);

/*
 * exec system call, with and without environments.
 */
struct execa {
	char	*fname;
	char	**argp;
	char	**envp;
};

void exec(void)
{
	((struct execa *)u.u_ap)->envp = NULL;
	exece();
}

void exece(void)
{
	register int nc;
	register char *cp;
	register struct buf *bp;
	register struct execa *uap;
	int na, ne, bno, ucp, ap, c;
	struct inode *ip;

	if ((ip = namei(uchar, 0)) == NULL)
		return;
	bno = 0;
	bp = 0;
	if(access(ip, IEXEC))
		goto bad;
	if((ip->i_mode & IFMT) != IFREG ||
	   (ip->i_mode & (IEXEC|(IEXEC>>3)|(IEXEC>>6))) == 0) {
		u.u_error = EACCES;
		goto bad;
	}
	/*
	 * Collect arguments on "file" in swap space.
	 */
	na = 0;
	ne = 0;
	nc = 0;
	uap = (struct execa *)u.u_ap;
	if ((bno = malloc(swapmap,(NCARGS+BSIZE-1)/BSIZE)) == 0)
		panic("Out of swap");
	if (uap->argp) for (;;) {
		ap = NULL;
		if (uap->argp) {
			ap = fuword((caddr_t)uap->argp);
			uap->argp++;
		}
		if (ap==NULL && uap->envp) {
			uap->argp = NULL;
			if ((ap = fuword((caddr_t)uap->envp)) == NULL)
				break;
			uap->envp++;
			ne++;
		}
		if (ap==NULL)
			break;
		na++;
		if(ap == -1)
			u.u_error = EFAULT;
		do {
			if (nc >= NCARGS-1)
				u.u_error = E2BIG;
			if ((c = fubyte((caddr_t)ap++)) < 0)
				u.u_error = EFAULT;
			if (u.u_error)
				goto bad;
			if ((nc&BMASK) == 0) {
				if (bp)
					bawrite(bp);
				bp = getblk(swapdev, swplo+bno+(nc>>BSHIFT));
				cp = bp->b_un.b_addr;
			}
			nc++;
			*cp++ = c;
		} while (c>0);
	}
	if (bp)
		bawrite(bp);
	bp = 0;
	nc = (nc + NBPW-1) & ~(NBPW-1);
	if (getxfile(ip, nc) || u.u_error)
		goto bad;

	/*
	 * copy back arglist
	 */

	ucp = USTK - nc - NBPW;
	ap = ucp - na*NBPW - 3*NBPW;
	u.u_ar0[ESP] = ap;
	suword((caddr_t)ap, na-ne);
	nc = 0;
	for (;;) {
		ap += NBPW;
		if (na==ne) {
			suword((caddr_t)ap, 0);
			ap += NBPW;
		}
		if (--na < 0)
			break;
		suword((caddr_t)ap, ucp);
		do {
			if ((nc&BMASK) == 0) {
				if (bp)
					brelse(bp);
				bp = bread(swapdev, swplo+bno+(nc>>BSHIFT));
				cp = bp->b_un.b_addr;
			}
			subyte((caddr_t)ucp++, (c = *cp++));
			nc++;
		} while(c&0377);
	}
	suword((caddr_t)ap, 0);
	suword((caddr_t)ucp, 0);
	setregs();
bad:
	if (bp)
		brelse(bp);
	if(bno)
		mfree(swapmap, (NCARGS+BSIZE-1)/BSIZE, bno);
	iput(ip);
}

/*
 * Read in and set up memory for executed file.
 * Zero return is normal;
 * non-zero means only the text is being replaced
 */
static int getxfile(register struct inode *ip, int nargc)
{
	register unsigned ds;
	register unsigned ts, ss;
	register int i;
	long lsize;

	/*
	 * read in first few bytes
	 * of file for segment
	 * sizes:
	 * ux_mag = 407/410/...
	 *  407 is plain executable
	 *  410 is RO text
	 */

	u.u_base = (caddr_t)&u.u_exdata;
	u.u_count = sizeof(u.u_exdata);
	u.u_offset = 0;
	u.u_segflg = 1;
	readi(ip);
	u.u_segflg = 0;
	if(u.u_error)
		goto bad;
	if (u.u_count!=0) {
		u.u_error = ENOEXEC;
		goto bad;
	}
	if ((unsigned int)u.u_exdata.ux_mag == K_ELF_MAGIC)
		return load_elf32(ip, nargc);
	if(u.u_exdata.ux_mag == 0407) {
		lsize = (long)u.u_exdata.ux_dsize + u.u_exdata.ux_tsize;
		u.u_exdata.ux_dsize = lsize;
		if (lsize != u.u_exdata.ux_dsize) {	/* check overflow */
			u.u_error = ENOMEM;
			goto bad;
		}
		u.u_exdata.ux_tsize = 0;
	} else if (u.u_exdata.ux_mag != 0410) {
		u.u_error = ENOEXEC;
		goto bad;
	}
	if(u.u_exdata.ux_tsize!=0 && (ip->i_flag&ITEXT)==0 && ip->i_count!=1) {
		u.u_error = ETXTBSY;
		goto bad;
	}

	/*
	 * find text and data sizes
	 * try them out for possible
	 * overflow of max sizes
	 */
	ts = btoc(u.u_exdata.ux_tsize);
	lsize = (long)u.u_exdata.ux_dsize + u.u_exdata.ux_bsize;
	if (lsize != (unsigned)lsize) {
		u.u_error = ENOMEM;
		goto bad;
	}
	ds = btoc(lsize);
	ss = SSIZE + btoc(nargc);
	if(estabur(ts, ds, ss, 0, RO))
		goto bad;
	
	/*
	 * allocate and clear core
	 * at this point, committed
	 * to the new image
	 */
	
	u.u_prof.pr_scale = 0;
	mmap_free_all();
	xfree();
	i = USIZE+ds+ss;
	expand(i);
	while(--i >= USIZE)
		clearseg(u.u_procp->p_addr+i);
	xalloc(ip);
	
	/*
	 * read in data segment
	 */
	
	estabur((unsigned)0, ds, (unsigned)0, 0, RO);
	u.u_base = 0;
	u.u_offset = sizeof(u.u_exdata)+u.u_exdata.ux_tsize;
	u.u_count = u.u_exdata.ux_dsize;
	readi(ip);
	/*
	 * set SUID/SGID protections, if no tracing
	 */
	if ((u.u_procp->p_flag&STRC)==0) {
		if(ip->i_mode&ISUID)
			if(u.u_uid != 0) {
				u.u_uid = ip->i_uid;
				u.u_procp->p_uid = ip->i_uid;
			}
		if(ip->i_mode&ISGID)
			u.u_gid = ip->i_gid;
	} else
		psignal(u.u_procp, SIGTRC);
	u.u_tsize = ts;
	u.u_dsize = ds;
	u.u_ssize = ss;
	estabur(ts, ds, ss, 0, RO);
bad:
	return(0);
}

/*
 * Native IA-32 ELF32 ET_EXEC loader.
 */
static int load_elf32(struct inode *ip, int nargc)
{
	struct k_elf32_ehdr ehdr;
	struct k_elf32_phdr phdrs[K_MAX_PHDRS];
	unsigned int max_end;
	unsigned int ds;
	unsigned int ss;
	unsigned int k;
	unsigned int phdr_vaddr = 0;
	unsigned int min_load_vaddr = 0xffffffffU;
	int has_interp = 0;
	char interp_path[64];
	char saved_dbuf[DIRSIZ];
	struct inode *ip_interp = NULL;
	struct k_elf32_ehdr interp_ehdr;
	struct k_elf32_phdr interp_phdrs[K_MAX_PHDRS];
	unsigned int interp_min = 0xffffffffU;
	unsigned int interp_max = 0;
	unsigned int interp_npages = 0;
	unsigned int rtld_paddr = 0;
	int loaded_count;
	int entry_ok;
	int i;

	u.u_base = (caddr_t)&ehdr;
	u.u_count = sizeof(ehdr);
	u.u_offset = 0;
	u.u_segflg = 1;
	readi(ip);
	u.u_segflg = 0;
	if (u.u_error || u.u_count != 0) {
		if (u.u_error == 0)
			u.u_error = ENOEXEC;
		return(0);
	}
	if (ehdr.e_ident[0] != 0x7f || ehdr.e_ident[1] != 'E' ||
	    ehdr.e_ident[2] != 'L' || ehdr.e_ident[3] != 'F' ||
	    ehdr.e_ident[4] != 1 || ehdr.e_ident[5] != 1 ||
	    ehdr.e_ident[6] != 1 || ehdr.e_type != K_ET_EXEC ||
	    ehdr.e_machine != K_EM_386 || ehdr.e_phoff < sizeof(ehdr) ||
	    ehdr.e_phentsize != sizeof(struct k_elf32_phdr) ||
	    ehdr.e_phnum == 0 || ehdr.e_phnum > K_MAX_PHDRS) {
		u.u_error = ENOEXEC;
		return(0);
	}

	u.u_base = (caddr_t)phdrs;
	u.u_count = (unsigned int)ehdr.e_phnum * sizeof(struct k_elf32_phdr);
	u.u_offset = ehdr.e_phoff;
	u.u_segflg = 1;
	readi(ip);
	u.u_segflg = 0;
	if (u.u_error || u.u_count != 0) {
		if (u.u_error == 0)
			u.u_error = ENOEXEC;
		return(0);
	}

	max_end = 0;
	loaded_count = 0;
	entry_ok = 0;
	for (k = 0; k < ehdr.e_phnum; k++) {
		unsigned int end_addr;

		if (phdrs[k].p_type == K_PT_INTERP &&
		    phdrs[k].p_filesz > 1 && phdrs[k].p_filesz < sizeof(interp_path)) {
			/* ReUnix: the interpreter path must lie inside the file (#574). */
			if ((unsigned long)phdrs[k].p_offset + phdrs[k].p_filesz >
			    (unsigned long)ip->i_size) {
				u.u_error = ENOEXEC;
				return(0);
			}
			u.u_base = (caddr_t)interp_path;
			u.u_count = phdrs[k].p_filesz;
			u.u_offset = phdrs[k].p_offset;
			u.u_segflg = 1;
			readi(ip);
			u.u_segflg = 0;
			if (u.u_error || u.u_count != 0) {
				u.u_error = ENOEXEC;
				return(0);
			}
			interp_path[phdrs[k].p_filesz] = '\0';
			has_interp = 1;
			continue;
		}
		if (phdrs[k].p_type == K_PT_PHDR) {
			phdr_vaddr = phdrs[k].p_vaddr;
			continue;
		}
		if (phdrs[k].p_type != K_PT_LOAD)
			continue;
		if (phdrs[k].p_memsz == 0)
			continue;
		if (phdrs[k].p_vaddr < min_load_vaddr)
			min_load_vaddr = phdrs[k].p_vaddr;
		if (phdrs[k].p_filesz > phdrs[k].p_memsz) {
			u.u_error = ENOEXEC;
			return(0);
		}
		/* ReUnix: segment contents must lie inside the executable file (#574). */
		if ((unsigned long)phdrs[k].p_offset + phdrs[k].p_filesz >
		    (unsigned long)ip->i_size) {
			u.u_error = ENOEXEC;
			return(0);
		}
		end_addr = phdrs[k].p_vaddr + phdrs[k].p_memsz;
		if (end_addr < phdrs[k].p_vaddr) {
			u.u_error = ENOEXEC;
			return(0);
		}
		if (end_addr > max_end)
			max_end = end_addr;
		if (ehdr.e_entry >= phdrs[k].p_vaddr && ehdr.e_entry < end_addr)
			entry_ok = 1;
		loaded_count++;
	}
	if (loaded_count == 0 || !entry_ok || max_end == 0) {
		u.u_error = ENOEXEC;
		return(0);
	}

	if (has_interp) {
		bcopy((caddr_t)u.u_dbuf, (caddr_t)saved_dbuf, DIRSIZ);
		u.u_dirp = interp_path;
		ip_interp = namei(schar, 0);
		bcopy((caddr_t)saved_dbuf, (caddr_t)u.u_dbuf, DIRSIZ);
		if (ip_interp == NULL) {
			if (u.u_error == 0)
				u.u_error = ENOEXEC;
			return(0);
		}
		u.u_base = (caddr_t)&interp_ehdr;
		u.u_count = sizeof(interp_ehdr);
		u.u_offset = 0;
		u.u_segflg = 1;
		readi(ip_interp);
		u.u_segflg = 0;
		if (u.u_error || u.u_count != 0 ||
		    interp_ehdr.e_ident[0] != 0x7f || interp_ehdr.e_ident[1] != 'E' ||
		    interp_ehdr.e_ident[2] != 'L' || interp_ehdr.e_ident[3] != 'F' ||
		    interp_ehdr.e_type != K_ET_EXEC || interp_ehdr.e_machine != K_EM_386 ||
		    interp_ehdr.e_phnum == 0 || interp_ehdr.e_phnum > K_MAX_PHDRS ||
		    interp_ehdr.e_phentsize != sizeof(struct k_elf32_phdr)) {
			iput(ip_interp);
			u.u_error = ENOEXEC;
			return(0);
		}
		u.u_base = (caddr_t)interp_phdrs;
		u.u_count = (unsigned int)interp_ehdr.e_phnum * sizeof(struct k_elf32_phdr);
		u.u_offset = interp_ehdr.e_phoff;
		u.u_segflg = 1;
		readi(ip_interp);
		u.u_segflg = 0;
		if (u.u_error || u.u_count != 0) {
			iput(ip_interp);
			u.u_error = ENOEXEC;
			return(0);
		}
		for (k = 0; k < interp_ehdr.e_phnum; k++) {
			if (interp_phdrs[k].p_type == K_PT_LOAD && interp_phdrs[k].p_memsz > 0) {
				if (interp_phdrs[k].p_filesz > interp_phdrs[k].p_memsz ||
				    (unsigned long)interp_phdrs[k].p_offset +
				    interp_phdrs[k].p_filesz >
				    (unsigned long)ip_interp->i_size) {
					iput(ip_interp);
					u.u_error = ENOEXEC;
					return(0);
				}
				if (interp_phdrs[k].p_vaddr < interp_min)
					interp_min = interp_phdrs[k].p_vaddr;
				if (interp_phdrs[k].p_vaddr + interp_phdrs[k].p_memsz > interp_max)
					interp_max = interp_phdrs[k].p_vaddr + interp_phdrs[k].p_memsz;
			}
		}
		if (interp_min < K_RTLD_ADDR + PGSZ || interp_max <= interp_min) {
			iput(ip_interp);
			u.u_error = ENOEXEC;
			return(0);
		}
		interp_npages = (interp_max - (K_RTLD_ADDR + PGSZ) + PGSZ - 1U) / PGSZ;
	}

	ds = btoc(max_end);
	ss = SSIZE + btoc(nargc);
	if (estabur(0, ds, ss, 0, RO)) {
		if (ip_interp != NULL)
			iput(ip_interp);
		return(0);
	}

	u.u_prof.pr_scale = 0;
	mmap_free_all();
	xfree();
	i = USIZE + ds + ss;
	expand(i);
	while (--i >= USIZE)
		clearseg(u.u_procp->p_addr + i);

	estabur((unsigned)0, ds, (unsigned)0, 0, RO);
	for (k = 0; k < ehdr.e_phnum; k++) {
		if (phdrs[k].p_type != K_PT_LOAD || phdrs[k].p_filesz == 0)
			continue;
		u.u_base = (caddr_t)phdrs[k].p_vaddr;
		u.u_offset = phdrs[k].p_offset;
		u.u_count = phdrs[k].p_filesz;
		u.u_segflg = 0;
		readi(ip);
		if (u.u_error)
			break;
	}

	if ((u.u_procp->p_flag & STRC) == 0) {
		if (ip->i_mode & ISUID)
			if (u.u_uid != 0) {
				u.u_uid = ip->i_uid;
				u.u_procp->p_uid = ip->i_uid;
			}
		if (ip->i_mode & ISGID)
			u.u_gid = ip->i_gid;
	} else {
		psignal(u.u_procp, SIGTRC);
	}

	u.u_exdata.ux_entloc = ehdr.e_entry;
	if (has_interp && ip_interp != NULL) {
		unsigned int total_pages = 1U + interp_npages;
		struct k_rtld_info rinfo;
		unsigned int j;

		rtld_paddr = (unsigned int)malloc(coremap, (int)total_pages);
		if (rtld_paddr != 0) {
			for (j = 0; j < total_pages; j++)
				clearseg((int)(rtld_paddr + j));
			u.u_mmaps[0].vpage = (unsigned short)K_RTLD_PAGE;
			u.u_mmaps[0].npages = (unsigned short)total_pages;
			u.u_mmaps[0].prot = 7;
			u.u_mmaps[0].flags = 0x22;
			u.u_mmaps[0].paddr = rtld_paddr;
			sureg();
			rinfo.magic = K_RTLD_MAGIC;
			rinfo.entry = ehdr.e_entry;
			rinfo.phdr = (phdr_vaddr != 0) ? phdr_vaddr :
			    (K_RTLD_ADDR + (unsigned int)sizeof(rinfo));
			rinfo.phnum = ehdr.e_phnum;
			copyout((caddr_t)&rinfo, (caddr_t)K_RTLD_ADDR, sizeof(rinfo));
			if (phdr_vaddr == 0) {
				copyout((caddr_t)phdrs,
				    (caddr_t)(K_RTLD_ADDR + (unsigned int)sizeof(rinfo)),
				    (unsigned int)ehdr.e_phnum * sizeof(struct k_elf32_phdr));
			}
			for (k = 0; k < interp_ehdr.e_phnum; k++) {
				if (interp_phdrs[k].p_type != K_PT_LOAD ||
				    interp_phdrs[k].p_filesz == 0)
					continue;
				u.u_base = (caddr_t)interp_phdrs[k].p_vaddr;
				u.u_offset = interp_phdrs[k].p_offset;
				u.u_count = interp_phdrs[k].p_filesz;
				u.u_segflg = 0;
				readi(ip_interp);
			}
			u.u_exdata.ux_entloc = interp_ehdr.e_entry;
		}
		iput(ip_interp);
	}
	u.u_tsize = 0;
	u.u_dsize = ds;
	u.u_ssize = ss;
	estabur(0, ds, ss, 0, RO);
	return(0);
}

/*
 * Clear registers on exec
 */
static void setregs(void)
{
	register int *rp;
	register char *cp;
	register int i;

	for(rp = &u.u_signal[0]; rp < &u.u_signal[NSIG]; rp++)
		if(*rp != 1)
			*rp = 0;
	for(cp = &regloc[0]; cp < &regloc[7];)
		u.u_ar0[*cp++] = 0;
	u.u_ar0[EIP] = u.u_exdata.ux_entloc;
	for(i=0; i<NOFILE; i++) {
		if (u.u_pofile[i]&EXCLOSE) {
			closef(u.u_ofile[i]);
			u.u_ofile[i] = NULL;
			u.u_pofile[i] &= ~EXCLOSE;
		}
	}
	/*
	 * Remember file name for accounting.
	 */
	u.u_acflag &= ~AFORK;
	u.u_thread_slice = 0;
	u.u_thread_ticks = 0;
	bcopy((caddr_t)u.u_dbuf, (caddr_t)u.u_comm, DIRSIZ);
	bcopy((caddr_t)u.u_dbuf, (caddr_t)u.u_procp->p_comm, DIRSIZ);
}

/*
 * exit system call:
 * pass back caller's arg
 */
void rexit(void)
{
	register struct a {
		int	rval;
	} *uap;

	uap = (struct a *)u.u_ap;
	exit((uap->rval & 0377) << 8);
}

/*
 * Release resources.
 * Save u. area for parent to look at.
 * Enter zombie state.
 * Wake up parent and init processes,
 * and dispose of children.
 */
void exit(int rv)
{
	register int i;
	register struct proc *p, *q;
	register struct file *f;

	p = u.u_procp;
	p->p_flag &= ~(STRC|SULOCK);
	p->p_clktim = 0;
	posix_release_proc(p->p_pid);
	for(i=0; i<NSIG; i++)
		u.u_signal[i] = 1;
	for(i=0; i<NOFILE; i++) {
		f = u.u_ofile[i];
		u.u_ofile[i] = NULL;
		closef(f);
	}
	plock(u.u_cdir);
	iput(u.u_cdir);
	if (u.u_rdir) {
		plock(u.u_rdir);
		iput(u.u_rdir);
	}
	mmap_free_all();
	xfree();
	acct();
	mfree(coremap, p->p_size, p->p_addr);
	p->p_stat = SZOMB;
	((struct xproc *)p)->xp_xstat = rv;
	((struct xproc *)p)->xp_utime = u.u_cutime + u.u_utime;
	((struct xproc *)p)->xp_stime = u.u_cstime + u.u_stime;
	for(q = &proc[0]; q < &proc[NPROC]; q++)
		if(q->p_ppid == p->p_pid) {
			wakeup((caddr_t)&proc[1]);
			q->p_ppid = 1;
			if (q->p_stat==SSTOP)
				setrun(q);
		}
	for(q = &proc[0]; q < &proc[NPROC]; q++)
		if(p->p_ppid == q->p_pid) {
			wakeup((caddr_t)q);
			swtch();
			/* no return */
		}
	swtch();
}

/*
 * Wait system call.
 * Search for a terminated (zombie) child,
 * finally lay it to rest, and collect its status.
 * Look also for stopped (traced) children,
 * and pass back status from them.
 */
void wait(void)
{
	register int f;
	register struct proc *p;

	f = 0;

loop:
	for(p = &proc[0]; p < &proc[NPROC]; p++)
	if(p->p_ppid == u.u_procp->p_pid) {
		f++;
		if(p->p_stat == SZOMB) {
			u.u_r.r_val1 = p->p_pid;
			u.u_r.r_val2 = ((struct xproc *)p)->xp_xstat;
			u.u_cutime += ((struct xproc *)p)->xp_utime;
			u.u_cstime += ((struct xproc *)p)->xp_stime;
			p->p_pid = 0;
			p->p_ppid = 0;
			p->p_pgrp = 0;
			p->p_sess = 0;
			p->p_sig = 0;
			p->p_flag = 0;
			p->p_wchan = 0;
			p->p_stat = NULL;
			return;
		}
		if(p->p_stat == SSTOP) {
			if((p->p_flag&SWTED) == 0) {
				p->p_flag |= SWTED;
				u.u_r.r_val1 = p->p_pid;
				u.u_r.r_val2 = (fsig(p)<<8) | 0177;
				return;
			}
			continue;
		}
	}
	if(f) {
		sleep((caddr_t)u.u_procp, PWAIT);
		goto loop;
	}
	u.u_error = ECHILD;
}

/*
 * ReUnix: POSIX waitpid with pid selection, process-group selection and the
 * WNOHANG option. Status is returned in r_val2 like the historical wait().
 */
void sys_waitpid(void)
{
	struct a {
		int pid;
		int *status;
		int options;
	} *uap;
	register struct proc *p;
	int f;
	int pid;
	int options;

	uap = (struct a *)u.u_ap;
	pid = uap->pid;
	options = uap->options;
	(void)uap->status;

loop:
	f = 0;
	for(p = &proc[0]; p < &proc[NPROC]; p++) {
		if (p->p_ppid != u.u_procp->p_pid)
			continue;
		if (pid > 0) {
			if (p->p_pid != pid)
				continue;
		} else if (pid == 0) {
			if (p->p_pgrp != u.u_procp->p_pgrp)
				continue;
		} else if (pid < -1) {
			if (p->p_pgrp != -pid)
				continue;
		}
		f++;
		if (p->p_stat == SZOMB) {
			u.u_r.r_val1 = p->p_pid;
			u.u_r.r_val2 = ((struct xproc *)p)->xp_xstat;
			u.u_cutime += ((struct xproc *)p)->xp_utime;
			u.u_cstime += ((struct xproc *)p)->xp_stime;
			p->p_pid = 0;
			p->p_ppid = 0;
			p->p_pgrp = 0;
			p->p_sess = 0;
			p->p_sig = 0;
			p->p_flag = 0;
			p->p_wchan = 0;
			p->p_stat = NULL;
			return;
		}
		if (p->p_stat == SSTOP && (p->p_flag & SWTED) == 0) {
			p->p_flag |= SWTED;
			u.u_r.r_val1 = p->p_pid;
			u.u_r.r_val2 = (fsig(p) << 8) | 0177;
			return;
		}
	}
	if (f == 0) {
		u.u_error = ECHILD;
		return;
	}
	if (options & 1) {
		u.u_r.r_val1 = 0;
		return;
	}
	sleep((caddr_t)u.u_procp, PWAIT);
	goto loop;
}

/*
 * fork system call.
 */
void fork(void)
{
	register struct proc *p1, *p2;
	register int a;

	/*
	 * Make sure there's enough swap space for max
	 * core image, thus reducing chances of running out
	 */
	if ((a = malloc(swapmap, ctod(MAXMEM))) == 0) {
		u.u_error = ENOMEM;
		goto out;
	}
	mfree(swapmap, ctod(MAXMEM), a);
	a = 0;
	p2 = NULL;
	for(p1 = &proc[0]; p1 < &proc[NPROC]; p1++) {
		if (p1->p_stat==NULL && p2==NULL)
			p2 = p1;
		else {
			if (p1->p_uid==u.u_uid && p1->p_stat!=NULL)
				a++;
		}
	}
	/*
	 * Disallow if
	 *  No processes at all;
	 *  not su and too many procs owned; or
	 *  not su and would take last slot.
	 */
	if (p2==NULL || (u.u_uid!=0 && (p2==&proc[NPROC-1] || a>MAXUPRC))) {
		u.u_error = EAGAIN;
		goto out;
	}
	/* ReUnix: enforce the per-process RLIMIT_NPROC when set (0 = historical). */
	if (u.u_rlim_nproc != 0 && a >= (int)u.u_rlim_nproc) {
		u.u_error = EAGAIN;
		goto out;
	}
	p1 = u.u_procp;
	if(newproc()) {
		u.u_r.r_val1 = p1->p_pid;
		u.u_start = time;
		u.u_cstime = 0;
		u.u_stime = 0;
		u.u_cutime = 0;
		u.u_utime = 0;
		u.u_acflag = AFORK;
		mmap_fork_dup();
		return;
	}
	u.u_r.r_val1 = p2->p_pid;

out:
	u.u_ar0[EIP] += 2;
}

/*
 * break system call.
 *  -- bad planning: "break" is a dirty word in C.
 */
void sbreak(void)
{
	struct a {
		char	*nsiz;
	};
	register int a, n, d;
	int i;

	/*
	 * set n to new data size
	 * set d to new-old
	 * set n to new total size
	 */

	n = btoc((int)((struct a *)u.u_ap)->nsiz);
	if(!u.u_sep)
		n -= u.u_tsize;
	if(n < 0)
		n = 0;
	d = n - u.u_dsize;
	n += USIZE+u.u_ssize;
	if(estabur(u.u_tsize, u.u_dsize+d, u.u_ssize, u.u_sep, RO))
		return;
	u.u_dsize += d;
	if(d > 0)
		goto bigger;
	a = u.u_procp->p_addr + n - u.u_ssize;
	i = n;
	n = u.u_ssize;
	while(n--) {
		copyseg(a-d, a);
		a++;
	}
	expand(i);
	return;

bigger:
	expand(n);
	a = u.u_procp->p_addr + n;
	n = u.u_ssize;
	while(n--) {
		a--;
		copyseg(a-d, a);
	}
	while(d--)
		clearseg(--a);
}
