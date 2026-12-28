/* ReUnix project code; not part of original Research Unix V7.
 * Central C11 forward declarations for the modernized V7/x86 kernel. */

#ifndef REUNIX_KERNEL_KPROTO_H
#define REUNIX_KERNEL_KPROTO_H

struct buf;
struct inode;
struct file;
struct proc;
struct tty;
struct map;
struct filsys;
struct stat;
struct text;
struct clist;
struct chan;
struct trap;

/* mch.S assembly primitives */
int spl0(void);
int spl1(void);
int spl4(void);
int spl5(void);
int spl6(void);
int spl7(void);
int splx(int old_ipl);
void savfp(void *fp_state);
void restfp(void *fp_state);
void stst(void *cw);
void addupc(caddr_t pc, void *prof, int ticks);
int fubyte(caddr_t addr);
int fuword(caddr_t addr);
int subyte(caddr_t addr, int val);
int suword(caddr_t addr, int val);
int copyin(caddr_t uaddr, caddr_t kaddr, int count);
int copyout(caddr_t kaddr, caddr_t uaddr, int count);
void idle(void);
void halt(void);
int save(label_t env);
void resume(int p_addr, label_t env);
void bcopy(caddr_t from, caddr_t to, int count);
void bzero(caddr_t addr, int count);
int inb(int port);
void outb(int port, int val);
int inw(int port);
void outw(int port, int val);
unsigned inl(int port);
void outl(int port, unsigned val);
void insw(int port, caddr_t addr, int count);
void outsw(int port, caddr_t addr, int count);
unsigned ld_cr0(void);
unsigned ld_cr2(void);
unsigned ld_cr3(void);
void invd(void);
void cli(void);
void sti(void);

/* utab.c */
void sureg(void);
int estabur(unsigned nt, unsigned nd, unsigned ns, int sep, int xrw);
void clearseg(int addr);
void copyseg(int src, int dst);
unsigned physaddr(unsigned addr);

/* machdep.c */
void startup(void);
void clkstart(void);
void sendsig(caddr_t p, int signo, int arg);
void readrtc(void);
int getrtc(int addr);
int inrtc(int addr);

/* main.c */
int main(void);
void iinit(void);
void binit(void);

/* prf.c */
void printf(const char *fmt, ...);
void printn(unsigned long n, int b);
void panic(const char *s);
void prdev(const char *str, dev_t dev);
void deverror(struct buf *bp, int o1, int o2);

/* slp.c */
void sleep(caddr_t chan, int pri);
void wakeup(caddr_t chan);
void setrun(struct proc *p);
int setpri(struct proc *pp);
void swtch(void);
int newproc(void);
void expand(int newsize);
void sched(void);
void qswtch(void);

/* sig.c */
void signal(int tp, int sig);
void psignal(struct proc *p, int sig);
int issig(void);
void stop(void);
void psig(void);
int core(void);
int grow(unsigned sp);
int fsig(struct proc *p);
void ptrace(void);
int procxmt(void);

/* clock.c */
void clock(struct trap tr);
void timeout(void (*fun)(caddr_t), caddr_t arg, int tim);

/* malloc.c */
int malloc(struct map *mp, int size);
void mfree(struct map *mp, int size, int aa);

/* text.c */
void xswap(struct proc *p, int ff, int os);
void xfree(void);
void xalloc(struct inode *ip);
void xlock(struct text *xp);
void xunlock(struct text *xp);
void xccdec(struct text *xp);
void xumount(int dev);
void xrele(struct inode *ip);

/* alloc.c */
struct buf *alloc(dev_t dev);
void free(dev_t dev, daddr_t bno);
int badblock(struct filsys *fp, daddr_t bn, dev_t dev);
struct inode *ialloc(dev_t dev);
void ifree(dev_t dev, ino_t ino);
struct filsys *getfs(dev_t dev);
void update(void);

/* bio.c */
struct buf *bread(dev_t dev, daddr_t blkno);
struct buf *breada(dev_t dev, daddr_t blkno, daddr_t rablkno);
void bwrite(struct buf *bp);
void bdwrite(struct buf *bp);
void bawrite(struct buf *bp);
void brelse(struct buf *bp);
struct buf *getblk(dev_t dev, daddr_t blkno);
struct buf *geteblk(void);
void iowait(struct buf *bp);
void notavail(struct buf *bp);
void iodone(struct buf *bp);
void clrbuf(struct buf *bp);
void bflush(dev_t dev);
void physio(int (*strat)(struct buf *), struct buf *bp, dev_t dev, int rw);
void geterror(struct buf *bp);
void swap(int blkno, int coreaddr, int count, int rdflg);

/* dsort.c */
void disksort(struct buf *dp, struct buf *bp);

/* fio.c */
struct file *getf(int f);
void closef(struct file *fp);
void closei(struct inode *ip, int rw);
void openi(struct inode *ip, int rw);
int access(struct inode *ip, int mode);
struct inode *owner(void);
int suser(void);
int ufalloc(void);
struct file *falloc(void);

/* iget.c */
struct inode *iget(dev_t dev, ino_t ino);
void iput(struct inode *ip);
void iupdat(struct inode *ip, time_t *ta, time_t *tm);
void itrunc(struct inode *ip);
struct inode *maknode(int mode);
void wdir(struct inode *ip);

/* nami.c */
struct inode *namei(int (*func)(void), int flag);
int uchar(void);
int schar(void);

/* rdwri.c */
void readi(struct inode *ip);
void writei(struct inode *ip);
int max(unsigned a, unsigned b);
int min(unsigned a, unsigned b);
void iomove(caddr_t cp, int n, int flag);

/* subr.c */
daddr_t bmap(struct inode *ip, daddr_t bn, int rwflg);
int passc(int c);
int cpass(void);
int nodev(void);
int nulldev(void);
void bcopy_old(caddr_t from, caddr_t to, int count);

/* pipe.c */
void readp(struct file *fp);
void writep(struct file *fp);
void plock(struct inode *ip);
void prele(struct inode *ip);

/* sys1.c / sys2.c / sys3.c / sys4.c */
void exece(void);
void acct(void);
void exit(int rv);
void stat1(struct inode *ip, struct stat *ub, off_t pipeadj);
void rdwr(int mode);
void open1(struct inode *ip, int mode, int trf);
dev_t getmdev(void);

/* tty.c / prim.c */
void ttychars(struct tty *tp);
void wflushtty(struct tty *tp);
void flushtty(struct tty *tp);
int canon(struct tty *tp);
int ttyinput(int c, struct tty *tp);
void ttyoutput(int c, struct tty *tp);
int ttstart(struct tty *tp);
void ttrstrt(caddr_t tp);
int ttread(struct tty *tp);
caddr_t ttwrite(struct tty *tp);
int ttyopen(dev_t dev, struct tty *tp);
void ttyclose(struct tty *tp);
int ttioccomm(int com, struct tty *tp, caddr_t addr, dev_t dev);
int getc(struct clist *p);
int putc(int c, struct clist *p);
int b_to_q(char *cp, int cc, struct clist *q);
void sdata(struct chan *cp);
void scontrol(struct chan *chan, int s, int c);
void cinit(void);

/* dev drivers */
void putchar(int c);
void scputchar(int c);
void scrint(void);
void stray(int irq);
void srintr(int irq);
void fdintr(void);
void hdintr(void);
void cdintr(void);

/* ReUnix kernel security helpers (os/kernel/sys/sys4.c) */
void reunix_protect_init(void);
struct inode;
int reunix_inode_protected(struct inode *ip);

/* ReUnix hardware drivers (os/kernel/reunix/) */
int fbopen(dev_t dev, int flag);
int fbclose(dev_t dev, int flag);
int fbread(dev_t dev);
int fbwrite(dev_t dev);
int fbioctl(dev_t dev, int cmd, caddr_t addr, int flag);

int mouseopen(dev_t dev, int flag);
int mouseclose(dev_t dev, int flag);
int mouseread(dev_t dev);
void mouseintr(int dev);

int kbdopen(dev_t dev, int flag);
int kbdclose(dev_t dev, int flag);
int kbdread(dev_t dev);
int kbdioctl(dev_t dev, int cmd, caddr_t addr, int flag);
int reunix_kbd_is_active(void);
void reunix_kbd_push(int scancode, int ascii, int pressed, int modifiers);

/* ReUnix SVR4 virtual memory syscalls (os/kernel/sys/sys_mmap.c) */
void sys_mmap(void);
void sys_munmap(void);
void sys_mprotect(void);
void mmap_free_all(void);
void mmap_fork_dup(void);
void sys_futex(void);

/* ReUnix AF_UNIX socket IPC syscalls (os/kernel/sys/sys_socket.c) */
void sys_socketcall(void);
void sock_read(struct file *fp);
void sock_write(struct file *fp);
void sock_close(int sidx);
int sock_poll_ready(struct file *fp, short events);

/* ReUnix boot-time integrity verification (os/kernel/reunix/integrity.c) */
int reunix_integrity_verify(void);

/* ReUnix supplementary group membership (os/kernel/reunix/sys_groups.c) */
int groupmember(short gid);
void sys_setgroups(void);
void sys_getgroups(void);

/* ReUnix poll() I/O multiplexing syscall (os/kernel/sys/sys_poll.c) */
void sys_poll(void);

/* ReUnix POSIX compatibility syscalls (os/kernel/reunix/posix_ext.c) */
void sys_getpgrp(void);
void sys_setpgid(void);
void sys_setsid(void);
void sys_sigprocmask(void);
void sys_fcntl(void);
void sys_symlink(void);
void sys_readlink(void);
void sys_lstat(void);
void sys_ipccall(void);
void sys_thrtick(void);
void sys_rtcall(void);
void posix_rt_tick(void);
void posix_rt_release_proc(int pid);
void posix_release_proc(int pid);
int mmap_attach_phys(unsigned int paddr, unsigned int npages, int prot);
int mmap_detach_phys(unsigned int addr);
extern int namei_nofollow;

/* ReUnix PTY driver (os/kernel/reunix/pty.c) */
int ptyopen(dev_t dev, int flag);
int ptyclose(dev_t dev, int flag);
int ptyread(dev_t dev);
int ptywrite(dev_t dev);
int ptyioctl(dev_t dev, int cmd, caddr_t addr, int flag);
int pty_poll_ready(dev_t dev, short events);

#endif
