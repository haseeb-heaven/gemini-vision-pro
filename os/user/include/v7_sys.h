/* ReUnix project code; not part of original Research Unix V7. */

#ifndef REUNIX_USER_V7_SYS_H
#define REUNIX_USER_V7_SYS_H

#include <stddef.h>
#include <stdint.h>

#define V7_O_RDONLY 0
#define V7_O_WRONLY 1
#define V7_O_RDWR 2

#define V7_S_IFMT 0170000U
#define V7_S_IFDIR 0040000U
#define V7_S_IFCHR 0020000U
#define V7_S_IFBLK 0060000U
#define V7_S_IFREG 0100000U
#define V7_S_IFIFO 0010000U
#define V7_S_IFLNK 0120000U

/* Exact layout of V7/x86 kernel struct stat (kernel/h/stat.h). */
struct v7_stat {
    int16_t st_dev;
    uint16_t st_ino;
    uint16_t st_mode;
    int16_t st_nlink;
    int16_t st_uid;
    int16_t st_gid;
    int16_t st_rdev;
    int32_t st_size;
    int32_t st_atime;
    int32_t st_mtime;
    int32_t st_ctime;
};

/* Exact 16-byte V7 directory entry (kernel/h/dir.h). */
struct v7_direct {
    uint16_t d_ino;
    char d_name[14];
};

extern int v7_errno;
extern char **environ;

void v7_exit(int status) __attribute__((noreturn));
int v7_fork(void);
int v7_read(int fd, void *buffer, size_t count);
int v7_getdents(int fd, void *buffer, int count);
int v7_write(int fd, const void *buffer, size_t count);
int v7_open(const char *path, int mode);
int v7_close(int fd);
int v7_wait(int *status);
int v7_waitpid(int pid, int *status, int options);
int v7_waitsys(int idtype, int id, void *info, int options);
int v7_creat(const char *path, int mode);
int v7_link(const char *oldpath, const char *newpath);
int v7_unlink(const char *path);
int v7_chdir(const char *path);
int32_t v7_time(int32_t *tloc);
int v7_mknod(const char *path, int mode, int dev);
int v7_mkdir(const char *path, int mode);
int v7_rmdir(const char *path);
int v7_chmod(const char *path, int mode);
int v7_chown(const char *path, int uid, int gid);
int v7_brk(void *addr);
void *v7_sbrk(int32_t increment);
int v7_stat(const char *path, struct v7_stat *st);
int32_t v7_lseek(int fd, int32_t offset, int whence);
int v7_getpid(void);
int v7_setuid(int uid);
int v7_setgid(int gid);
int v7_setgroups(int size, const int *list);
int v7_getgroups(int size, int *list);
int v7_getuid(void);
int v7_getgid(void);
int v7_fstat(int fd, struct v7_stat *st);
int v7_kill(int pid, int sig);
int v7_dup(int fd);
int v7_mount(const char *special, const char *directory, int readonly);
int v7_umount(const char *special);
int v7_chroot(const char *path);
int v7_pipe(int fds[2]);
int v7_ioctl(int fd, int request, void *arg);
int v7_execve(const char *path, char *const argv[], char *const envp[]);
int v7_setprio(int pid, int nice_value);
int v7_dup2(int oldfd, int newfd);
int v7_signal(int sig, int handler);
int v7_getpgrp(void);
int v7_setpgid(int pid, int pgid);
int v7_setsid(void);
int v7_sigprocmask(int how, unsigned int *set, unsigned int *oldset);
int v7_fcntl(int fd, int cmd, int arg);
int v7_symlink(const char *target, const char *linkname);
int v7_readlink(const char *path, char *buf, int bufsiz);
int v7_lstat(const char *path, struct v7_stat *st);
int v7_stime(int32_t t);
int v7_alarm(int delta);
int v7_pause(void);
int v7_utime(const char *path, const int32_t *times);
int v7_sync(void);
int v7_w5sys(void *req);
int v7_umask(int mask);

struct v7_ipc_req {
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

int v7_ipccall(struct v7_ipc_req *req);

#define V7_PROT_NONE   0
#define V7_PROT_READ   1
#define V7_PROT_WRITE  2
#define V7_PROT_EXEC   4

#define V7_MAP_SHARED  0x01
#define V7_MAP_PRIVATE 0x02
#define V7_MAP_FIXED   0x10
#define V7_MAP_ANON    0x20

struct v7_mmap_req {
    uint32_t addr;
    uint32_t len;
    int32_t  prot;
    int32_t  flags;
    int32_t  fd;
    int32_t  offset;
};

uint32_t v7_mmap_raw(const struct v7_mmap_req *req);
int v7_munmap(uint32_t addr, uint32_t len);
int v7_mprotect(uint32_t addr, uint32_t len, int32_t prot);

#define V7_AF_UNIX           1
#define V7_AF_INET           2
#define V7_SOCK_STREAM       1
#define V7_SOCK_DGRAM        2
#define V7_SOCK_RAW          3
#define V7_SOCKOP_SOCKET      1
#define V7_SOCKOP_BIND        2
#define V7_SOCKOP_LISTEN      3
#define V7_SOCKOP_ACCEPT      4
#define V7_SOCKOP_CONNECT     5
#define V7_SOCKOP_SOCKETPAIR  6
#define V7_SOCKOP_SHUTDOWN    7
#define V7_SOCKOP_SEND        8
#define V7_SOCKOP_RECV        9
#define V7_SOCKOP_NONBLOCK    17
#define V7_SOCKOP_SENDTO      10
#define V7_SOCKOP_RECVFROM    11
#define V7_SOCKOP_GETPEERCRED 12
#define V7_SOCKOP_NETCONF     13
#define V7_SOCKOP_NETSTATS    14
#define V7_SOCKOP_NETARP      15
#define V7_SOCKOP_NETROUTE    16
#define V7_SOCKOP_GETSOCKNAME 18
#define V7_SOCKOP_GETPEERNAME 19
#define V7_SOCKOP_SNDTIMEO    20

struct v7_netconf {
    uint8_t ip[4];
    uint8_t mask[4];
    uint8_t gw[4];
    uint8_t mac[8];
    int32_t up;
};

struct v7_netstats {
    uint32_t rx_frames;
    uint32_t tx_frames;
    uint32_t rx_drop;
    uint32_t arp_req_tx;
    uint32_t arp_rep_tx;
    uint32_t ip_rx;
    uint32_t ip_tx;
    uint32_t ip_drop;
    uint32_t icmp_tx;
    uint32_t udp_tx;
    uint32_t udp_rx;
    uint32_t tcp_tx;
    uint32_t tcp_rx;
    uint32_t tcp_retrans;
};

struct v7_arpentry {
    uint8_t ip[4];
    uint8_t mac[8];
    int32_t valid;
};

struct v7_routeentry {
    uint8_t dst[4];
    uint8_t mask[4];
    uint8_t gw[4];
    int32_t valid;
};

#define V7_SHUT_RD   0
#define V7_SHUT_WR   1
#define V7_SHUT_RDWR 2

struct v7_ucred {
    int32_t pid;
    int32_t uid;
    int32_t gid;
};

struct v7_sock_req {
    int32_t op;
    int32_t a0;
    int32_t a1;
    int32_t a2;
    int32_t *out_fds;
    void *buf;
    char path[64];
};

int v7_socketcall(const struct v7_sock_req *req);
int reunix_dns_query(const char *name, int qtype, unsigned char *answer, int answer_length);
int reunix_dns_resolve(const char *name, unsigned int *addr_be);
int v7_getmsg(int fd, void *ctl, void *data, int *flags);
int v7_putmsg(int fd, const void *ctl, const void *data, int flags);

#define V7_POLLIN   0x0001
#define V7_POLLOUT  0x0004
#define V7_POLLERR  0x0008
#define V7_POLLHUP  0x0010
#define V7_POLLNVAL 0x0020

struct v7_pollfd {
    int32_t fd;
    int16_t events;
    int16_t revents;
};

int v7_poll(struct v7_pollfd *fds, uint32_t nfds, int32_t timeout_ms);

int v7_times(void *tms);

#define V7_TIOCGWINSZ 0x5413
#define V7_TIOCSWINSZ 0x5414

struct v7_winsize {
    uint16_t ws_row;
    uint16_t ws_col;
    uint16_t ws_xpixel;
    uint16_t ws_ypixel;
};

#define V7_FUTEX_WAIT 0
#define V7_FUTEX_WAKE 1

int v7_futex(uint32_t *uaddr, int32_t op, uint32_t val);
int v7_thrtick(int ticks);

#define V7_RT_CLOCK_GETTIME    1
#define V7_RT_CLOCK_SETTIME    2
#define V7_RT_CLOCK_GETRES     3
#define V7_RT_NANOSLEEP        4
#define V7_RT_TIMER_CREATE     5
#define V7_RT_TIMER_SETTIME    6
#define V7_RT_TIMER_GETTIME    7
#define V7_RT_TIMER_DELETE     8
#define V7_RT_TIMER_GETOVERRUN 9

int v7_rtcall(int op, int a0, int a1, int a2, int a3, int a4);

#endif
