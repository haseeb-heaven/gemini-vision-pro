/* ReUnix project code; not part of original Research Unix V7.
 * Guest-side kernel reliability and fault probes for issue #577.
 * Run inside ReUnix by tests/kernel/run-qemu-reliability-test.sh.
 *
 * Modes: syscalls, process, memory, filesys, corrupt, all
 */

#include <stdio.h>
#include <string.h>
#include <stdint.h>

#include <v7_sys.h>

#define R_EPERM 1
#define R_ENOENT 2
#define R_ESRCH 3
#define R_EIO 5
#define R_SIGUSR1 16
#define R_SIGTERM 15
#define R_TIOCGETP 0x7408
#define R_TIOCSETP 0x7409
#define R_TIOCFLUSH 0x7410
#define R_TIOCGPGRP 0x7413
#define R_TIOCSPGRP 0x7414
#define R_EBADF 9
#define R_ECHILD 10
#define R_EAGAIN 11
#define R_ENOMEM 12
#define R_EACCES 13
#define R_EFAULT 14
#define R_EBUSY 16
#define R_EEXIST 17
#define R_ENOTDIR 20
#define R_EISDIR 21
#define R_EINVAL 22
#define R_EMFILE 24
#define R_ENOSPC 28
#define R_ESPIPE 29

#define PGSZ 4096U
#define BAD_PTR ((uintptr_t)0xf0000000U)

extern int raw_sys0(int num);
extern int raw_sys3(int a0, int a1, int a2, int num);
extern int raw_sys4(int a0, int a1, int a2, int a3, int num);

static int failures;

static void pass(const char *label)
{
    printf("PASS %s\n", label);
}

static void fail(const char *label, int rc, int err)
{
    printf("FAIL %s rc=%d errno=%d\n", label, rc, err);
    failures++;
}

static void expect_err(const char *label, int rc, int want)
{
    if (rc == -1 && v7_errno == want) {
        pass(label);
    } else {
        fail(label, rc, v7_errno);
    }
}

static void expect_eq(const char *label, int got, int want)
{
    if (got == want) {
        pass(label);
    } else {
        printf("FAIL %s got=%d want=%d\n", label, got, want);
        failures++;
    }
}

static int write_full(int fd, const void *buffer, int count)
{
    const char *cursor = (const char *)buffer;
    int written = 0;

    while (written < count) {
        int rc = v7_write(fd, cursor + written, (size_t)(count - written));
        if (rc <= 0)
            return written > 0 ? written : -1;
        written += rc;
    }
    return written;
}

static int read_full(int fd, void *buffer, int count)
{
    char *cursor = (char *)buffer;
    int total = 0;

    while (total < count) {
        int rc = v7_read(fd, cursor + total, (size_t)(count - total));
        if (rc <= 0)
            break;
        total += rc;
    }
    return total;
}

static uint32_t map_anon_pages(unsigned int pages, int prot, int flags)
{
    struct v7_mmap_req req;

    req.addr = 0;
    req.len = pages * PGSZ;
    req.prot = prot;
    req.flags = flags | V7_MAP_ANON;
    req.fd = -1;
    req.offset = 0;
    return v7_mmap_raw(&req);
}

static void expect_mmap_err(const char *label, uint32_t addr, int want)
{
    if (addr == 0xffffffffU && v7_errno == want) {
        pass(label);
    } else {
        printf("FAIL %s addr=0x%x errno=%d\n", label, (unsigned)addr, v7_errno);
        failures++;
    }
}

/* ------------------------------------------------------------------ */
/* Syscall argument and number fuzzing at the kernel boundary.        */
/* ------------------------------------------------------------------ */

static void test_invalid_syscall_numbers(void)
{
    int num;
    int bad = 0;

    for (num = 79; num < 128; num++) {
        int pid = v7_fork();
        int status = 0;
        int waited;

        if (pid == 0) {
            int rc = raw_sys4(0x11111111, 0x22222222, 0x33333333, 0x44444444, num);
            v7_exit(rc == -1 ? 0 : 1);
        }
        if (pid < 0) {
            fail("fork for invalid syscall", pid, v7_errno);
            bad++;
            break;
        }
        waited = v7_wait(&status);
        if (waited != pid || ((status >> 8) & 0xff) != 0) {
            printf("FAIL invalid syscall %d wait=%d status=0x%x\n", num, waited, status);
            bad++;
        }
    }
    if (bad == 0) {
        pass("unassigned syscall numbers 79..127 return an error");
    } else {
        printf("FAIL unassigned syscall numbers bad=%d\n", bad);
        failures++;
    }
}

static void test_syscall_bad_arguments(void)
{
    struct v7_stat st;
    struct v7_mmap_req req;
    char buf[64];
    int fd;
    int fd2;
    int i;
    int opened = 0;
    int limit_fds[24];

    expect_err("open bad pointer", v7_open((const char *)BAD_PTR, V7_O_RDONLY), R_EFAULT);
    expect_err("creat bad pointer", v7_creat((const char *)BAD_PTR, 0644), R_EFAULT);
    expect_err("stat bad pointer", v7_stat((const char *)BAD_PTR, &st), R_EFAULT);
    expect_err("lstat bad pointer", v7_lstat((const char *)BAD_PTR, &st), R_EFAULT);
    expect_err("chdir bad pointer", v7_chdir((const char *)BAD_PTR), R_EFAULT);
    expect_err("unlink bad pointer", v7_unlink((const char *)BAD_PTR), R_EFAULT);
    expect_err("access bad pointer", v7_chmod((const char *)BAD_PTR, 0644), R_EFAULT);
    expect_err("link bad target", v7_link((const char *)BAD_PTR, "/tmp/rl"), R_EFAULT);
    {
        int lfd = v7_creat("/tmp/rlink_src", 0644);
        if (lfd >= 0) {
            (void)v7_close(lfd);
            expect_err("link bad newpath", v7_link("/tmp/rlink_src", (const char *)BAD_PTR), R_EFAULT);
            (void)v7_unlink("/tmp/rlink_src");
        }
    }
    if (v7_symlink("/etc/passwd", "/tmp/rlnk") == 0) {
        expect_err("readlink bad buffer", v7_readlink("/tmp/rlnk", (char *)BAD_PTR, 16), R_EFAULT);
        (void)v7_unlink("/tmp/rlnk");
    }

    expect_err("read bad fd", v7_read(99, buf, 1), R_EBADF);
    expect_err("write bad fd", v7_write(-1, buf, 1), R_EBADF);
    expect_err("close bad fd", v7_close(99), R_EBADF);
    expect_err("dup bad fd", v7_dup(99), R_EBADF);
    expect_err("lseek bad fd", v7_lseek(99, 0, 0), R_EBADF);
    expect_err("fstat bad fd", v7_fstat(99, &st), R_EBADF);

    expect_err("lseek bad whence", v7_lseek(0, 0, 7), R_EINVAL);
    expect_err("lseek negative whence", v7_lseek(0, 0, -1), R_EINVAL);
    expect_err("kill invalid signal", v7_kill(v7_getpid(), 99), R_EINVAL);
    expect_err("kill negative signal", v7_kill(v7_getpid(), -1), R_EINVAL);
    expect_err("open file trailing slash", v7_open("/etc/passwd/", V7_O_RDONLY), R_ENOTDIR);
    expect_err("open dir for write", v7_open("/tmp", V7_O_WRONLY), R_EISDIR);
    expect_err("chdir regular file", v7_chdir("/etc/passwd"), R_ENOTDIR);
    expect_err("unlink missing", v7_unlink("/tmp/re_none"), R_ENOENT);
    expect_err("break impossible size", v7_brk((void *)BAD_PTR), R_ENOMEM);

    fd = v7_creat("/tmp/re0", 0644);
    if (fd < 0) {
        fail("creat scratch file", fd, v7_errno);
    } else {
        expect_eq("write zero bytes", v7_write(fd, buf, 0), 0);
        expect_err("fstat bad result pointer", v7_fstat(fd, (struct v7_stat *)BAD_PTR), R_EFAULT);
        (void)v7_close(fd);
        fd = v7_open("/tmp/re0", V7_O_RDONLY);
        if (fd >= 0) {
            expect_eq("read zero bytes", v7_read(fd, buf, 0), 0);
            expect_err("write to read-only fd", v7_write(fd, buf, 1), R_EBADF);
            (void)v7_lseek(fd, -1, 0);
            expect_err("read at negative offset", v7_read(fd, buf, 1), R_EINVAL);
            (void)v7_close(fd);
        } else {
            fail("open scratch file", fd, v7_errno);
        }
        (void)v7_unlink("/tmp/re0");
    }

    /* 17 descriptors are free under the 20-fd table with stdin/out/err open. */
    for (i = 0; i < 24; i++) {
        fd = v7_open("/etc/passwd", V7_O_RDONLY);
        if (fd < 0)
            break;
        limit_fds[opened++] = fd;
    }
    if (opened > 0 && opened < 24 && v7_errno == R_EMFILE) {
        pass("open-file descriptor table exhaustion reports EMFILE");
    } else {
        printf("FAIL open fd exhaustion opened=%d errno=%d\n", opened, v7_errno);
        failures++;
    }
    for (i = 0; i < opened; i++)
        (void)v7_close(limit_fds[i]);
    fd2 = v7_open("/etc/passwd", V7_O_RDONLY);
    if (fd2 >= 0) {
        pass("descriptor available after close");
        (void)v7_close(fd2);
    } else {
        fail("descriptor available after close", fd2, v7_errno);
    }

    /* mmap/munmap/mprotect argument validation. */
    memset(&req, 0, sizeof(req));
    req.len = 0;
    req.prot = V7_PROT_READ;
    req.flags = V7_MAP_PRIVATE | V7_MAP_ANON;
    expect_mmap_err("mmap zero length", v7_mmap_raw(&req), R_EINVAL);
    req.len = PGSZ;
    req.prot = 8;
    expect_mmap_err("mmap bad prot", v7_mmap_raw(&req), R_EINVAL);
    req.prot = V7_PROT_READ | V7_PROT_WRITE;
    req.flags = V7_MAP_PRIVATE;
    req.fd = -1;
    expect_mmap_err("mmap file mode bad fd", v7_mmap_raw(&req), R_EBADF);
    req.flags = V7_MAP_PRIVATE | V7_MAP_ANON;
    req.len = 0x7ffffff0U;
    expect_mmap_err("mmap enormous length", v7_mmap_raw(&req), R_ENOMEM);
    req.len = PGSZ;
    req.flags = V7_MAP_PRIVATE | V7_MAP_ANON | V7_MAP_FIXED;
    req.addr = 0x1234U;
    expect_mmap_err("mmap unaligned fixed address", v7_mmap_raw(&req), R_EINVAL);
    req.addr = 0xfffff000U;
    expect_mmap_err("mmap impossible fixed address", v7_mmap_raw(&req), R_ENOMEM);
    req.addr = 0;
    req.flags = V7_MAP_PRIVATE | V7_MAP_ANON;
    req.fd = -1;
    fd = v7_open("/etc/passwd", V7_O_RDONLY);
    if (fd >= 0) {
        req.flags = V7_MAP_PRIVATE;
        req.fd = fd;
        req.offset = 123;
        expect_mmap_err("mmap unaligned file offset", v7_mmap_raw(&req), R_EINVAL);
        (void)v7_close(fd);
    }
    expect_err("munmap zero length", v7_munmap(0x40000000U, 0), R_EINVAL);
    expect_err("munmap unknown address", v7_munmap(0x50000000U, PGSZ), R_EINVAL);
    expect_err("mprotect unknown address", v7_mprotect(0x50000000U, PGSZ, V7_PROT_READ), R_EINVAL);
}

static volatile int probe_sig_seen;

static void probe_sig_handler(int sig)
{
    probe_sig_seen = sig;
}

static void test_poll_hup(void)
{
    int fds[2];
    struct v7_pollfd p;
    int rc;

    if (v7_pipe(fds) != 0) {
        fail("pipe for poll HUP", -1, v7_errno);
        return;
    }
    (void)v7_close(fds[1]);
    p.fd = fds[0];
    p.events = V7_POLLIN;
    p.revents = 0;
    rc = v7_poll(&p, 1, 0);
    if (rc == 1 && (p.revents & V7_POLLHUP) != 0)
        pass("poll reports POLLHUP after writer close");
    else {
        printf("FAIL poll HUP rc=%d revents=0x%x\n", rc, p.revents);
        failures++;
    }
    (void)v7_close(fds[0]);
}

static void test_socketpair_dgram(void)
{
    struct v7_sock_req req;
    int sv[2];
    char c = 0;
    int rc;

    memset(&req, 0, sizeof(req));
    memset(sv, -1, sizeof(sv));
    req.op = V7_SOCKOP_SOCKETPAIR;
    req.a0 = V7_AF_UNIX;
    req.a1 = V7_SOCK_DGRAM;
    req.out_fds = sv;
    rc = v7_socketcall(&req);
    if (rc != 0 || sv[0] < 0 || sv[1] < 0) {
        printf("FAIL socketpair AF_UNIX SOCK_DGRAM rc=%d errno=%d\n",
               rc, v7_errno);
        failures++;
        return;
    }
    if (v7_write(sv[0], "D", 1) == 1 &&
        v7_read(sv[1], &c, 1) == 1 && c == 'D')
        pass("AF_UNIX SOCK_DGRAM socketpair write/read");
    else {
        printf("FAIL AF_UNIX SOCK_DGRAM socketpair data errno=%d\n", v7_errno);
        failures++;
    }
    memset(&req, 0, sizeof(req));
    req.op = V7_SOCKOP_SEND;
    req.a0 = sv[0];
    req.buf = "E";
    req.a1 = 1;
    rc = v7_socketcall(&req);
    memset(&req, 0, sizeof(req));
    req.op = V7_SOCKOP_RECV;
    req.a0 = sv[1];
    req.buf = &c;
    req.a1 = 1;
    if (rc == 1 && v7_socketcall(&req) == 1 && c == 'E')
        pass("AF_UNIX SOCK_DGRAM socketpair send/recv");
    else {
        printf("FAIL AF_UNIX SOCK_DGRAM socketpair send/recv errno=%d\n",
               v7_errno);
        failures++;
    }
    (void)v7_close(sv[0]);
    (void)v7_close(sv[1]);
}

static void test_signal_handler_argument(void)
{
    int rc;

    probe_sig_seen = 0;
    rc = v7_signal(R_SIGUSR1, (int)(uintptr_t)probe_sig_handler);
    if (rc < 0) {
        fail("install signal handler", rc, v7_errno);
        return;
    }
    rc = v7_kill(v7_getpid(), R_SIGUSR1);
    if (rc == 0 && probe_sig_seen == R_SIGUSR1)
        pass("signal handler receives the signal number");
    else {
        printf("FAIL signal handler argument seen=%d rc=%d errno=%d\n",
               probe_sig_seen, rc, v7_errno);
        failures++;
    }
}

struct probe_ttiocb {
    char iospeed;
    char ospeed;
    char erase;
    char kill;
    int flags;
};

static void test_pty_termios_pgrp(void)
{
    int m;
    int sfd;
    struct probe_ttiocb iocb;
    struct probe_ttiocb got;
    int pgrp;
    int gotpgrp = 0;
    int pg = v7_getpgrp();

    m = v7_open("/dev/ptym0", 2);
    sfd = v7_open("/dev/ptys0", 2);
    if (m < 0 || sfd < 0) {
        fail("open pty pair", m < 0 ? m : sfd, v7_errno);
        if (m >= 0)
            (void)v7_close(m);
        if (sfd >= 0)
            (void)v7_close(sfd);
        return;
    }
    memset(&iocb, 0, sizeof(iocb));
    memset(&got, 0, sizeof(got));
    if (v7_ioctl(sfd, R_TIOCGETP, &iocb) == 0) {
        iocb.flags = 0010;
        if (v7_ioctl(sfd, R_TIOCSETP, &iocb) == 0 &&
            v7_ioctl(sfd, R_TIOCGETP, &got) == 0 &&
            got.flags == 0010 &&
            v7_ioctl(sfd, R_TIOCFLUSH, 0) == 0)
            pass("PTY tcgetattr/tcsetattr/tcflush ioctls");
        else {
            printf("FAIL PTY termios ioctls errno=%d\n", v7_errno);
            failures++;
        }
    } else {
        printf("FAIL PTY TIOCGETP errno=%d\n", v7_errno);
        failures++;
    }
    pgrp = pg;
    if (v7_ioctl(sfd, R_TIOCSPGRP, &pgrp) == 0 &&
        v7_ioctl(sfd, R_TIOCGPGRP, &gotpgrp) == 0 &&
        gotpgrp == pg)
        pass("PTY tcsetpgrp/tcgetpgrp ioctls");
    else {
        printf("FAIL PTY pgrp ioctls set=%d get=%d errno=%d\n",
               pgrp, gotpgrp, v7_errno);
        failures++;
    }
    (void)v7_close(m);
    (void)v7_close(sfd);
}

static void test_waitpid_nohang(void)
{
    int pid;
    int status = 0;
    int r;

    pid = v7_fork();
    if (pid == 0) {
        (void)raw_sys0(29);
        v7_exit(0);
    }
    if (pid < 0) {
        fail("fork waitpid WNOHANG", pid, v7_errno);
        return;
    }
    r = v7_waitpid(pid, &status, 1);
    if (r == 0)
        pass("waitpid WNOHANG returns 0 for running child");
    else {
        printf("FAIL waitpid WNOHANG running r=%d errno=%d\n", r, v7_errno);
        failures++;
    }
    (void)v7_kill(pid, 9);
    status = 0;
    r = v7_waitpid(pid, &status, 0);
    if (r == pid && (status & 0x7f) == 9)
        pass("waitpid reaps killed child");
    else {
        printf("FAIL waitpid reap r=%d status=0x%x errno=%d\n",
               r, status, v7_errno);
        failures++;
    }
}

static void run_syscalls(void)
{
    test_invalid_syscall_numbers();
    test_syscall_bad_arguments();
    test_poll_hup();
    test_socketpair_dgram();
    test_signal_handler_argument();
    test_pty_termios_pgrp();
    test_waitpid_nohang();
}

/* ------------------------------------------------------------------ */
/* Process creation, exit, reaping and process-table exhaustion.       */
/* ------------------------------------------------------------------ */

static void test_process_loop(void)
{
    int i;
    int bad = 0;

    for (i = 0; i < 80; i++) {
        int pid = v7_fork();
        int status = 0;
        int waited;

        if (pid == 0)
            v7_exit(i & 0xff);
        if (pid < 0) {
            fail("fork in reap loop", pid, v7_errno);
            bad++;
            break;
        }
        waited = v7_wait(&status);
        if (waited != pid || ((status >> 8) & 0xff) != (i & 0xff)) {
            printf("FAIL reap loop i=%d pid=%d waited=%d status=0x%x\n",
                   i, pid, waited, status);
            bad++;
            break;
        }
    }
    if (bad == 0)
        pass("fork/exit/wait reap loop (80 children)");

    {
        int status = 0;
        expect_err("wait with no children", v7_wait(&status), R_ECHILD);
    }
    {
        int rc = v7_kill(v7_getpid(), 0);
        if (rc == 0)
            pass("kill signal 0 probes own pid");
        else
            fail("kill signal 0 probes own pid", rc, v7_errno);
        expect_err("kill missing pid", v7_kill(30000, 0), R_ESRCH);
    }
    {
        int pfd[2];
        int pid;
        int pg = 0;
        int status = 0;
        int r;
        if (v7_pipe(pfd) != 0) {
            fail("pipe for group kill", -1, v7_errno);
        } else {
            pid = v7_fork();
            if (pid == 0) {
                int mypg;
                (void)v7_close(pfd[0]);
                if (v7_setpgid(0, 0) != 0)
                    v7_exit(2);
                mypg = v7_getpgrp();
                (void)v7_write(pfd[1], &mypg, (size_t)sizeof(mypg));
                (void)v7_close(pfd[1]);
                (void)raw_sys0(29);
                v7_exit(0);
            }
            (void)v7_close(pfd[1]);
            if (pid > 0 &&
                v7_read(pfd[0], &pg, (size_t)sizeof(pg)) == (int)sizeof(pg) &&
                pg == pid) {
                (void)v7_kill(-pg, R_SIGTERM);
                r = v7_wait(&status);
                if (r == pid && (status & 0x7f) == R_SIGTERM)
                    pass("kill negative process group id");
                else {
                    printf("FAIL kill negative pgid r=%d status=0x%x errno=%d\n",
                           r, status, v7_errno);
                    failures++;
                }
            } else {
                printf("FAIL negative pgid setup pid=%d pg=%d errno=%d\n",
                       pid, pg, v7_errno);
                failures++;
                if (pid > 0) {
                    (void)v7_kill(pid, 9);
                    (void)v7_wait(&status);
                }
            }
            (void)v7_close(pfd[0]);
        }
    }
}

#define MAX_SPAWNED 200
static int spawned_pids[MAX_SPAWNED];

static void test_process_exhaustion(void)
{
    int i;
    int spawned = 0;
    int failed_err = 0;
    int reaped = 0;

    /* Multiple live zombies first: children exit before wait. */
    {
        int p1 = v7_fork();
        int p2;
        int status = 0;
        int count = 0;
        if (p1 == 0)
            v7_exit(11);
        p2 = v7_fork();
        if (p2 == 0)
            v7_exit(22);
        if (p1 > 0 && p2 > 0) {
            int w1 = v7_wait(&status);
            if (w1 > 0 && ((status >> 8) == 11 || (status >> 8) == 22))
                count++;
            else
                printf("FAIL zombie wait 1 w=%d status=0x%x\n", w1, status);
            status = 0;
            int w2 = v7_wait(&status);
            if (w2 > 0 && ((status >> 8) == 11 || (status >> 8) == 22))
                count++;
            else
                printf("FAIL zombie wait 2 w=%d status=0x%x\n", w2, status);
        }
        if (count == 2)
            pass("multiple zombie children reaped");
        else
            failures++;
    }

    /* Fill the process table with paused children until fork fails. */
    for (i = 0; i < MAX_SPAWNED; i++) {
        int pid = v7_fork();
        if (pid == 0) {
            (void)raw_sys0(29); /* pause() */
            v7_exit(0);
        }
        if (pid < 0) {
            failed_err = v7_errno;
            break;
        }
        spawned_pids[spawned++] = pid;
    }
    printf("RELIABILITY_SPAWNED=%d ERRNO=%d\n", spawned, failed_err);
    if (spawned > 50 && failed_err == R_EAGAIN) {
        pass("process table exhaustion reports EAGAIN");
    } else {
        printf("FAIL process table exhaustion spawned=%d errno=%d\n", spawned, failed_err);
        failures++;
    }

    for (i = 0; i < spawned; i++)
        (void)v7_kill(spawned_pids[i], 9);
    for (i = 0; i < spawned; i++) {
        int status = 0;
        int w = v7_wait(&status);
        if (w > 0 && (status & 0x7f) == 9)
            reaped++;
    }
    if (reaped == spawned) {
        pass("all exhausted children killed and reaped");
    } else {
        printf("FAIL child reaping reaped=%d spawned=%d\n", reaped, spawned);
        failures++;
    }

    {
        int pid = v7_fork();
        int status = 0;
        if (pid == 0)
            v7_exit(7);
        if (pid > 0 && v7_wait(&status) == pid && ((status >> 8) & 0xff) == 7)
            pass("fork works after process table recovery");
        else
            fail("fork after process table recovery", pid, v7_errno);
    }
}

static void run_process(void)
{
    test_process_loop();
    test_process_exhaustion();
}

/* ------------------------------------------------------------------ */
/* Memory allocation pressure, mmap/munmap/mprotect and exhaustion.   */
/* ------------------------------------------------------------------ */

static void test_mmap_cycles(void)
{
    int round;
    int bad = 0;

    for (round = 0; round < 40; round++) {
        uint32_t addrs[6];
        int i;

        for (i = 0; i < 6; i++) {
            addrs[i] = map_anon_pages(16, V7_PROT_READ | V7_PROT_WRITE,
                                      V7_MAP_PRIVATE);
            if (addrs[i] == 0xffffffffU) {
                bad++;
                break;
            }
            {
                volatile unsigned char *p = (volatile unsigned char *)(uintptr_t)addrs[i];
                if (p[0] != 0 || p[16 * PGSZ - 1] != 0) {
                    bad++;
                    break;
                }
                p[0] = (unsigned char)(round + i);
                p[16 * PGSZ - 1] = (unsigned char)(round ^ i);
            }
        }
        for (i = 0; i < 6; i++) {
            if (addrs[i] != 0xffffffffU) {
                if (v7_munmap(addrs[i], 16 * PGSZ) != 0)
                    bad++;
            }
        }
        if (bad)
            break;
    }
    if (bad == 0)
        pass("mmap/munmap cycle stress (40 rounds x 6 mappings)");
    else {
        printf("FAIL mmap cycle round=%d bad=%d errno=%d\n", round, bad, v7_errno);
        failures++;
    }
}

static void test_mmap_slot_limit(void)
{
    uint32_t addrs[8];
    int i;
    int count = 0;
    uint32_t ninth;

    for (i = 0; i < 8; i++) {
        addrs[i] = map_anon_pages(1, V7_PROT_READ | V7_PROT_WRITE, V7_MAP_PRIVATE);
        if (addrs[i] != 0xffffffffU)
            count++;
    }
    if (count == 8)
        pass("all 8 per-process mmap slots allocated");
    else {
        printf("FAIL mmap slot allocation count=%d errno=%d\n", count, v7_errno);
        failures++;
    }
    ninth = map_anon_pages(1, V7_PROT_READ | V7_PROT_WRITE, V7_MAP_PRIVATE);
    expect_mmap_err("ninth mmap slot reports ENOMEM", ninth, R_ENOMEM);
    if (count > 0) {
        if (v7_munmap(addrs[0], PGSZ) == 0) {
            uint32_t again = map_anon_pages(1, V7_PROT_READ | V7_PROT_WRITE,
                                            V7_MAP_PRIVATE);
            if (again != 0xffffffffU) {
                pass("mmap slot reusable after munmap");
                (void)v7_munmap(again, PGSZ);
                addrs[0] = 0xffffffffU;
            } else {
                printf("FAIL mmap slot reuse errno=%d\n", v7_errno);
                failures++;
            }
        } else {
            printf("FAIL munmap slot errno=%d\n", v7_errno);
            failures++;
        }
    }
    for (i = 0; i < 8; i++) {
        if (addrs[i] != 0xffffffffU)
            (void)v7_munmap(addrs[i], PGSZ);
    }
}

static void test_mmap_exhaustion(void)
{
    uint32_t addrs[8];
    int i;
    int count = 0;
    int hit_enomem = 0;

    for (i = 0; i < 8; i++) {
        addrs[i] = map_anon_pages(2048, V7_PROT_READ | V7_PROT_WRITE,
                                  V7_MAP_PRIVATE);
        if (addrs[i] == 0xffffffffU) {
            if (v7_errno == R_ENOMEM)
                hit_enomem = 1;
            break;
        }
        {
            volatile unsigned char *p = (volatile unsigned char *)(uintptr_t)addrs[i];
            p[0] = 0x5a;
            p[2048 * PGSZ - 1] = 0xa5;
        }
        count++;
    }
    printf("RELIABILITY_MEM_MAPS=%d ENOMEM=%d ERRNO=%d\n", count, hit_enomem, v7_errno);
    if (hit_enomem) {
        pass("memory exhaustion during mmap reports ENOMEM");
    } else {
        printf("FAIL memory exhaustion not reached count=%d\n", count);
        failures++;
    }
    for (i = 0; i < count; i++)
        (void)v7_munmap(addrs[i], 2048 * PGSZ);

    {
        uint32_t after = map_anon_pages(16, V7_PROT_READ | V7_PROT_WRITE,
                                        V7_MAP_PRIVATE);
        if (after != 0xffffffffU) {
            pass("mmap succeeds after freeing pressured memory");
            (void)v7_munmap(after, 16 * PGSZ);
        } else {
            printf("FAIL mmap after pressure errno=%d\n", v7_errno);
            failures++;
        }
    }
}

static void test_mmap_protection_and_fork(void)
{
    uint32_t addr;
    int pid;
    int status = 0;

    /* A write to a read-only mapping must raise SIGSEG in the child. */
    pid = v7_fork();
    if (pid == 0) {
        uint32_t a = map_anon_pages(1, V7_PROT_READ | V7_PROT_WRITE,
                                    V7_MAP_PRIVATE);
        if (a == 0xffffffffU)
            v7_exit(90);
        if (v7_mprotect(a, PGSZ, V7_PROT_READ) != 0)
            v7_exit(91);
        *(volatile unsigned char *)(uintptr_t)a = 0x42;
        v7_exit(0);
    }
    if (pid > 0) {
        (void)v7_wait(&status);
        if ((status & 0x7f) == 11)
            pass("mprotect read-only write fault raises SIGSEG");
        else {
            printf("FAIL mprotect protection status=0x%x\n", status);
            failures++;
        }
    } else {
        fail("fork for mprotect test", pid, v7_errno);
    }

    /* Private mapping contents are copied into the child on fork. */
    addr = map_anon_pages(4, V7_PROT_READ | V7_PROT_WRITE, V7_MAP_PRIVATE);
    if (addr == 0xffffffffU) {
        fail("mmap for fork copy", -1, v7_errno);
        return;
    }
    {
        volatile unsigned char *p = (volatile unsigned char *)(uintptr_t)addr;
        p[0] = 0x11;
        p[PGSZ] = 0x22;
        p[4 * PGSZ - 1] = 0x33;
    }
    pid = v7_fork();
    if (pid == 0) {
        volatile unsigned char *p = (volatile unsigned char *)(uintptr_t)addr;
        if (p[0] != 0x11 || p[PGSZ] != 0x22 || p[4 * PGSZ - 1] != 0x33)
            v7_exit(10);
        p[0] = 0x99;
        v7_exit(0);
    }
    status = 0;
    if (pid > 0 && v7_wait(&status) == pid && ((status >> 8) & 0xff) == 0) {
        volatile unsigned char *p = (volatile unsigned char *)(uintptr_t)addr;
        if (p[0] == 0x11)
            pass("private mmap copied on fork and isolated");
        else {
            printf("FAIL mmap fork isolation p0=%d\n", (int)p[0]);
            failures++;
        }
    } else {
        printf("FAIL mmap fork child status=0x%x pid=%d\n", status, pid);
        failures++;
    }
    (void)v7_munmap(addr, 4 * PGSZ);
}

static void test_break_pressure(void)
{
    int round;
    int bad = 0;

    for (round = 0; round < 20; round++) {
        void *p = v7_sbrk(64 * 1024);
        if (p == (void *)-1) {
            bad++;
            break;
        }
        memset(p, (int)(round & 0xff), 64 * 1024);
        if (v7_sbrk(-64 * 1024) == (void *)-1) {
            bad++;
            break;
        }
    }
    if (bad == 0)
        pass("break grow/shrink cycle stress");
    else {
        printf("FAIL break cycle round=%d errno=%d\n", round, v7_errno);
        failures++;
    }
}

static void run_memory(void)
{
    test_mmap_cycles();
    test_mmap_slot_limit();
    test_mmap_exhaustion();
    test_mmap_protection_and_fork();
    test_break_pressure();
}

/* ------------------------------------------------------------------ */
/* Filesystem create/write/read/unlink stress and exhaustion.         */
/* ------------------------------------------------------------------ */

static void test_filesystem_loop(void)
{
    char path[32];
    char buffer[1024];
    char readback[1024];
    int i;
    int bad = 0;

    for (i = 0; i < 120; i++) {
        int len = 1 + ((i * 37) % 1000);
        int j;
        int fd;

        snprintf(path, sizeof(path), "/tmp/rf%d", i & 3);
        for (j = 0; j < len; j++)
            buffer[j] = (char)((i * 13 + j * 7 + 3) & 0xff);
        fd = v7_creat(path, 0644);
        if (fd < 0) {
            printf("FAIL fs loop creat i=%d errno=%d\n", i, v7_errno);
            bad++;
            break;
        }
        if (write_full(fd, buffer, len) != len) {
            printf("FAIL fs loop write i=%d errno=%d\n", i, v7_errno);
            bad++;
            (void)v7_close(fd);
            break;
        }
        (void)v7_close(fd);

        memset(readback, 0, sizeof(readback));
        fd = v7_open(path, V7_O_RDONLY);
        if (fd < 0) {
            printf("FAIL fs loop open i=%d errno=%d\n", i, v7_errno);
            bad++;
            break;
        }
        if (read_full(fd, readback, len) != len ||
            memcmp(buffer, readback, (size_t)len) != 0) {
            printf("FAIL fs loop verify i=%d len=%d\n", i, len);
            bad++;
            (void)v7_close(fd);
            break;
        }
        (void)v7_close(fd);
        if (v7_unlink(path) != 0) {
            printf("FAIL fs loop unlink i=%d errno=%d\n", i, v7_errno);
            bad++;
            break;
        }
    }
    if (bad == 0) {
        v7_sync();
        pass("filesystem create/write/read/unlink loop (120 cycles)");
    } else {
        failures++;
    }
}

static void test_filesystem_concurrent(void)
{
    int child;
    int ok = 1;
    int i;

    for (i = 0; i < 4; i++) {
        child = v7_fork();
        if (child == 0) {
            char path[32];
            char buf[256];
            int round;
            for (round = 0; round < 25; round++) {
                int fd;
                int len = 64 + ((round * 17 + i * 5) & 127);
                int j;
                snprintf(path, sizeof(path), "/tmp/rc%d", i);
                for (j = 0; j < len; j++)
                    buf[j] = (char)((i * 31 + round + j) & 0xff);
                fd = v7_creat(path, 0644);
                if (fd < 0)
                    v7_exit(1);
                if (write_full(fd, buf, len) != len)
                    v7_exit(2);
                (void)v7_close(fd);
                fd = v7_open(path, V7_O_RDONLY);
                if (fd < 0)
                    v7_exit(3);
                memset(buf, 0, sizeof(buf));
                if (read_full(fd, buf, len) != len)
                    v7_exit(4);
                (void)v7_close(fd);
                if (v7_unlink(path) != 0)
                    v7_exit(5);
            }
            v7_exit(0);
        }
        if (child < 0) {
            fail("fork concurrent fs child", child, v7_errno);
            ok = 0;
            break;
        }
    }
    while (i-- > 0) {
        int status = 0;
        int w = v7_wait(&status);
        if (w < 0 || ((status >> 8) & 0xff) != 0)
            ok = 0;
    }
    if (ok) {
        v7_sync();
        pass("concurrent filesystem stress (4 children x 25 cycles)");
    } else {
        printf("FAIL concurrent filesystem stress\n");
        failures++;
    }
}

static void test_inode_exhaustion(void)
{
    char path[32];
    int created = 0;
    int i;
    int err = 0;
    int fd;

    for (i = 0; i < 3000; i++) {
        snprintf(path, sizeof(path), "/tmp/ix%04d", i);
        fd = v7_creat(path, 0644);
        if (fd < 0) {
            err = v7_errno;
            break;
        }
        (void)v7_close(fd);
        created++;
    }
    printf("RELIABILITY_INODES_CREATED=%d ERRNO=%d\n", created, err);
    if (created > 100 && (err == R_ENOSPC || err == R_EMFILE || err == R_EAGAIN)) {
        pass("inode/entry resource exhaustion returns error");
    } else {
        printf("FAIL inode exhaustion created=%d errno=%d\n", created, err);
        failures++;
    }
    for (i = 0; i < created; i++) {
        snprintf(path, sizeof(path), "/tmp/ix%04d", i);
        (void)v7_unlink(path);
    }
    fd = v7_creat("/tmp/ix_ok", 0644);
    if (fd >= 0) {
        (void)v7_close(fd);
        (void)v7_unlink("/tmp/ix_ok");
        v7_sync();
        pass("inode reuse works after unlinking exhausted files");
    } else {
        fail("creat after inode exhaustion", fd, v7_errno);
    }
}

static void test_disk_full(void)
{
    static char block[4096];
    static char readback[64];
    const char *path = "/tmp/rfill";
    int fd;
    int rc;
    long total = 0;
    int err = 0;
    int stop = 0;
    struct v7_stat st;

    memset(block, 0x5a, sizeof(block));
    fd = v7_creat(path, 0644);
    if (fd < 0) {
        fail("creat fill file", fd, v7_errno);
        return;
    }
    while (!stop && total < 16L * 1024L * 1024L) {
        rc = v7_write(fd, block, 4096);
        if (rc == 4096) {
            total += 4096;
        } else if (rc < 0) {
            err = v7_errno;
            stop = 1;
        } else {
            total += rc;
            if (rc == 0) {
                err = v7_errno;
                stop = 1;
            }
        }
    }
    printf("RELIABILITY_FILL_WRITTEN=%ld ERRNO=%d\n", total, err);
    if (err == R_ENOSPC && total > 0) {
        pass("disk full writes report ENOSPC");
    } else {
        printf("FAIL disk full errno=%d total=%ld\n", err, total);
        failures++;
    }
    (void)v7_close(fd);
    memset(&st, 0, sizeof(st));
    if (v7_stat(path, &st) == 0 &&
        st.st_size >= (int32_t)total && st.st_size <= (int32_t)(total + 4096))
        pass("partial disk-full file size matches written bytes");
    else {
        printf("FAIL disk-full stat size=%d total=%ld\n", (int)st.st_size, total);
        failures++;
    }
    fd = v7_open(path, V7_O_RDONLY);
    if (fd >= 0) {
        rc = v7_read(fd, readback, sizeof(readback));
        (void)v7_close(fd);
        if (rc == (int)sizeof(readback) && readback[0] == 0x5a)
            pass("partial disk-full file readable");
        else {
            printf("FAIL partial disk-full read rc=%d\n", rc);
            failures++;
        }
    } else {
        fail("open partial disk-full file", fd, v7_errno);
    }
    if (v7_unlink(path) == 0)
        pass("unlink disk-full file");
    else
        fail("unlink disk-full file", -1, v7_errno);

    fd = v7_creat("/tmp/rafter", 0644);
    if (fd >= 0) {
        int rfd;
        rc = write_full(fd, "recovered\n", 10);
        (void)v7_close(fd);
        rfd = v7_open("/tmp/rafter", V7_O_RDONLY);
        memset(readback, 0, sizeof(readback));
        if (rfd >= 0) {
            (void)read_full(rfd, readback, 10);
            (void)v7_close(rfd);
        }
        if (rc == 10 && memcmp(readback, "recovered\n", 10) == 0)
            pass("space reusable after disk full");
        else {
            printf("FAIL space reuse rc=%d errno=%d\n", rc, v7_errno);
            failures++;
        }
        (void)v7_unlink("/tmp/rafter");
    } else {
        fail("creat after disk full", fd, v7_errno);
    }
    v7_sync();
}

static void run_filesys(void)
{
    test_filesystem_loop();
    test_filesystem_concurrent();
    test_inode_exhaustion();
    test_disk_full();
}

/* ------------------------------------------------------------------ */
/* Longer soak run: repeated file, fork and mmap pressure together.    */
/* ------------------------------------------------------------------ */

static void run_soak(void)
{
    char path[32];
    char buffer[512];
    char readback[512];
    int i;
    int bad = 0;

    for (i = 0; i < 300; i++) {
        int len = 1 + ((i * 41) % 480);
        int j;
        int fd;

        snprintf(path, sizeof(path), "/tmp/soak%d", i & 3);
        for (j = 0; j < len; j++)
            buffer[j] = (char)((i * 29 + j * 3 + 1) & 0xff);
        fd = v7_creat(path, 0644);
        if (fd < 0) {
            printf("FAIL soak creat i=%d errno=%d\n", i, v7_errno);
            bad++;
            break;
        }
        if (write_full(fd, buffer, len) != len) {
            printf("FAIL soak write i=%d errno=%d\n", i, v7_errno);
            (void)v7_close(fd);
            bad++;
            break;
        }
        (void)v7_close(fd);
        fd = v7_open(path, V7_O_RDONLY);
        if (fd < 0) {
            printf("FAIL soak open i=%d errno=%d\n", i, v7_errno);
            bad++;
            break;
        }
        memset(readback, 0, sizeof(readback));
        if (read_full(fd, readback, len) != len ||
            memcmp(buffer, readback, (size_t)len) != 0) {
            printf("FAIL soak verify i=%d len=%d\n", i, len);
            (void)v7_close(fd);
            bad++;
            break;
        }
        (void)v7_close(fd);
        if (v7_unlink(path) != 0) {
            printf("FAIL soak unlink i=%d errno=%d\n", i, v7_errno);
            bad++;
            break;
        }
    }
    if (bad == 0)
        pass("soak filesystem loop (300 cycles)");
    else
        failures++;

    for (i = 0; i < 150; i++) {
        int pid = v7_fork();
        int st = 0;
        int w;
        if (pid == 0)
            v7_exit((i & 3) + 1);
        if (pid < 0) {
            printf("FAIL soak fork i=%d errno=%d\n", i, v7_errno);
            bad++;
            break;
        }
        w = v7_wait(&st);
        if (w != pid || ((st >> 8) & 0xff) != ((i & 3) + 1)) {
            printf("FAIL soak wait i=%d w=%d st=0x%x\n", i, w, st);
            bad++;
            break;
        }
    }
    if (bad == 0)
        pass("soak fork/exit/wait loop (150 cycles)");
    else
        failures++;

    for (i = 0; i < 80; i++) {
        uint32_t addr = map_anon_pages(4, V7_PROT_READ | V7_PROT_WRITE,
                                       V7_MAP_PRIVATE);
        if (addr == 0xffffffffU) {
            printf("FAIL soak mmap i=%d errno=%d\n", i, v7_errno);
            bad++;
            break;
        }
        if (v7_munmap(addr, 4 * PGSZ) != 0) {
            printf("FAIL soak munmap i=%d errno=%d\n", i, v7_errno);
            bad++;
            break;
        }
    }
    if (bad == 0)
        pass("soak mmap/munmap loop (80 cycles)");
    else
        failures++;
    {
        int child;
        int started = 0;
        int ok = 1;
        for (i = 0; i < 6; i++) {
            child = v7_fork();
            if (child == 0) {
                char cpath[32];
                char cbuf[256];
                int round;
                for (round = 0; round < 50; round++) {
                    int fd;
                    int len = 32 + ((round * 23 + i * 11) & 127);
                    int j;
                    snprintf(cpath, sizeof(cpath), "/tmp/sok%d", i);
                    for (j = 0; j < len; j++)
                        cbuf[j] = (char)((i * 17 + round * 5 + j) & 0xff);
                    fd = v7_creat(cpath, 0644);
                    if (fd < 0)
                        v7_exit(1);
                    if (write_full(fd, cbuf, len) != len)
                        v7_exit(2);
                    (void)v7_close(fd);
                    fd = v7_open(cpath, V7_O_RDONLY);
                    if (fd < 0)
                        v7_exit(3);
                    memset(readback, 0, sizeof(readback));
                    if (read_full(fd, readback, len) != len ||
                        memcmp(cbuf, readback, (size_t)len) != 0)
                        v7_exit(4);
                    (void)v7_close(fd);
                    if (v7_unlink(cpath) != 0)
                        v7_exit(5);
                }
                v7_exit(0);
            }
            if (child < 0) {
                printf("FAIL soak concurrent fork i=%d errno=%d\n", i, v7_errno);
                ok = 0;
                break;
            }
            started++;
        }
        while (started-- > 0) {
            int st = 0;
            int w = v7_wait(&st);
            if (w < 0 || ((st >> 8) & 0xff) != 0) {
                printf("FAIL soak concurrent wait w=%d st=0x%x\n", w, st);
                ok = 0;
            }
        }
        if (ok)
            pass("soak concurrent filesystem workers (6 x 50 cycles)");
        else
            failures++;
    }
    v7_sync();
}

/* ------------------------------------------------------------------ */
/* Corrupt directory entry and block-pointer fault injection.          */
/* The image is prepared by the host script before boot.               */
/* ------------------------------------------------------------------ */

static void run_corrupt(void)
{
    struct v7_stat st;
    int fd;
    char rc_buf[8];
    int n;

    fd = v7_open("/tmp/cbad", V7_O_RDONLY);
    if (fd == -1) {
        pass("corrupt directory inode number rejected by open");
    } else {
        (void)v7_close(fd);
        printf("FAIL corrupt directory inode number accepted\n");
        failures++;
    }

    if (v7_stat("/tmp/cbad", &st) == -1) {
        pass("corrupt directory inode number rejected by stat");
    } else {
        printf("FAIL corrupt directory inode number accepted by stat\n");
        failures++;
    }

    fd = v7_open("/tmp/cdir/inside", V7_O_RDONLY);
    if (fd == -1) {
        pass("corrupt directory block pointer rejected by open");
    } else {
        (void)v7_close(fd);
        printf("FAIL corrupt directory block pointer accepted\n");
        failures++;
    }

    if (v7_stat("/tmp/cfree", &st) == -1) {
        pass("directory entry pointing at free inode rejected by stat");
    } else {
        printf("FAIL directory entry pointing at free inode accepted by stat\n");
        failures++;
    }
    fd = v7_open("/tmp/cfree", V7_O_RDONLY);
    if (fd == -1) {
        pass("directory entry pointing at free inode rejected by open");
    } else {
        (void)v7_close(fd);
        printf("FAIL directory entry pointing at free inode accepted by open\n");
        failures++;
    }
    if (v7_unlink("/tmp/cfree") == -1) {
        pass("directory entry pointing at free inode rejected by unlink");
    } else {
        printf("FAIL directory entry pointing at free inode accepted by unlink\n");
        failures++;
    }

    if (v7_stat("/tmp/csize", &st) == -1) {
        pass("directory with invalid inode size rejected");
    } else {
        printf("FAIL directory with invalid inode size accepted by stat\n");
        failures++;
    }
    fd = v7_open("/tmp/csize/inside", V7_O_RDONLY);
    if (fd == -1) {
        pass("traversal of directory with invalid size rejected");
    } else {
        (void)v7_close(fd);
        printf("FAIL traversal of directory with invalid size accepted\n");
        failures++;
    }

    fd = v7_open("/tmp/mountrc", V7_O_RDONLY);
    if (fd >= 0) {
        memset(rc_buf, 0, sizeof(rc_buf));
        n = v7_read(fd, rc_buf, sizeof(rc_buf) - 1);
        (void)v7_close(fd);
        if (n > 0 && rc_buf[0] != '0' && rc_buf[0] != '\n') {
            pass("oversized /usr superblock rejected by mount");
        } else {
            printf("FAIL oversized /usr superblock mounted rc=%.*s\n",
                   n > 0 ? n : 0, rc_buf);
            failures++;
        }
    } else {
        printf("FAIL mount status file missing\n");
        failures++;
    }

    /* The system must still be able to create and remove a normal file. */
    fd = v7_creat("/tmp/cok", 0644);
    if (fd >= 0) {
        (void)write_full(fd, "ok\n", 3);
        (void)v7_close(fd);
        (void)v7_unlink("/tmp/cok");
        v7_sync();
        pass("filesystem remains usable after corrupt entry probes");
    } else {
        fail("filesystem usable after corrupt probes", fd, v7_errno);
    }
}

int main(int argc, char **argv)
{
    const char *mode = argc > 1 ? argv[1] : "all";

    if (strcmp(mode, "syscalls") == 0) {
        run_syscalls();
    } else if (strcmp(mode, "process") == 0) {
        run_process();
    } else if (strcmp(mode, "memory") == 0) {
        run_memory();
    } else if (strcmp(mode, "filesys") == 0) {
        run_filesys();
    } else if (strcmp(mode, "corrupt") == 0) {
        run_corrupt();
    } else if (strcmp(mode, "soak") == 0) {
        run_soak();
    } else if (strcmp(mode, "all") == 0) {
        run_syscalls();
        run_process();
        run_memory();
        run_filesys();
    } else {
        printf("FAIL unknown mode %s\n", mode);
        return 2;
    }

    v7_sync();
    if (failures == 0) {
        printf("RELIABILITY_MODE_%s_OK\n", mode);
        return 0;
    }
    printf("RELIABILITY_MODE_%s_FAILED %d\n", mode, failures);
    return 1;
}
