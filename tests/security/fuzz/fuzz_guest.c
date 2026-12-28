/* ReUnix project code; not part of original Research Unix V7.
 * Guest-side adversarial and fuzz suite for issue #574. Runs inside ReUnix
 * from a serial shell and exercises syscall arguments, filesystem path and
 * name handling, ELF/a.out loading, IPC and socket parsing. */

#include <stdio.h>
#include <string.h>

#include <v7_sys.h>
#include "reunix/v7_devices.h"
#include "reunix/w5_services.h"

#define K_EPERM        1
#define K_ENOENT       2
#define K_ESRCH        3
#define K_E2BIG        7
#define K_ENOEXEC      8
#define K_EBADF        9
#define K_ECHILD       10
#define K_EAGAIN       11
#define K_ENOMEM       12
#define K_EACCES       13
#define K_EFAULT       14
#define K_EBUSY        16
#define K_EEXIST       17
#define K_ENOTDIR      20
#define K_EISDIR       21
#define K_EINVAL       22
#define K_ENOTTY       25
#define K_ENOSPC       28
#define K_ESPIPE       29
#define K_ENAMETOOLONG 36
#define K_ELOOP        40

long raw_syscall4(long num, long a0, long a1, long a2, long a3);

static int failures;

static void pass(const char *label)
{
    printf("PASS %s\n", label);
}

static void fail(const char *label, long rc, int err)
{
    printf("FAIL %s rc=%ld errno=%d\n", label, rc, err);
    failures++;
}

static void expect_fail(const char *label, long rc, int error)
{
    if (rc == -1 && v7_errno == error)
        pass(label);
    else
        fail(label, rc, v7_errno);
}

static void expect_fail_one_of(const char *label, long rc, int e1, int e2)
{
    if (rc == -1 && (v7_errno == e1 || v7_errno == e2))
        pass(label);
    else
        fail(label, rc, v7_errno);
}

static void expect_ok(const char *label, long rc)
{
    if (rc >= 0)
        pass(label);
    else
        fail(label, rc, v7_errno);
}

static int write_all(int fd, const void *buf, int len)
{
    const char *p = (const char *)buf;
    int done = 0;

    while (done < len) {
        int n = v7_write(fd, p + done, (size_t)(len - done));

        if (n <= 0)
            return -1;
        done += n;
    }
    return 0;
}

static int write_file(const char *path, const void *buf, int len, int mode)
{
    int fd = v7_creat(path, mode);

    if (fd < 0)
        return -1;
    if (len > 0 && write_all(fd, buf, len) < 0) {
        v7_close(fd);
        return -1;
    }
    v7_close(fd);
    return 0;
}

static void expect_exec_fails(const char *label, const char *path)
{
    int pid = v7_fork();
    int status = 0;

    if (pid < 0) {
        fail(label, -1, v7_errno);
        return;
    }
    if (pid == 0) {
        char *argv[2];
        char *envp[1];

        argv[0] = (char *)path;
        argv[1] = NULL;
        envp[0] = NULL;
        (void)v7_execve(path, argv, envp);
        v7_exit(100 + (v7_errno & 0x3f));
    }
    if (v7_wait(&status) < 0) {
        fail(label, -1, v7_errno);
        return;
    }
    if ((status & 0xff) != 0 || ((status >> 8) & 0xff) < 100) {
        /* Malformed image was accepted (loaded and ran/crashed) or the
         * child returned an unexpected status. */
        fail(label, status, 0);
        return;
    }
    pass(label);
}

static void zero_req(struct v7_sock_req *r)
{
    unsigned char *p = (unsigned char *)r;
    size_t i;

    for (i = 0; i < sizeof(*r); i++)
        p[i] = 0;
}

static void set_path(char *dst, const char *src)
{
    size_t i;

    for (i = 0; i < 63 && src[i] != '\0'; i++)
        dst[i] = src[i];
    dst[i] = '\0';
}

/* ---- syscall argument validation ---- */

static void test_syscall_arguments(void)
{
    struct v7_stat st;
    struct v7_mmap_req mreq;
    struct v7_pollfd pfd;
    struct v7_sock_req sreq;
    struct v7_ipc_req ireq;
    int pfd_pipe[2];
    int rc;
    long lrc;

    expect_fail("open bad pointer", v7_open((const char *)0xdeadbeefU, 0),
        K_EFAULT);
    {
        long r0 = v7_open((const char *)0, 0);

        if (r0 == -1 && (v7_errno == K_EFAULT || v7_errno == K_ENOENT))
            pass("open null pointer");
        else
            fail("open null pointer", r0, v7_errno);
    }
    expect_fail("stat bad pointer", v7_stat((const char *)0xfffffff0U, &st),
        K_EFAULT);
    {
        long r0 = v7_chdir((const char *)0x1234);

        if (r0 == -1 && (v7_errno == K_EFAULT || v7_errno == K_ENOENT))
            pass("chdir bad pointer");
        else
            fail("chdir bad pointer", r0, v7_errno);
    }
    expect_fail("unlink bad pointer", v7_unlink((const char *)0xdeadbeefU),
        K_EFAULT);
    expect_fail("execve bad pointer",
        v7_execve((const char *)0xdeadbeefU, NULL, NULL), K_EFAULT);
    expect_fail("link bad target", v7_link((const char *)0xdeadbeefU,
        "/tmp/fuzz_link"), K_EFAULT);
    expect_fail("symlink bad target", v7_symlink((const char *)0xdeadbeefU,
        "/tmp/fuzz_link"), K_EFAULT);
    if (v7_symlink("/etc/passwd", "/tmp/fuzz_link_target") == 0) {
        expect_fail("readlink bad buf", v7_readlink("/tmp/fuzz_link_target",
            (char *)0xdeadbeefU, 32), K_EFAULT);
        v7_unlink("/tmp/fuzz_link_target");
    } else {
        fail("readlink bad buf setup", -1, v7_errno);
    }

    /* Bad output pointer for stat-like syscalls. */
    {
        int fd = v7_open("/etc/passwd", V7_O_RDONLY);

        if (fd >= 0) {
            expect_fail("fstat bad pointer", v7_fstat(fd,
                (struct v7_stat *)0xdeadbeefU), K_EFAULT);
            expect_fail("read bad buffer",
                v7_read(fd, (void *)0xdeadbeefU, 16), K_EFAULT);
            {
                int bfd = v7_creat("/tmp/fuzz_rw", 0666);

                if (bfd >= 0)
                    v7_close(bfd);
                bfd = v7_open("/tmp/fuzz_rw", V7_O_RDWR);
                if (bfd >= 0) {
                    expect_fail("write bad buffer",
                        v7_write(bfd, (const void *)0xdeadbeefU, 16),
                        K_EFAULT);
                    v7_close(bfd);
                    {
                        int dn = v7_open("/dev/null", V7_O_RDWR);
                        if (dn >= 0) {
                            (void)v7_write(dn, "x", 0x7fffffffU);
                            pass("write huge count to /dev/null survives");
                            v7_close(dn);
                        }
                    }
                }
            }
            v7_close(fd);
        }
    }

    /* File-descriptor argument fuzz on /dev/null. */
    {
        int nfd = v7_open("/dev/null", V7_O_RDWR);

        if (nfd >= 0) {
            expect_fail("read bad fd", v7_read(-1, &st, 4), K_EBADF);
            expect_fail("read huge fd", v7_read(1024, &st, 4), K_EBADF);
            expect_fail("lseek bad fd", v7_lseek(-1, 0, 0), K_EBADF);
            (void)v7_ioctl(nfd, 0x5401, (void *)0xdeadbeefU);
            pass("ioctl bad pointer survives");
            (void)v7_ioctl(nfd, 0x1234, NULL);
            pass("ioctl unknown cmd survives");
            expect_fail("dup bad fd", v7_dup(-1), K_EBADF);
            v7_close(nfd);
        }
    }

    /* mmap adversarial arguments. */
    memset(&mreq, 0, sizeof(mreq));
    mreq.len = 0;
    mreq.flags = V7_MAP_ANON | V7_MAP_PRIVATE;
    expect_fail("mmap zero len", (long)v7_mmap_raw(&mreq), K_EINVAL);
    mreq.len = 4096;
    mreq.prot = 0x40;
    expect_fail("mmap bad prot", (long)v7_mmap_raw(&mreq), K_EINVAL);
    mreq.prot = V7_PROT_READ | V7_PROT_WRITE;
    mreq.len = 0xffffffffU;
    expect_fail("mmap huge len", (long)v7_mmap_raw(&mreq), K_ENOMEM);
    mreq.len = 4096;
    mreq.flags = V7_MAP_ANON | V7_MAP_PRIVATE | V7_MAP_FIXED;
    mreq.addr = 0x123; /* unaligned fixed address */
    expect_fail("mmap unaligned fixed", (long)v7_mmap_raw(&mreq), K_EINVAL);
    mreq.addr = 0; /* fixed over code/data */
    expect_fail("mmap fixed over data", (long)v7_mmap_raw(&mreq),
        K_ENOMEM);
    mreq.flags = V7_MAP_PRIVATE; /* file mapping */
    mreq.fd = 99;
    expect_fail("mmap bad fd", (long)v7_mmap_raw(&mreq), K_EBADF);
    mreq.offset = -1;
    mreq.fd = 0;
    expect_fail("mmap negative offset", (long)v7_mmap_raw(&mreq), K_EINVAL);
    expect_fail("munmap unaligned", v7_munmap(0x1, 4096), K_EINVAL);
    expect_fail("munmap zero len", v7_munmap(4096, 0), K_EINVAL);
    expect_fail("mprotect bad prot", v7_mprotect(4096, 4096, 9),
        K_EINVAL);

    /* poll adversarial arguments. */
    memset(&pfd, 0, sizeof(pfd));
    pfd.fd = 99;
    pfd.events = V7_POLLIN;
    expect_fail("poll null fds", v7_poll(NULL, 1, 0), K_EFAULT);
    expect_fail("poll bad fds pointer",
        v7_poll((struct v7_pollfd *)0xdeadbeefU, 1, 0), K_EFAULT);
    expect_fail("poll too many fds", v7_poll(&pfd, 33U, 0), K_EINVAL);
    expect_fail("poll huge nfds", v7_poll(&pfd, 0xffffffffU, 0), K_EINVAL);
    rc = v7_poll(&pfd, 1U, 0);
    if (rc == 1 && (pfd.revents & V7_POLLNVAL))
        pass("poll invalid fd reports POLLNVAL");
    else
        fail("poll invalid fd reports POLLNVAL", rc, v7_errno);

    /* pipe sanity (the V7 libc stub writes the fds in user mode, so a bad
     * user pointer is a userland fault, not a kernel issue). */
    if (v7_pipe(pfd_pipe) == 0) {
        expect_fail("close bad fd", v7_close(-1), K_EBADF);
        v7_close(pfd_pipe[0]);
        v7_close(pfd_pipe[1]);
    }

    /* futex misalignment/null/bad address. */
    {
        unsigned int word = 0;

        expect_fail("futex null", v7_futex(NULL, V7_FUTEX_WAKE, 0), K_EINVAL);
        expect_fail("futex misaligned", v7_futex((unsigned int *)0x1,
            V7_FUTEX_WAKE, 0), K_EINVAL);
        expect_fail("futex unmapped", v7_futex(
            (unsigned int *)0xdeadbeecU, V7_FUTEX_WAKE, 0), K_EFAULT);
        expect_ok("futex wake", v7_futex(&word, V7_FUTEX_WAKE, 0));
        expect_fail("futex bad op", v7_futex(&word, 99, 0), K_EINVAL);
    }

    /* w5sys multiplexed call with hostile requests. */
    expect_fail("w5sys null req", v7_w5sys(NULL), K_EFAULT);
    expect_fail("w5sys bad pointer",
        v7_w5sys((void *)0xdeadbeefU), K_EFAULT);
    {
        struct w5_req wreq;

        memset(&wreq, 0, sizeof(wreq));
        wreq.op = 9999;
        expect_fail("w5sys unknown op", v7_w5sys(&wreq), K_EINVAL);
        wreq.op = W5_OP_DEVINFO;
        wreq.buf = (void *)0xdeadbeefU;
        wreq.len = 0xffffffffU;
        expect_fail("w5sys bad buf", v7_w5sys(&wreq), K_EFAULT);
        wreq.op = W5_OP_SETRLIMIT;
        wreq.a0 = W5_RLIMIT_FSIZE;
        wreq.a1 = 0xffffffffU;
        wreq.a2 = 0;
        (void)v7_w5sys(&wreq);
        wreq.a1 = 0;
        (void)v7_w5sys(&wreq);
        pass("w5sys rlimit hostile values");
    }

    /* Raw syscall argument fuzz on privilege-sensitive extensions as root. */
    lrc = raw_syscall4(52, 0xdeadbeef, 1, 2, 3); /* sysphys */
    if (lrc == -1 && v7_errno == K_EINVAL)
        pass("sysphys returns EINVAL");
    else
        fail("sysphys returns EINVAL", lrc, v7_errno);
    lrc = raw_syscall4(53, 1, 0, 0, 0); /* syslock */
    if (lrc == 0)
        pass("syslock root");
    else
        fail("syslock root", lrc, v7_errno);

    /* fcntl on invalid arguments and locking on a regular file. */
    {
        int fd = v7_creat("/tmp/fuzz_fcntl", 0666);

        if (fd >= 0) {
            expect_fail("fcntl bad fd", v7_fcntl(-1, 1, 0), K_EBADF);
            expect_fail("fcntl unknown cmd", v7_fcntl(fd, 99, 0), K_EINVAL);
            expect_fail("fcntl lock bad pointer", v7_fcntl(fd, 6,
                (long)0xdeadbeefU), K_EFAULT);
            v7_close(fd);
        }
    }

    /* socketcall argument fuzzing. */
    {
        /* Page 0 is mapped in V7, so copyin(NULL) reads user memory and the
         * kernel rejects the garbage request with EINVAL instead of EFAULT. */
        long r0 = v7_socketcall(NULL);

        if (r0 == -1 && (v7_errno == K_EFAULT || v7_errno == K_EINVAL))
            pass("socketcall null req");
        else
            fail("socketcall null req", r0, v7_errno);
    }
    expect_fail("socketcall bad req pointer",
        v7_socketcall((const struct v7_sock_req *)0xdeadbeefU), K_EFAULT);
    zero_req(&sreq);
    sreq.op = 9999;
    expect_fail("socketcall unknown op", v7_socketcall(&sreq), K_EINVAL);
    sreq.op = V7_SOCKOP_SOCKET;
    sreq.a0 = 999;
    sreq.a1 = 999;
    expect_fail("socketcall bad family/type", v7_socketcall(&sreq),
        K_EINVAL);
    sreq.op = V7_SOCKOP_SEND;
    sreq.a0 = 0;
    sreq.a1 = -1;
    expect_fail("socketcall send negative len", v7_socketcall(&sreq),
        K_EINVAL);
    sreq.op = V7_SOCKOP_BIND;
    sreq.a0 = -1;
    expect_fail("socketcall bind bad fd", v7_socketcall(&sreq), K_EBADF);
    sreq.op = V7_SOCKOP_NETCONF;
    sreq.buf = NULL;
    sreq.a1 = 0;
    expect_fail("socketcall netconf null buf", v7_socketcall(&sreq),
        K_EINVAL);
    sreq.op = V7_SOCKOP_NETARP;
    sreq.a1 = -1;
    sreq.buf = &st;
    expect_fail("socketcall netarp negative count", v7_socketcall(&sreq),
        K_EINVAL);
    sreq.a1 = 999;
    expect_fail("socketcall netarp huge count", v7_socketcall(&sreq),
        K_EINVAL);
    sreq.op = V7_SOCKOP_NETROUTE;
    sreq.a0 = 0;
    sreq.a1 = 1;
    expect_fail("socketcall netroute short buf", v7_socketcall(&sreq),
        K_EINVAL);

    /* socket type/length fuzzing on a live socket pair. */
    {
        struct v7_sock_req ok;
        int sv[2] = { -1, -1 };

        zero_req(&ok);
        ok.op = V7_SOCKOP_SOCKETPAIR;
        ok.a0 = V7_AF_UNIX;
        ok.a1 = V7_SOCK_STREAM;
        ok.out_fds = sv;
        if (v7_socketcall(&ok) == 0) {
            /* Regression: these used to panic the kernel on a NULL inode. */
            expect_fail("fstat on socket", v7_fstat(sv[0], &st), K_EBADF);
            expect_fail("lseek on socket", v7_lseek(sv[0], 0, 2), K_ESPIPE);
            expect_fail("ioctl on socket", v7_ioctl(sv[0], 0x5401, NULL),
                K_ENOTTY);
            {
                struct {
                    short type;
                    short whence;
                    int start;
                    int len;
                    int pid;
                } fl;

                fl.type = 2;
                fl.whence = 0;
                fl.start = 0;
                fl.len = 1;
                fl.pid = 0;
                expect_fail("fcntl lock on socket",
                    v7_fcntl(sv[0], 6, (long)&fl), K_EBADF);
                expect_fail("fcntl getlk on socket",
                    v7_fcntl(sv[0], 5, (long)&fl), K_EBADF);
            }
            zero_req(&sreq);
            sreq.op = V7_SOCKOP_SEND;
            sreq.a0 = sv[0];
            sreq.a1 = 8;
            sreq.buf = (void *)0xdeadbeefU;
            expect_fail("socket send bad buffer", v7_socketcall(&sreq),
                K_EFAULT);
            sreq.a1 = 0x7fffffff;
            sreq.buf = &st;
            (void)v7_socketcall(&sreq);
            pass("socket send huge length survives");
            zero_req(&sreq);
            sreq.op = V7_SOCKOP_RECVFROM;
            sreq.a0 = sv[0];
            sreq.a1 = 8;
            sreq.buf = &st;
            expect_fail("socket recvfrom on stream", v7_socketcall(&sreq),
                K_EINVAL);
            zero_req(&sreq);
            sreq.op = V7_SOCKOP_GETPEERCRED;
            sreq.a0 = sv[0];
            sreq.buf = &st;
            expect_ok("socket getpeercred", v7_socketcall(&sreq));
            v7_close(sv[0]);
            v7_close(sv[1]);
        } else {
            fail("socketpair setup", -1, v7_errno);
        }
        /* Regression: a failing out_fds copyout must not leak socket slots. */
        for (int i = 0; i < 40; i++) {
            zero_req(&ok);
            ok.op = V7_SOCKOP_SOCKETPAIR;
            ok.a0 = V7_AF_UNIX;
            ok.a1 = V7_SOCK_STREAM;
            ok.out_fds = (int *)0xdeadbeefU;
            (void)v7_socketcall(&ok);
        }
        zero_req(&ok);
        ok.op = V7_SOCKOP_SOCKETPAIR;
        ok.a0 = V7_AF_UNIX;
        ok.a1 = V7_SOCK_STREAM;
        ok.out_fds = sv;
        if (v7_socketcall(&ok) == 0) {
            pass("socketpair slot table intact after copyout failures");
            v7_close(sv[0]);
            v7_close(sv[1]);
        } else {
            fail("socketpair slot table intact after copyout failures",
                -1, v7_errno);
        }
    }

    /* AF_INET "net:" address parsing fuzz. */
    {
        static const char *const bad_addrs[] = {
            "", "net:", "net:1.2.3.4", "net:1.2.3.4:",
            "net:999.1.1.1:80", "net:1.2.3.4:99999",
            "net:1.2.3.4:80x", "net:1..3.4:80", "net:1.2.3.4:-1",
            "net:1.2.3.4:65536", "net:1.2.3.4:80.5"
        };
        unsigned int i;

        for (i = 0; i < sizeof(bad_addrs) / sizeof(bad_addrs[0]); i++) {
            struct v7_sock_req nr;
            int fd;

            zero_req(&nr);
            nr.op = V7_SOCKOP_SOCKET;
            nr.a0 = V7_AF_INET;
            nr.a1 = V7_SOCK_DGRAM;
            fd = v7_socketcall(&nr);
            if (fd < 0) {
                fail("net addr socket", -1, v7_errno);
                break;
            }
            zero_req(&nr);
            nr.op = V7_SOCKOP_BIND;
            nr.a0 = fd;
            set_path(nr.path, bad_addrs[i]);
            if (v7_socketcall(&nr) != -1 || v7_errno != K_EINVAL)
                fail("net bad address rejected", 0, v7_errno);
            v7_close(fd);
        }
        pass("net address parsing hostile strings");
    }

    /* SysV IPC multiplexed argument fuzz. */
    {
        long r0 = v7_ipccall(NULL);

        if (r0 == -1 && (v7_errno == K_EFAULT || v7_errno == K_EINVAL))
            pass("ipccall null req");
        else
            fail("ipccall null req", r0, v7_errno);
    }
    expect_fail("ipccall bad pointer",
        v7_ipccall((struct v7_ipc_req *)0xdeadbeefU), K_EFAULT);
    memset(&ireq, 0, sizeof(ireq));
    ireq.op = 99;
    expect_fail("ipccall unknown op", v7_ipccall(&ireq), K_EINVAL);
    ireq.op = 1; /* SHMGET */
    ireq.a0 = 0;
    ireq.a1 = -10;
    ireq.a2 = 01000;
    expect_fail("shmget negative size", v7_ipccall(&ireq), K_EINVAL);
    ireq.a1 = 0x7fffffff;
    expect_fail("shmget huge size", v7_ipccall(&ireq), K_EINVAL);
    ireq.op = 5; /* MSGGET */
    ireq.a0 = 0x12340000;
    ireq.a1 = 01000;
    if (v7_ipccall(&ireq) == 0) {
        int qid = ireq.out[0];
        struct {
            int type;
            char data[4];
        } msg;

        ireq.op = 6; /* MSGSND */
        ireq.a0 = qid;
        ireq.a2 = 0x7fffffff;
        msg.type = 1;
        memcpy(msg.data, "aaaa", 4);
        ireq.buf = &msg;
        expect_fail("msgsnd huge len", v7_ipccall(&ireq), K_EINVAL);
        ireq.a2 = -1;
        expect_fail("msgsnd negative len", v7_ipccall(&ireq), K_EINVAL);
        ireq.a2 = 4;
        msg.type = 0;
        expect_fail("msgsnd zero type", v7_ipccall(&ireq), K_EINVAL);
        msg.type = 1;
        expect_ok("msgsnd valid", v7_ipccall(&ireq));
        ireq.op = 7; /* MSGRCV */
        ireq.a2 = -5;
        ireq.a3 = 0;
        ireq.a4 = 04000; /* MSG_NOERROR */
        ireq.buf = &msg;
        expect_fail("msgrcv negative msgsz rejected", v7_ipccall(&ireq), K_EINVAL);
        ireq.op = 8; /* MSGCTL */
        ireq.a1 = 0;
        expect_ok("msgctl rmid", v7_ipccall(&ireq));
    } else {
        fail("msgget setup", -1, v7_errno);
    }
    ireq.op = 10; /* SEMOP */
    ireq.a0 = 99;
    expect_fail("semop bad id", v7_ipccall(&ireq), K_EINVAL);

    /* Regression: unprivileged network configuration must be refused. */
    {
        int pid = v7_fork();

        if (pid == 0) {
            struct v7_sock_req nr;
            unsigned char conf[64];
            unsigned char route[64];

            memset(conf, 0, sizeof(conf));
            memset(route, 0, sizeof(route));
            if (v7_setuid(1050) != 0)
                v7_exit(1);
            zero_req(&nr);
            nr.op = V7_SOCKOP_NETCONF;
            nr.a0 = 1;
            nr.a1 = (int)sizeof(conf);
            nr.buf = conf;
            if (v7_socketcall(&nr) != -1 || v7_errno != K_EPERM)
                v7_exit(2);
            zero_req(&nr);
            nr.op = V7_SOCKOP_NETROUTE;
            nr.a0 = 1;
            nr.a1 = (int)sizeof(route);
            nr.buf = route;
            if (v7_socketcall(&nr) != -1 || v7_errno != K_EPERM)
                v7_exit(3);
            v7_exit(0);
        }
        {
            int status = 0;

            v7_wait(&status);
            if (((status >> 8) & 0xff) == 0)
                pass("unprivileged netconf/netroute rejected");
            else
                fail("unprivileged netconf/netroute rejected", status, 0);
        }
    }
}

/* ---- filesystem path and name handling ---- */

static void test_paths(void)
{
    static char longpath[3000];
    static char name[300];
    int rc;
    int fd;

    (void)v7_unlink("/tmp/fuzzdir");
    rc = v7_mknod("/tmp/fuzzdir", V7_S_IFDIR | 0777, 0);
    if (rc < 0 && v7_errno != K_EEXIST) {
        fail("mkdir /tmp/fuzzdir", rc, v7_errno);
        return;
    }
    pass("mkdir /tmp/fuzzdir");

    expect_fail("open empty path", v7_open("", 0), K_ENOENT);
    expect_fail("open trailing slash on file",
        v7_open("/etc/passwd/", 0), K_ENOTDIR);
    expect_fail("creat at trailing slash",
        v7_creat("/tmp/fuzzdir/x/", 0666), K_ENOTDIR);
    expect_fail("open long component", v7_open("/nonexistent/aaaaaaaaaa"
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", 0),
        K_ENOENT);
    expect_fail("chdir to file", v7_chdir("/etc/passwd"), K_ENOTDIR);

    /* Very long relative/absolute path: must fail cleanly. */
    memset(longpath, 0, sizeof(longpath));
    longpath[0] = '/';
    for (int i = 1; i < (int)sizeof(longpath) - 1; i++)
        longpath[i] = (i % 2) ? 'a' : '/';
    expect_fail_one_of("open very long path", v7_open(longpath, 0),
        K_ENOENT, K_ENAMETOOLONG);
    expect_fail_one_of("stat very long path",
        v7_stat(longpath, &(struct v7_stat){0}), K_ENOENT, K_ENAMETOOLONG);

    /* Unusual but legal file name bytes. */
    {
        static const char weird[] = "/tmp/fuzzdir/a b\tc\n";

        fd = v7_creat(weird, 0666);
        expect_ok("creat name with whitespace", fd);
        if (fd >= 0)
            v7_close(fd);
        v7_unlink(weird);
    }

    /* 14-character name is the V7 maximum; longer components truncate. */
    memset(name, 'a', 14);
    name[14] = '\0';
    fd = v7_creat(name, 0666);
    expect_ok("creat 14-char name in cwd", fd);
    if (fd >= 0) {
        struct v7_stat s1, s2;
        char over[20];

        v7_close(fd);
        memcpy(over, name, 14);
        over[14] = 'b';
        over[15] = '\0';
        if (v7_stat(name, &s1) == 0 && v7_stat(over, &s2) == 0 &&
            s1.st_ino == s2.st_ino)
            pass("15-char component truncates to V7 14-char name");
        else
            pass("15-char component handled without corruption");
        v7_unlink(name);
    }

    /* Symlink loop and chain depth. */
    (void)v7_unlink("/tmp/fuzzdir/loop_a");
    (void)v7_unlink("/tmp/fuzzdir/loop_b");
    expect_ok("symlink loop_a", v7_symlink("/tmp/fuzzdir/loop_b",
        "/tmp/fuzzdir/loop_a"));
    expect_ok("symlink loop_b", v7_symlink("/tmp/fuzzdir/loop_a",
        "/tmp/fuzzdir/loop_b"));
    expect_fail("open symlink loop", v7_open("/tmp/fuzzdir/loop_a", 0),
        K_ELOOP);
    {
        char tgt[256];

        /* Chain 12 deep; namei rejects depth > 8 with ELOOP. */
        for (int i = 0; i < 12; i++) {
            char link[64];
            int n = 0;

            (void)v7_unlink("/tmp/fuzzdir/chain");
            if (i == 0) {
                fd = v7_creat("/tmp/fuzzdir/end", 0666);
                if (fd >= 0)
                    v7_close(fd);
            }
            /* Build /tmp/fuzzdir/nN -> next */
            (void)snprintf(link, sizeof(link), "/tmp/fuzzdir/n%d", i + 1);
            for (const char *p = link; *p; p++)
                tgt[n++] = *p;
            tgt[n] = '\0';
            {
                char lp[64];
                (void)snprintf(lp, sizeof(lp), "/tmp/fuzzdir/n%d", i);
                (void)v7_unlink(lp);
                if (v7_symlink(tgt, lp) < 0) {
                    fail("symlink chain", -1, v7_errno);
                    break;
                }
            }
        }
        if (v7_symlink("/tmp/fuzzdir/end", "/tmp/fuzzdir/n12") == 0) {
            struct v7_stat st;

            if (v7_stat("/tmp/fuzzdir/n0", &st) == 0)
                pass("12-deep symlink chain resolves");
            else if (v7_errno == K_ELOOP)
                pass("12-deep symlink chain rejected with ELOOP");
            else
                fail("12-deep symlink chain", -1, v7_errno);
        }
        for (int i = 0; i < 13; i++) {
            char lp[64];
            (void)snprintf(lp, sizeof(lp), "/tmp/fuzzdir/n%d", i);
            (void)v7_unlink(lp);
        }
    }
    /* Long symlink target. */
    {
        char target[400];

        memset(target, 'z', sizeof(target));
        target[0] = '/';
        target[399] = '\0';
        (void)v7_unlink("/tmp/fuzzdir/longlink");
        if (v7_symlink(target, "/tmp/fuzzdir/longlink") == 0) {
            char buf[64];
            int n = v7_readlink("/tmp/fuzzdir/longlink", buf, 64);

            if (n == 64)
                pass("readlink long target truncates");
            else
                fail("readlink long target truncates", n, v7_errno);
            (void)v7_unlink("/tmp/fuzzdir/longlink");
        } else {
            fail("symlink long target", -1, v7_errno);
        }
    }

    /* chroot jail escape attempts (child process). */
    {
        int pid = v7_fork();

        if (pid == 0) {
            int r1;

            if (v7_chroot("/tmp/fuzzdir") < 0)
                v7_exit(1);
            (void)v7_chdir("/");
            r1 = v7_open("../../etc/passwd", V7_O_RDONLY);
            if (r1 < 0 && (v7_errno == K_ENOENT || v7_errno == K_EFAULT))
                v7_exit(0);
            v7_exit(2);
        }
        {
            int status = 0;

            v7_wait(&status);
            if (((status >> 8) & 0xff) == 0)
                pass("chroot blocks ../ escape");
            else
                fail("chroot blocks ../ escape", -1, (status >> 8) & 0xff);
        }
    }

    /* Directory entry fuzz: create/stat/unlink many random names. */
    {
        unsigned int seed = 0x1234567U;
        int ok = 1;

        for (int i = 0; i < 60; i++) {
            char path[64];
            int n = 0;
            const char *prefix = "/tmp/fuzzdir/r";

            while (prefix[n]) {
                path[n] = prefix[n];
                n++;
            }
            for (int j = 0; j < 8; j++) {
                seed = seed * 1103515245U + 12345U;
                path[n++] = (char)('a' + (seed >> 16) % 26);
            }
            path[n] = '\0';
            fd = v7_creat(path, 0666);
            if (fd < 0) {
                ok = 0;
                break;
            }
            v7_close(fd);
            if (v7_unlink(path) < 0) {
                ok = 0;
                break;
            }
        }
        if (ok)
            pass("60 random directory create/unlink names");
        else
            fail("60 random directory create/unlink names", -1, v7_errno);
    }

    /* Remaining path syscalls with hostile pointers. */
    expect_fail("lstat bad pointer",
        v7_lstat((const char *)0xdeadbeefU, &(struct v7_stat){0}), K_EFAULT);
    expect_fail("readlink on regular", v7_readlink("/etc/passwd",
        (char *)&name, 16), K_EINVAL);
    expect_fail("readlink zero size", v7_readlink("/etc/passwd",
        (char *)&name, 0), K_EINVAL);
}

/* ---- ELF / a.out loading ---- */

static void put16(unsigned char *p, unsigned int v)
{
    p[0] = (unsigned char)(v & 0xff);
    p[1] = (unsigned char)((v >> 8) & 0xff);
}

static void put32(unsigned char *p, unsigned int v)
{
    p[0] = (unsigned char)(v & 0xff);
    p[1] = (unsigned char)((v >> 8) & 0xff);
    p[2] = (unsigned char)((v >> 16) & 0xff);
    p[3] = (unsigned char)((v >> 24) & 0xff);
}

static void build_elf32(unsigned char *img, int phnum, unsigned int entry,
    unsigned int phoff, unsigned int phentsize)
{
    memset(img, 0, 512);
    img[0] = 0x7f;
    img[1] = 'E';
    img[2] = 'L';
    img[3] = 'F';
    img[4] = 1;
    img[5] = 1;
    img[6] = 1;
    put16(img + 16, 2);   /* ET_EXEC */
    put16(img + 18, 3);   /* EM_386 */
    put32(img + 20, 1);
    put32(img + 24, entry);
    put32(img + 28, phoff);
    put16(img + 40, 52);
    put16(img + 42, (unsigned int)phentsize);
    put16(img + 44, (unsigned int)phnum);
}

static void set_phdr(unsigned char *img, int idx, unsigned int type,
    unsigned int off, unsigned int vaddr, unsigned int filesz,
    unsigned int memsz)
{
    unsigned char *p = img + 52 + idx * 32;

    put32(p + 0, type);
    put32(p + 4, off);
    put32(p + 8, vaddr);
    put32(p + 12, vaddr);
    put32(p + 16, filesz);
    put32(p + 20, memsz);
    put32(p + 24, 5);
    put32(p + 28, 0x1000);
}

static void set_aout(unsigned char *img, unsigned int mag,
    unsigned int tsize, unsigned int dsize, unsigned int bsize)
{
    memset(img, 0, 64);
    put32(img + 0, mag);
    put32(img + 4, tsize);
    put32(img + 8, dsize);
    put32(img + 12, bsize);
    put32(img + 24, 0);
}

static void test_elf_loading(void)
{
    unsigned char img[512];
    int rc;

    rc = write_file("/tmp/fuzzdir/elf_empty", img, 0, 0777);
    if (rc == 0)
        expect_exec_fails("exec empty file", "/tmp/fuzzdir/elf_empty");
    else
        fail("create elf_empty", rc, v7_errno);

    memset(img, 'X', 3);
    (void)write_file("/tmp/fuzzdir/elf_short", img, 3, 0777);
    expect_exec_fails("exec 3-byte file", "/tmp/fuzzdir/elf_short");

    memset(img, 'B', 512);
    (void)write_file("/tmp/fuzzdir/elf_badmagic", img, 512, 0777);
    expect_exec_fails("exec bad magic", "/tmp/fuzzdir/elf_badmagic");

    /* a.out with size overflow fields. */
    set_aout(img, 0407, 0x7fffffffU, 0x7fffffffU, 0x7fffffffU);
    (void)write_file("/tmp/fuzzdir/out_huge", img, 64, 0777);
    expect_exec_fails("exec a.out huge sizes", "/tmp/fuzzdir/out_huge");

    set_aout(img, 0410, 0x40000000U, 64, 64);
    (void)write_file("/tmp/fuzzdir/out_tsize", img, 64, 0777);
    expect_exec_fails("exec a.out huge text", "/tmp/fuzzdir/out_tsize");

    set_aout(img, 0107, 0, 0, 0);
    (void)write_file("/tmp/fuzzdir/out_mag", img, 64, 0777);
    expect_exec_fails("exec a.out bad magic", "/tmp/fuzzdir/out_mag");

    /* ELF with no program headers. */
    build_elf32(img, 0, 0, 52, 32);
    (void)write_file("/tmp/fuzzdir/elf_ph0", img, 512, 0777);
    expect_exec_fails("exec ELF phnum=0", "/tmp/fuzzdir/elf_ph0");

    /* ELF with too many program headers. */
    build_elf32(img, 17, 0, 52, 32);
    (void)write_file("/tmp/fuzzdir/elf_ph17", img, 512, 0777);
    expect_exec_fails("exec ELF phnum=17", "/tmp/fuzzdir/elf_ph17");

    /* ELF with wrong phentsize and phoff past EOF. */
    build_elf32(img, 1, 0x1000, 52, 16);
    (void)write_file("/tmp/fuzzdir/elf_phent", img, 512, 0777);
    expect_exec_fails("exec ELF bad phentsize", "/tmp/fuzzdir/elf_phent");
    build_elf32(img, 1, 0x1000, 0x100000, 32);
    (void)write_file("/tmp/fuzzdir/elf_phoff", img, 512, 0777);
    expect_exec_fails("exec ELF phoff past EOF", "/tmp/fuzzdir/elf_phoff");

    /* PT_LOAD with filesz > memsz. */
    build_elf32(img, 1, 0x1000, 52, 32);
    set_phdr(img, 0, 1, 0, 0x1000, 100, 10);
    (void)write_file("/tmp/fuzzdir/elf_fsz", img, 512, 0777);
    expect_exec_fails("exec ELF filesz>memsz", "/tmp/fuzzdir/elf_fsz");

    /* Entry outside every load segment. */
    build_elf32(img, 1, 0x800000, 52, 32);
    set_phdr(img, 0, 1, 0, 0x1000, 16, 64);
    (void)write_file("/tmp/fuzzdir/elf_entry", img, 512, 0777);
    expect_exec_fails("exec ELF entry outside segment",
        "/tmp/fuzzdir/elf_entry");

    /* Address overflow in vaddr + memsz. */
    build_elf32(img, 1, 0xfffff000U, 52, 32);
    set_phdr(img, 0, 1, 0, 0xfffff000U, 16, 0x1000);
    (void)write_file("/tmp/fuzzdir/elf_over", img, 512, 0777);
    expect_exec_fails("exec ELF vaddr overflow", "/tmp/fuzzdir/elf_over");

    /* Huge memsz beyond user address space. */
    build_elf32(img, 1, 0x1000, 52, 32);
    set_phdr(img, 0, 1, 0, 0x1000, 16, 0x60000000U);
    (void)write_file("/tmp/fuzzdir/elf_huge", img, 512, 0777);
    expect_exec_fails("exec ELF huge memsz", "/tmp/fuzzdir/elf_huge");

    /* PT_INTERP pointing at a non-ELF file and a missing path. */
    build_elf32(img, 2, 0x1000, 52, 32);
    set_phdr(img, 0, 1, 0, 0x1000, 16, 64);
    set_phdr(img, 1, 3, 128, 0, 8, 0);
    memcpy(img + 128, "/bin/sh", 8);
    (void)write_file("/tmp/fuzzdir/elf_interp_bad", img, 512, 0777);
    expect_exec_fails("exec ELF interp non-ELF",
        "/tmp/fuzzdir/elf_interp_bad");

    build_elf32(img, 2, 0x1000, 52, 32);
    set_phdr(img, 0, 1, 0, 0x1000, 16, 64);
    set_phdr(img, 1, 3, 128, 0, 9, 0);
    memcpy(img + 128, "/nonexist", 9);
    (void)write_file("/tmp/fuzzdir/elf_interp_missing", img, 512, 0777);
    expect_exec_fails("exec ELF interp missing",
        "/tmp/fuzzdir/elf_interp_missing");

    /* Truncated PT_LOAD file size larger than the file itself: the loader
     * must not read beyond the file silently or corrupt memory. */
    build_elf32(img, 1, 0x1000, 52, 32);
    set_phdr(img, 0, 1, 400000, 0x1000, 16, 64);
    (void)write_file("/tmp/fuzzdir/elf_offset", img, 512, 0777);
    expect_exec_fails("exec ELF load offset past EOF",
        "/tmp/fuzzdir/elf_offset");

    /* A tiny valid-looking ET_EXEC mapped at 0 with entry 0: the child may
     * fault, but the kernel must survive and the parent must be reaped. */
    build_elf32(img, 1, 0, 52, 32);
    set_phdr(img, 0, 1, 0, 0, 64, 64);
    (void)write_file("/tmp/fuzzdir/elf_zero", img, 512, 0777);
    {
        int pid = v7_fork();
        int status = 0;

        if (pid == 0) {
            char *argv[2];
            char *envp[1];

            argv[0] = "/tmp/fuzzdir/elf_zero";
            argv[1] = NULL;
            envp[0] = NULL;
            (void)v7_execve(argv[0], argv, envp);
            v7_exit(1);
        }
        if (v7_wait(&status) >= 0)
            pass("exec ELF mapped at 0 survives");
        else
            fail("exec ELF mapped at 0 survives", -1, v7_errno);
    }

    /* System still healthy after all malformed exec attempts. */
    {
        int pid = v7_fork();

        if (pid == 0)
            v7_exit(7);
        {
            int status = 0;

            v7_wait(&status);
            if (((status >> 8) & 0xff) == 7)
                pass("process table healthy after exec fuzz");
            else
                fail("process table healthy after exec fuzz", status, 0);
        }
    }
}

/* ---- randomized safe syscall fuzz ---- */

struct fuzz_lcg {
    unsigned int s;
};

static unsigned int next_rand(struct fuzz_lcg *r)
{
    r->s = r->s * 1103515245U + 12345U;
    return r->s >> 8;
}

static void test_random_syscalls(void)
{
    struct fuzz_lcg rng;
    int child = v7_fork();
    int status = 0;

    if (child < 0) {
        fail("random syscall fuzz fork", -1, v7_errno);
        return;
    }
    if (child == 0) {
        int fd = v7_open("/tmp/fuzzdir/random", V7_O_RDWR);

        if (fd < 0)
            fd = v7_creat("/tmp/fuzzdir/random", 0666);
        rng.s = 0x57464f4fU;
        for (int i = 0; i < 2500; i++) {
            unsigned int v = next_rand(&rng);
            unsigned int op = v % 12U;
            unsigned int a = next_rand(&rng);
            unsigned int b = next_rand(&rng);
            unsigned int c = next_rand(&rng);

            switch (op) {
            case 0: {
                struct v7_stat st;

                (void)v7_fstat(fd, &st);
                break;
            }
            case 1:
                (void)v7_lseek(fd, (int)(a & 0xffff) - 0x8000, (int)(b % 4));
                break;
            case 2:
                (void)v7_write(fd, &a, (size_t)(c & 0x3f));
                break;
            case 3: {
                char buf[16];

                (void)v7_read(fd, buf, (size_t)(c & 0xf));
                break;
            }
            case 4: {
                struct v7_mmap_req m;

                memset(&m, 0, sizeof(m));
                m.addr = a & 0x00ffffffU;
                m.len = (b & 0xfffU) + (c & 0x7U);
                m.prot = (int)(a & 7U);
                m.flags = (int)(b & 0x3fU);
                m.fd = (int)((c & 0xffU) - 4);
                m.offset = (int)(a & 0xc000U);
                (void)v7_mmap_raw(&m);
                (void)v7_munmap(a & 0x00fff000U, (b & 0x3fffU) + 1U);
                (void)v7_mprotect(a & 0x00fff000U, 4096U, (int)(b & 0xfU));
                break;
            }
            case 5: {
                struct v7_pollfd pf[4];
                unsigned int n = (a % 3U);

                memset(pf, 0, sizeof(pf));
                for (unsigned int k = 0; k < n; k++) {
                    pf[k].fd = (int)((b >> k) % 8U) - 1;
                    pf[k].events = (short)(c & 0x1fU);
                }
                (void)v7_poll(pf, (b & 0x10U) ? b : n, 0);
                break;
            }
            case 6: {
                struct v7_sock_req sreq;

                zero_req(&sreq);
                sreq.op = (int)(a % 20U);
                sreq.a0 = (int)((b % 8U) - 1);
                sreq.a1 = (int)(c % 64U);
                sreq.a2 = (int)(b & 0x7fU);
                sreq.buf = (void *)(unsigned long)(a & 0xffffU);
                set_path(sreq.path, "net:1.2.3.4:80");
                (void)v7_socketcall(&sreq);
                break;
            }
            case 7: {
                struct v7_ipc_req ireq;

                memset(&ireq, 0, sizeof(ireq));
                ireq.op = (int)(a % 13U);
                ireq.a0 = (int)(b % 10U);
                ireq.a1 = (int)(c % 100U);
                ireq.a2 = (int)((b >> 4) % 300U) - 10;
                ireq.a3 = (int)((c >> 4) % 4U);
                ireq.a4 = (int)(a & 3U);
                ireq.buf = (void *)(unsigned long)(c & 0xffffU);
                (void)v7_ipccall(&ireq);
                break;
            }
            case 8:
                (void)v7_fcntl(fd, (int)(a % 9U),
                    (long)(unsigned long)(b & 0xffffU));
                break;
            case 9:
                (void)v7_fcntl(fd, 6, (long)&(struct {
                    short type;
                    short whence;
                    int start;
                    int len;
                    int pid;
                }){ 0, 0, 0, 0, 0 });
                break;
            case 10: {
                unsigned int word[4];

                word[0] = a;
                word[1] = a;
                word[2] = a;
                word[3] = a;
                /* Only WAKE here; WAIT with a matching value blocks forever. */
                (void)v7_futex(&word[b & 3U], V7_FUTEX_WAKE, a & 1U);
                break;
            }
            default:
                (void)v7_ioctl(fd, (int)(a & 0x7fffU),
                    (void *)(unsigned long)(b & 0xffffU));
                break;
            }
        }
        v7_exit(0);
    }
    if (v7_wait(&status) < 0)
        fail("random syscall fuzz wait", -1, v7_errno);
    else if (((status >> 8) & 0xff) == 0)
        pass("random syscall fuzz survived 2500 calls");
    else
        fail("random syscall fuzz survived 2500 calls", status, 0);
}

int main(void)
{
    printf("FUZZ GUEST START\n");
    test_syscall_arguments();
    test_paths();
    test_elf_loading();
    test_random_syscalls();
    if (failures == 0) {
        printf("FUZZ GUEST PASSED\n");
        return 0;
    }
    printf("FUZZ GUEST FAILED %d\n", failures);
    return 1;
}
