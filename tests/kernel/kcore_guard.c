/* ReUnix project code; not part of original Research Unix V7.
 * Guest-side kernel-core regression checks: exception-to-signal mapping,
 * signal delivery, syscall error path, nofault copy EFAULT, and byte-exact
 * copyin/copyout through the 6-byte tty struct tc ioctl.
 * Run inside ReUnix by tests/kernel/run-qemu-kcore-test.sh. */

#include "v7_sys.h"

static int failures;

static void wstr(const char *s)
{
    int n = 0;
    while (s[n] != '\0')
        n++;
    v7_write(1, s, n);
}

static void wnum(int v)
{
    char tmp[16];
    char out[2];
    int i = 0;

    if (v < 0) {
        wstr("-");
        v = -v;
    }
    if (v == 0) {
        wstr("0");
        return;
    }
    while (v > 0) {
        tmp[i++] = (char)('0' + v % 10);
        v /= 10;
    }
    while (i > 0) {
        out[0] = tmp[--i];
        out[1] = '\0';
        wstr(out);
    }
}

static void pass(const char *label)
{
    wstr("PASS ");
    wstr(label);
    wstr("\n");
}

static void fail(const char *label, int got, int want)
{
    wstr("FAIL ");
    wstr(label);
    wstr(" got=");
    wnum(got);
    wstr(" want=");
    wnum(want);
    wstr("\n");
    failures++;
}

__asm__(
".globl raw_bad_syscall\n"
"raw_bad_syscall:\n"
"  mov $55, %eax\n"
"  int $0x30\n"
"  jc 1f\n"
"  xor %eax, %eax\n"
"  ret\n"
"1:\n"
"  mov $1, %eax\n"
"  ret\n"
".globl raw_signal\n"
"raw_signal:\n"
"  mov $48, %eax\n"
"  int $0x30\n"
"  ret\n"
".globl raw_kill\n"
"raw_kill:\n"
"  mov $37, %eax\n"
"  int $0x30\n"
"  ret\n"
);
extern int raw_bad_syscall(void);
extern int raw_signal(int sig, void (*handler)(void));
extern int raw_kill(int pid, int sig);

static volatile int sig_seen;

static void sig_handler(void)
{
    sig_seen++;
}

static volatile int arg_sig_seen;
static volatile int arg_sig_value;

static void arg_sig_handler(int sig)
{
    arg_sig_value = sig;
    arg_sig_seen++;
}

static void child_fault(int kind)
{
    v7_chdir("/tmp");
    switch (kind) {
    case 0: /* divide error -> SIGFPT */
        __asm__ volatile("xorl %%edx,%%edx\n\t"
                         "movl $1,%%eax\n\t"
                         "xorl %%ecx,%%ecx\n\t"
                         "divl %%ecx"
                         :
                         :
                         : "eax", "ecx", "edx");
        break;
    case 1: /* invalid opcode -> SIGINS */
        __asm__ volatile(".byte 0x0f, 0x0b");
        break;
    case 2: /* page fault below user space -> SIGSEG */
    {
        volatile int *p = (volatile int *)0xdeadbeef;
        int v = *p;
        (void)v;
        break;
    }
    case 3: /* page fault above 64 MiB -> SIGSEG */
    {
        volatile int *p = (volatile int *)0x7ff00000;
        int v = *p;
        (void)v;
        break;
    }
    case 4: /* privileged int 0x0d gate -> #GP -> SIGBUS */
        __asm__ volatile("int $0x0d");
        break;
    case 5: /* privileged cli -> #GP -> SIGBUS */
        __asm__ volatile("cli");
        break;
    }
    v7_exit(77);
}

static void expect_signal(const char *label, int kind, int want_sig)
{
    int pid = v7_fork();
    int st = 0;
    int r;
    int got;

    if (pid == 0)
        child_fault(kind);
    r = v7_wait(&st);
    got = st & 0x7f;
    if (r == pid && got == want_sig)
        pass(label);
    else
        fail(label, got, want_sig);
}

static void check_tty_copy(void)
{
    unsigned char orig[6];
    unsigned char want[6];
    unsigned char got[6];
    int i;
    int ok = 1;

    for (i = 0; i < 6; i++) {
        orig[i] = 0xaa;
        want[i] = 0x55;
        got[i] = 0x55;
    }
    if (v7_ioctl(0, 0x7412, orig) != 0) {
        fail("tty-getc-orig", v7_errno, 0);
        return;
    }
    want[0] = 0x01;
    want[1] = 0x02;
    want[2] = 0x03;
    want[3] = 0x04;
    want[4] = 0x05;
    want[5] = 0x06;
    if (v7_ioctl(0, 0x7411, want) != 0) {
        fail("tty-setc", v7_errno, 0);
        return;
    }
    if (v7_ioctl(0, 0x7412, got) != 0) {
        fail("tty-getc", v7_errno, 0);
        return;
    }
    for (i = 0; i < 6; i++) {
        if (got[i] != want[i])
            ok = 0;
    }
    if (ok)
        pass("tty-ioctl-6byte-copyin-copyout");
    else
        fail("tty-ioctl-6byte-copyin-copyout", got[5], want[5]);
    v7_ioctl(0, 0x7411, orig);
}

int main(void)
{
    int fd;
    int rc;

    v7_chdir("/tmp");

    check_tty_copy();

    fd = v7_open("/etc/motd", V7_O_RDONLY);
    if (fd < 0) {
        fail("open-motd", v7_errno, 0);
    } else {
        v7_errno = 0;
        rc = v7_read(fd, (void *)0xdeadbeef, 4);
        if (rc == -1 && v7_errno == 14)
            pass("bad-user-pointer-efault");
        else
            fail("bad-user-pointer-efault", rc, -1);
        v7_close(fd);
    }

    rc = raw_bad_syscall();
    if (rc == 1)
        pass("invalid-syscall-einval");
    else
        fail("invalid-syscall-einval", rc, 1);

    sig_seen = 0;
    raw_signal(2, sig_handler);
    raw_kill(v7_getpid(), 2);
    if (sig_seen == 1)
        pass("signal-handler-delivery");
    else
        fail("signal-handler-delivery", sig_seen, 1);

    arg_sig_seen = 0;
    arg_sig_value = 0;
    if (v7_signal(2, (int)&arg_sig_handler) < 0) {
        fail("signal-dispatch-signo", -1, 0);
    } else {
        raw_kill(v7_getpid(), 2);
        if (arg_sig_seen == 1 && arg_sig_value == 2)
            pass("signal-dispatch-signo");
        else
            fail("signal-dispatch-signo",
                arg_sig_seen * 10 + arg_sig_value, 12);
    }

    expect_signal("divide-error-sigfpt", 0, 8);
    expect_signal("invalid-opcode-sigins", 1, 4);
    expect_signal("page-fault-low-sigseg", 2, 11);
    expect_signal("page-fault-high-sigseg", 3, 11);
    expect_signal("general-protection-sigbus", 4, 10);
    expect_signal("privileged-cli-sigbus", 5, 10);

    if (failures == 0)
        wstr("KCORE_GUARD_PASSED\n");
    else
        wstr("KCORE_GUARD_FAILED\n");
    return failures == 0 ? 0 : 1;
}
