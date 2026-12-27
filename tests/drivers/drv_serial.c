/* ReUnix project code; not part of original Research Unix V7.
 * Guest test for the 8250 serial driver (/dev/sr0, char major 3): tty
 * parameter validation, invalid minor and missing-UART handling, and
 * oversized writes. */

#include "v7_sys.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define V7_EINVAL 22
#define V7_ENXIO 6
#define V7_ENOTTY 25

#define TIOCGETP 0x7408
#define TIOCSETP 0x7409

struct v7_ttiocb {
    signed char ispeed;
    signed char ospeed;
    char erase;
    char kill;
    int flags;
};

static int failures = 0;

static void check(int cond, const char *what)
{
    if (cond) {
        printf("ok   %s\n", what);
    } else {
        printf("FAIL %s\n", what);
        failures++;
    }
}

int main(void)
{
    struct v7_ttiocb params;
    char big[1024];
    int fd;
    int n;
    int rc;
    int i;

    fd = v7_open("/dev/sr0", V7_O_RDWR);
    printf("SERIAL open_fd=%d\n", fd);
    check(fd >= 0, "open /dev/sr0");
    if (fd < 0) {
        printf("REUNIX_DRV_SERIAL_FAIL\n");
        return 1;
    }

    memset(&params, 0, sizeof(params));
    rc = v7_ioctl(fd, TIOCGETP, &params);
    printf("SERIAL_GETP rc=%d ispeed=%d ospeed=%d\n",
           rc, (int)params.ispeed, (int)params.ospeed);
    check(rc == 0 && params.ispeed == 13 && params.ospeed == 13,
          "TIOCGETP reports default 9600 bps speed index");

    v7_errno = 0;
    rc = v7_ioctl(fd, 0x1234, &params);
    printf("SERIAL_BAD_IOCTL rc=%d errno=%d\n", rc, v7_errno);
    check(rc < 0 && v7_errno == V7_ENOTTY, "unknown serial ioctl returns ENOTTY");

    params.ispeed = 127;
    params.ospeed = 127;
    v7_errno = 0;
    rc = v7_ioctl(fd, TIOCSETP, &params);
    printf("SERIAL_SETP_HIGH rc=%d errno=%d\n", rc, v7_errno);
    check(rc < 0 && v7_errno == V7_EINVAL,
          "TIOCSETP rejects out-of-range speed index 127");
    params.ispeed = -1;
    params.ospeed = -1;
    v7_errno = 0;
    rc = v7_ioctl(fd, TIOCSETP, &params);
    printf("SERIAL_SETP_NEG rc=%d errno=%d\n", rc, v7_errno);
    check(rc < 0 && v7_errno == V7_EINVAL,
          "TIOCSETP rejects negative speed index");
    memset(&params, 0, sizeof(params));
    rc = v7_ioctl(fd, TIOCGETP, &params);
    printf("SERIAL_GETP_AFTER_BAD rc=%d ispeed=%d\n", rc, (int)params.ispeed);
    check(rc == 0 && params.ispeed == 13,
          "invalid speed request leaves the current speed unchanged");

    memset(&params, 0, sizeof(params));
    params.ispeed = 14;
    params.ospeed = 14;
    rc = v7_ioctl(fd, TIOCSETP, &params);
    check(rc == 0, "TIOCSETP accepts speed index 14 (19200 bps)");
    memset(&params, 0, sizeof(params));
    rc = v7_ioctl(fd, TIOCGETP, &params);
    check(rc == 0 && params.ispeed == 14, "speed 14 readback matches");
    memset(&params, 0, sizeof(params));
    params.ispeed = 13;
    params.ospeed = 13;
    rc = v7_ioctl(fd, TIOCSETP, &params);
    check(rc == 0, "TIOCSETP restores speed index 13");

    /* Oversized write: the tty layer must drain all 1024 bytes. */
    for (i = 0; i < (int)sizeof(big); i++) {
        big[i] = 'x';
    }
    big[sizeof(big) - 1] = '\n';
    n = (int)v7_write(fd, big, sizeof(big));
    printf("SERIAL_BIG_WRITE n=%d\n", n);
    check(n == (int)sizeof(big), "1024-byte write to /dev/sr0 succeeds");
    n = (int)v7_write(fd, big, 0);
    check(n == 0, "zero-length serial write returns 0");

    /* Minor 2 has no UART: open must fail with ENXIO. */
    v7_unlink("/tmp_tty2");
    rc = v7_mknod("/tmp_tty2", 020666, (3 << 8) | 2);
    check(rc == 0, "mknod out-of-range serial minor 2");
    if (rc == 0) {
        v7_errno = 0;
        n = v7_open("/tmp_tty2", V7_O_RDWR);
        printf("SERIAL_BAD_MINOR fd=%d errno=%d\n", n, v7_errno);
        check(n < 0 && v7_errno == V7_ENXIO,
              "open of serial minor 2 returns ENXIO");
        v7_unlink("/tmp_tty2");
    }

    /* Minor 1 (COM2) is not present in the QEMU PC profile: the driver must
     * not hang or fault when software accesses the missing UART. */
    v7_unlink("/tmp_tty1");
    rc = v7_mknod("/tmp_tty1", 020666, (3 << 8) | 1);
    check(rc == 0, "mknod COM2 minor 1");
    if (rc == 0) {
        int fd1 = v7_open("/tmp_tty1", V7_O_RDWR);
        printf("SERIAL_COM2 open_fd=%d\n", fd1);
        check(fd1 >= 0, "open COM2 node succeeds with no UART attached");
        if (fd1 >= 0) {
            n = (int)v7_write(fd1, "com2test\n", 9);
            printf("SERIAL_COM2_WRITE n=%d\n", n);
            check(n == 9, "write to absent COM2 does not hang");
            check(v7_close(fd1) == 0, "close COM2 node succeeds");
        }
        v7_unlink("/tmp_tty1");
    }

    v7_close(fd);

    if (failures == 0) {
        printf("REUNIX_DRV_SERIAL_OK\n");
        return 0;
    }
    printf("REUNIX_DRV_SERIAL_FAIL failures=%d\n", failures);
    return 1;
}
