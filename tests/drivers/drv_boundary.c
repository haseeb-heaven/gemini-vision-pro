/* ReUnix project code; not part of original Research Unix V7.
 * Error-injection and boundary test for char devices: invalid descriptors,
 * unknown ioctls, bad user pointers, read-only disk writes, out-of-range
 * block access and zero-length keyboard/mouse reads. */

#include "v7_sys.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "reunix/v7_devices.h"

#define V7_EBADF 9
#define V7_EIO 5
#define V7_EFAULT 14
#define V7_EINVAL 22

static int failures = 0;

static void check(int cond, const char *what)
{
    if (cond) {
        printf("ok   %s\n", what);
    } else {
        printf("FAIL %s (errno=%d)\n", what, v7_errno);
        failures++;
    }
}

int main(void)
{
    char buf[512];
    int fd;
    int r;

    memset(buf, 0, sizeof(buf));

    v7_errno = 0;
    r = (int)v7_read(999, buf, 16);
    check(r < 0 && v7_errno == V7_EBADF, "read invalid fd -> EBADF");
    v7_errno = 0;
    r = (int)v7_write(999, buf, 16);
    check(r < 0 && v7_errno == V7_EBADF, "write invalid fd -> EBADF");
    v7_errno = 0;
    r = v7_ioctl(999, REUNIX_FB_IOCTL_GET_INFO, buf);
    check(r < 0 && v7_errno == V7_EBADF, "ioctl invalid fd -> EBADF");
    v7_errno = 0;
    r = (int)v7_lseek(999, 0, 0);
    check(r < 0 && v7_errno == V7_EBADF, "lseek invalid fd -> EBADF");

    fd = v7_open("/dev/fb0", V7_O_RDWR);
    check(fd >= 0, "open /dev/fb0");
    if (fd >= 0) {
        struct reunix_fb_info info;

        memset(&info, 0, sizeof(info));
        v7_errno = 0;
        r = v7_ioctl(fd, 0xdead, &info);
        check(r < 0, "fb0 unknown ioctl rejected");
        v7_errno = 0;
        r = v7_ioctl(fd, REUNIX_FB_IOCTL_GET_TIME_INFO, (void *)0x7ffffff0UL);
        check(r < 0 && v7_errno == V7_EFAULT,
              "fb0 GET_TIME_INFO bad pointer -> EFAULT");
        v7_errno = 0;
        r = v7_ioctl(fd, REUNIX_FB_IOCTL_GET_INFO, (void *)0x7ffffff0UL);
        check(r < 0 && v7_errno == V7_EFAULT,
              "fb0 GET_INFO bad pointer -> EFAULT");
        v7_errno = 0;
        r = v7_ioctl(fd, REUNIX_FB_IOCTL_BLIT_RECT, (void *)0x7ffffff0UL);
        check(r < 0 && v7_errno == V7_EFAULT,
              "fb0 BLIT bad pointer -> EFAULT");
        v7_close(fd);
    }

    fd = v7_open("/dev/rmd0", V7_O_RDWR);
    check(fd >= 0, "open /dev/rmd0");
    if (fd >= 0) {
        v7_lseek(fd, 0, 0);
        r = (int)v7_read(fd, buf, 0);
        check(r == 0, "md0 zero-length read returns 0");
        v7_lseek(fd, 1 << 30, 0);
        v7_errno = 0;
        r = (int)v7_read(fd, buf, sizeof(buf));
        check(r < 0 && v7_errno == V7_EIO, "md0 far read -> EIO");
        v7_errno = 0;
        r = (int)v7_write(fd, buf, 512);
        check(r < 0 && v7_errno == V7_EIO, "md0 far write -> EIO");
        v7_close(fd);
    }

    fd = v7_open("/dev/hd0", V7_O_RDONLY);
    check(fd >= 0, "open /dev/hd0 read-only");
    if (fd >= 0) {
        v7_errno = 0;
        r = (int)v7_write(fd, buf, 512);
        check(r < 0, "hd0 write on read-only fd rejected");
        v7_errno = 0;
        r = v7_ioctl(fd, 0xdead, buf);
        check(r < 0, "hd0 invalid ioctl rejected");
        v7_close(fd);
    }

    fd = v7_open("/dev/kbd", V7_O_RDONLY);
    check(fd >= 0, "open /dev/kbd");
    if (fd >= 0) {
        v7_errno = 0;
        r = (int)v7_read(fd, buf, 0);
        check(r == 0, "kbd zero-length read returns 0");
        v7_errno = 0;
        r = v7_ioctl(fd, 0xdead, buf);
        check(r < 0, "kbd invalid ioctl rejected");
        v7_close(fd);
    }

    fd = v7_open("/dev/mouse", V7_O_RDONLY);
    check(fd >= 0, "open /dev/mouse");
    if (fd >= 0) {
        v7_errno = 0;
        r = (int)v7_read(fd, buf, 0);
        check(r == 0, "mouse zero-length read returns 0");
        v7_errno = 0;
        r = v7_ioctl(fd, 0xdead, buf);
        check(r < 0, "mouse invalid ioctl rejected");
        v7_close(fd);
    }

    fd = v7_open("/dev/console", V7_O_RDWR);
    if (fd >= 0) {
        v7_errno = 0;
        r = v7_ioctl(fd, 0xdead, buf);
        check(r < 0, "console invalid ioctl rejected");
        v7_close(fd);
    } else {
        printf("skip console (not openable)\n");
    }

    if (failures != 0) {
        printf("REUNIX_DRV_BOUNDARY_FAIL failures=%d\n", failures);
        return 1;
    }
    printf("REUNIX_DRV_BOUNDARY_OK\n");
    return 0;
}
