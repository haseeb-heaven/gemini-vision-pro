/* ReUnix project code; not part of original Research Unix V7.
 * Missing-device fault injection for /dev/fb0: with no Bochs/QEMU VGA PCI
 * device (QEMU -vga none) open must fail cleanly with ENXIO. */

#include "v7_sys.h"
#include <stdint.h>
#include <stdio.h>
#include "reunix/v7_devices.h"

#define V7_ENXIO 6

int main(void)
{
    struct reunix_fb_info info;
    int fd;
    int rc;

    v7_errno = 0;
    fd = v7_open("/dev/fb0", V7_O_RDWR);
    printf("FB_MISSING open_fd=%d errno=%d\n", fd, v7_errno);
    if (fd >= 0) {
        v7_errno = 0;
        rc = v7_ioctl(fd, REUNIX_FB_IOCTL_GET_INFO, &info);
        printf("FB_MISSING ioctl rc=%d errno=%d\n", rc, v7_errno);
        v7_close(fd);
        printf("REUNIX_DRV_FB_MISSING_FAIL unexpectedly opened\n");
        return 1;
    }
    if (v7_errno != V7_ENXIO) {
        printf("REUNIX_DRV_FB_MISSING_FAIL errno=%d\n", v7_errno);
        return 1;
    }
    printf("REUNIX_DRV_FB_MISSING_OK\n");
    return 0;
}
