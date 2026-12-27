/* ReUnix project code; not part of original Research Unix V7.
 * Guest test for /dev/fb0 (char major 8): framebuffer geometry, blit/write,
 * pointer validation, memory/time/CPU ioctls and PIT tick timing. */

#include "v7_sys.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "reunix/v7_devices.h"

#define V7_EFAULT 14
#define V7_EINVAL 22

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
    struct reunix_fb_info info;
    struct reunix_mem_info minfo;
    struct reunix_time_info tinfo;
    struct reunix_cpu_stat cstat;
    struct reunix_fb_blit blit;
    static uint32_t pixels[64 * 64];
    uint32_t pixel = 0x00112233U;
    int fd;
    int rc;
    int n;
    int i;
    int32_t before;
    int32_t after;

    fd = v7_open("/dev/fb0", V7_O_RDWR);
    if (fd < 0) {
        printf("FAIL open /dev/fb0 errno=%d\n", v7_errno);
        printf("REUNIX_DRV_FB_FAIL\n");
        return 1;
    }

    memset(&info, 0, sizeof(info));
    rc = v7_ioctl(fd, REUNIX_FB_IOCTL_GET_INFO, &info);
    printf("FBINFO rc=%d width=%u height=%u pitch=%u bpp=%u phys=0x%08x\n",
           rc, info.width, info.height, info.pitch, info.bpp, info.phys_addr);
    check(rc == 0, "GET_INFO returns 0");
    check(info.width == 1280U, "framebuffer width 1280");
    check(info.height == 720U, "framebuffer height 720");
    check(info.bpp == 32U, "framebuffer bpp 32");
    check(info.pitch == info.width * 4U, "framebuffer pitch = width * 4");
    check(info.phys_addr != 0U, "framebuffer PCI BAR0 discovered");

    memset(&minfo, 0, sizeof(minfo));
    rc = v7_ioctl(fd, REUNIX_FB_IOCTL_GET_MEM_INFO, &minfo);
    printf("FB_MEM rc=%d page_size=%u detected=%u usable=%u free=%u used=%u reserved=%u\n",
           rc, minfo.page_size, minfo.detected_pages, minfo.usable_pages,
           minfo.free_pages, minfo.used_pages, minfo.reserved_pages);
    check(rc == 0 && minfo.page_size == 4096U && minfo.usable_pages > 0U,
          "GET_MEM_INFO reports 4 KiB pages and usable memory");

    memset(&tinfo, 0, sizeof(tinfo));
    rc = v7_ioctl(fd, REUNIX_FB_IOCTL_GET_TIME_INFO, &tinfo);
    printf("FB_TIME rc=%d utc=%u rtc_valid=%u\n", rc, tinfo.utc_epoch, tinfo.rtc_valid);
    check(rc == 0 && tinfo.rtc_valid == 1U, "GET_TIME_INFO reports RTC valid");
    before = v7_time(0);
    check((int32_t)tinfo.utc_epoch + 5 >= before && before + 5 >= (int32_t)tinfo.utc_epoch,
          "RTC UTC epoch matches kernel time()");

    memset(&cstat, 0, sizeof(cstat));
    rc = v7_ioctl(fd, REUNIX_FB_IOCTL_GET_CPU_STAT, &cstat);
    printf("FB_CPU rc=%d hz=%u uptime=%u\n", rc, cstat.hz, cstat.uptime_seconds);
    check(rc == 0 && cstat.hz == 60U, "GET_CPU_STAT reports HZ=60");

    /* User pointer validation: copyout to an address past the 64 MiB user VA
     * limit and to NULL must fail with EFAULT rather than fault the kernel. */
    v7_errno = 0;
    rc = v7_ioctl(fd, REUNIX_FB_IOCTL_GET_INFO, (void *)0x3ffffff0UL);
    printf("BADPTR_HIGH rc=%d errno=%d\n", rc, v7_errno);
    check(rc < 0 && v7_errno == V7_EFAULT, "GET_INFO rejects out-of-range user pointer");

    v7_errno = 0;
    rc = v7_ioctl(fd, REUNIX_FB_IOCTL_BLIT_RECT, (void *)0x3ffffff0UL);
    printf("BADPTR_CTL rc=%d errno=%d\n", rc, v7_errno);
    check(rc < 0 && v7_errno == V7_EFAULT, "BLIT_RECT rejects out-of-range control pointer");

    for (i = 0; i < 64 * 64; i++) {
        pixels[i] = (uint32_t)(0xff000000U | (uint32_t)(i & 0xffff));
    }
    blit.x = 0;
    blit.y = 0;
    blit.width = 64U;
    blit.height = 64U;
    blit.src_stride_pixels = 64U;
    blit.pixels = pixels;
    rc = v7_ioctl(fd, REUNIX_FB_IOCTL_BLIT_RECT, &blit);
    printf("BLIT rc=%d\n", rc);
    check(rc == 0, "BLIT_RECT 64x64 succeeds");

    /* Known 32bpp color (0x00123456: B=0x56, G=0x34, R=0x12) at (10,10) so
     * the host can verify the pixel format from a QMP screendump. */
    for (i = 0; i < 16; i++) {
        pixels[i] = 0x00123456U;
    }
    blit.x = 10;
    blit.y = 10;
    blit.width = 4U;
    blit.height = 4U;
    blit.src_stride_pixels = 4U;
    blit.pixels = pixels;
    rc = v7_ioctl(fd, REUNIX_FB_IOCTL_BLIT_RECT, &blit);
    printf("BLIT_COLOR rc=%d\n", rc);
    check(rc == 0, "BLIT_RECT color block succeeds");
    printf("FB_FRAME_READY\n");
    {
        int32_t hold = v7_time(0) + 6;
        while (v7_time(0) < hold) {
            /* keep the framebuffer mode active for the host screendump */
        }
    }

    blit.x = -16;
    blit.y = -16;
    blit.width = 64U;
    blit.height = 64U;
    blit.src_stride_pixels = 64U;
    rc = v7_ioctl(fd, REUNIX_FB_IOCTL_BLIT_RECT, &blit);
    printf("BLIT_CLIP rc=%d\n", rc);
    check(rc == 0, "BLIT_RECT with negative origin clips without faulting");

    blit.pixels = (const uint32_t *)(uintptr_t)0x03fffff0U;
    blit.x = 0;
    blit.y = 0;
    blit.width = 64U;
    blit.height = 64U;
    blit.src_stride_pixels = 64U;
    v7_errno = 0;
    rc = v7_ioctl(fd, REUNIX_FB_IOCTL_BLIT_RECT, &blit);
    printf("BLIT_BADPTR rc=%d errno=%d\n", rc, v7_errno);
    check(rc < 0 && v7_errno == V7_EFAULT, "BLIT_RECT rejects out-of-range pixel pointer");

    blit.pixels = pixels;
    blit.width = 0U;
    blit.src_stride_pixels = 64U;
    v7_errno = 0;
    rc = v7_ioctl(fd, REUNIX_FB_IOCTL_BLIT_RECT, &blit);
    printf("BLIT_ZERO rc=%d errno=%d\n", rc, v7_errno);
    check(rc < 0 && v7_errno == V7_EINVAL, "BLIT_RECT rejects zero width");

    rc = (int)v7_write(fd, &pixel, sizeof(pixel));
    printf("FBWRITE rc=%d\n", rc);
    check(rc == (int)sizeof(pixel), "write() 4 bytes to /dev/fb0");

    /* A second process opening and closing /dev/fb0 must not disable the
     * framebuffer for the first process. */
    {
        int pid = v7_fork();
        if (pid == 0) {
            int fd2 = v7_open("/dev/fb0", V7_O_RDWR);
            if (fd2 >= 0) {
                v7_close(fd2);
            }
            v7_exit(0);
        } else if (pid > 0) {
            int st = 0;
            v7_wait(&st);
        }
        memset(&info, 0, sizeof(info));
        v7_errno = 0;
        rc = v7_ioctl(fd, REUNIX_FB_IOCTL_GET_INFO, &info);
        printf("FB_REOPEN_INFO rc=%d errno=%d width=%u\n", rc, v7_errno, info.width);
        check(rc == 0 && info.width == 1280U,
              "framebuffer stays open after another process closes");
    }

    /* PIT tick timing: 180 ticks at HZ=60 should take about 3 seconds. */
    before = v7_time(0);
    for (i = 0; i < 180; i++) {
        (void)v7_ioctl(fd, REUNIX_FB_IOCTL_WAIT_TICK, (void *)1);
    }
    after = v7_time(0);
    printf("WAIT_TICK 180 ticks elapsed=%d s\n", (int)(after - before));
    check((after - before) >= 2 && (after - before) <= 5, "180 timer ticks take ~3 seconds");

    before = v7_time(0);
    (void)v7_ioctl(fd, REUNIX_FB_IOCTL_WAIT_TICK, (void *)0);
    after = v7_time(0);
    printf("WAIT_TICK6 6 ticks elapsed=%d s\n", (int)(after - before));
    check((after - before) >= 0 && (after - before) <= 1, "6-tick WAIT_TICK returns within 1 s");

    /* Boundary and error-injection coverage. */
    {
        struct reunix_fb_mode_list modes;
        struct reunix_fb_mode bad_mode;
        int32_t fb_bytes;
        uint32_t tail = 0x00abcdefU;

        memset(&modes, 0, sizeof(modes));
        v7_errno = 0;
        rc = v7_ioctl(fd, REUNIX_FB_IOCTL_GET_MODES, &modes);
        printf("FB_MODES rc=%d count=%u\n", rc, modes.count);
        check(rc == 0 && modes.count >= 1U && modes.count <= REUNIX_FB_MODE_MAX,
              "GET_MODES returns a bounded mode list");

        v7_errno = 0;
        rc = v7_ioctl(fd, REUNIX_FB_IOCTL_GET_MODES, (void *)0x3ffffff0UL);
        printf("FB_MODES_BADPTR rc=%d errno=%d\n", rc, v7_errno);
        check(rc < 0 && v7_errno == V7_EFAULT, "GET_MODES rejects bad user pointer");

        bad_mode.width = 999U;
        bad_mode.height = 999U;
        bad_mode.bpp = 32U;
        v7_errno = 0;
        rc = v7_ioctl(fd, REUNIX_FB_IOCTL_SET_MODE, &bad_mode);
        printf("FB_SET_MODE_BAD rc=%d errno=%d\n", rc, v7_errno);
        check(rc < 0 && v7_errno == V7_EINVAL, "SET_MODE rejects unsupported mode");

        {
            int fd2 = v7_open("/dev/fb0", V7_O_RDWR);
            check(fd2 >= 0, "second open of /dev/fb0 succeeds");
            if (fd2 >= 0) {
                v7_close(fd2);
            }
            memset(&info, 0, sizeof(info));
            v7_errno = 0;
            rc = v7_ioctl(fd, REUNIX_FB_IOCTL_GET_INFO, &info);
            printf("FB_DUP_CLOSE rc=%d errno=%d width=%u\n", rc, v7_errno, info.width);
            check(rc == 0 && info.width == 1280U,
                  "closing a duplicate fd keeps the framebuffer open");
        }

        blit.pixels = pixels;
        blit.x = 0;
        blit.y = 0;
        blit.height = 4U;
        blit.src_stride_pixels = 64U;
        blit.width = 0xffffffffU;
        v7_errno = 0;
        rc = v7_ioctl(fd, REUNIX_FB_IOCTL_BLIT_RECT, &blit);
        printf("BLIT_WIDTH_MAX rc=%d errno=%d\n", rc, v7_errno);
        check(rc < 0 && v7_errno == V7_EINVAL, "BLIT_RECT rejects 0xffffffff width");

        blit.width = 70000U;
        v7_errno = 0;
        rc = v7_ioctl(fd, REUNIX_FB_IOCTL_BLIT_RECT, &blit);
        printf("BLIT_WIDTH_BIG rc=%d errno=%d\n", rc, v7_errno);
        check(rc < 0 && v7_errno == V7_EINVAL, "BLIT_RECT rejects width over 65535");

        blit.width = 4U;
        blit.height = 70000U;
        v7_errno = 0;
        rc = v7_ioctl(fd, REUNIX_FB_IOCTL_BLIT_RECT, &blit);
        printf("BLIT_HEIGHT_BIG rc=%d errno=%d\n", rc, v7_errno);
        check(rc < 0 && v7_errno == V7_EINVAL, "BLIT_RECT rejects height over 65535");

        blit.pixels = pixels;
        blit.x = 100;
        blit.y = 100;
        blit.width = 4U;
        blit.height = 4U;
        blit.src_stride_pixels = 3U;
        v7_errno = 0;
        rc = v7_ioctl(fd, REUNIX_FB_IOCTL_BLIT_RECT, &blit);
        printf("BLIT_STRIDE_SHORT rc=%d errno=%d\n", rc, v7_errno);
        check(rc < 0 && v7_errno == V7_EINVAL, "BLIT_RECT rejects short stride");

        blit.src_stride_pixels = 4U;
        blit.x = 1278;
        blit.y = 718;
        blit.width = 4U;
        blit.height = 4U;
        rc = v7_ioctl(fd, REUNIX_FB_IOCTL_BLIT_RECT, &blit);
        printf("BLIT_EDGE rc=%d\n", rc);
        check(rc == 0, "BLIT_RECT at bottom-right edge clips without faulting");

        blit.x = 0x7fffffff;
        blit.y = 0x7fffffff;
        rc = v7_ioctl(fd, REUNIX_FB_IOCTL_BLIT_RECT, &blit);
        printf("BLIT_FAR_RIGHT rc=%d\n", rc);
        check(rc == 0, "BLIT_RECT with INT32_MAX origin clips to nothing");

        blit.x = (int)0x80000000U;
        blit.y = (int)0x80000000U;
        rc = v7_ioctl(fd, REUNIX_FB_IOCTL_BLIT_RECT, &blit);
        printf("BLIT_FAR_LEFT rc=%d\n", rc);
        check(rc == 0, "BLIT_RECT with INT32_MIN origin clips to nothing");

        fb_bytes = (int32_t)(info.width * info.height * 4U);
        v7_lseek(fd, fb_bytes - 2, 0);
        n = (int)v7_write(fd, &tail, sizeof(tail));
        printf("FBWRITE_PARTIAL n=%d\n", n);
        check(n == 2, "write at framebuffer end returns clipped count");

        v7_lseek(fd, fb_bytes, 0);
        n = (int)v7_write(fd, &tail, sizeof(tail));
        printf("FBWRITE_PAST_END n=%d\n", n);
        check(n == 0, "write at framebuffer end writes nothing");

        v7_errno = 0;
        rc = v7_ioctl(fd, 0x5fff, &info);
        printf("FB_BAD_IOCTL rc=%d errno=%d\n", rc, v7_errno);
        check(rc < 0 && v7_errno == 25, "unknown fb ioctl returns ENOTTY");
    }

    v7_close(fd);

    if (failures == 0) {
        printf("REUNIX_DRV_FB_OK\n");
        return 0;
    }
    printf("REUNIX_DRV_FB_FAIL failures=%d\n", failures);
    return 1;
}
