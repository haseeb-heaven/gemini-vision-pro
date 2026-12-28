/* ReUnix project code; not part of original Research Unix V7.
 * Guest test for /dev/kbd (char major 10): PS/2 scancode -> ASCII decoding
 * and modifier state, driven by QMP send-key input. */

#include "v7_sys.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <errno.h>
#include "reunix/v7_devices.h"

struct expected_key {
    unsigned int scancode;
    unsigned int ascii;
    unsigned int pressed;
    unsigned int modifiers;
};

static struct expected_key expect_table[] = {
    { 0x1eU, 'a', 1U, 0U },          /* a down */
    { 0x1eU, 0U,  0U, 0U },          /* a up */
    { 0x30U, 'B', 1U, 1U },          /* shift+b down */
    { 0x30U, 0U,  0U, 1U },          /* shift+b up */
    { 0x20U, 0x04U, 1U, 2U },        /* ctrl+d down (EOT) */
    { 0x20U, 0U,  0U, 2U },          /* ctrl+d up */
    { 0x48U, 0U,  1U, 0U },          /* E0 up-arrow down */
    { 0x48U, 0U,  0U, 0U },          /* E0 up-arrow up */
};

int main(void)
{
    struct reunix_kbd_event events[16];
    int count = 0;
    int expected = (int)(sizeof(expect_table) / sizeof(expect_table[0]));
    int fd;
    int i;
    int32_t deadline;

    fd = v7_open("/dev/kbd", V7_O_RDONLY);
    if (fd < 0) {
        printf("FAIL open /dev/kbd errno=%d\n", v7_errno);
        printf("REUNIX_DRV_KBD_FAIL\n");
        return 1;
    }
    printf("KBD_READY\n");
    deadline = v7_time(0) + 25;
    while (count < expected && v7_time(0) < deadline) {
        struct reunix_kbd_event ev;
        int n = v7_read(fd, &ev, sizeof(ev));
        if (n == (int)sizeof(ev)) {
            printf("KBD ev sc=%u ascii=%u pressed=%u mods=%u\n",
                   ev.scancode, ev.ascii, ev.pressed, ev.modifiers);
            if (count < (int)(sizeof(events) / sizeof(events[0]))) {
                events[count++] = ev;
            }
        }
    }
    v7_close(fd);

    if (count != expected) {
        printf("FAIL expected %d kbd events, got %d\n", expected, count);
        printf("REUNIX_DRV_KBD_FAIL\n");
        return 1;
    }
    for (i = 0; i < expected; i++) {
        if (events[i].scancode != expect_table[i].scancode ||
            events[i].ascii != expect_table[i].ascii ||
            events[i].pressed != expect_table[i].pressed ||
            events[i].modifiers != expect_table[i].modifiers) {
            printf("FAIL event %d got sc=%u ascii=%u pressed=%u mods=%u\n", i,
                   events[i].scancode, events[i].ascii, events[i].pressed,
                   events[i].modifiers);
            printf("REUNIX_DRV_KBD_FAIL\n");
            return 1;
        }
    }

    /* Keyboard LEDs: set/get roundtrip, range check, unknown ioctl. */
    fd = v7_open("/dev/kbd", V7_O_RDONLY);
    if (fd < 0) {
        printf("FAIL reopen /dev/kbd for leds errno=%d\n", v7_errno);
        printf("REUNIX_DRV_KBD_FAIL\n");
        return 1;
    }
    {
        int set = 3;
        int got = 0;
        int bad = 8;

        if (v7_ioctl(fd, REUNIX_KBD_IOCTL_SET_LEDS, &set) != 0) {
            printf("FAIL kbd set leds rc errno=%d\n", v7_errno);
            v7_close(fd);
            printf("REUNIX_DRV_KBD_FAIL\n");
            return 1;
        }
        if (v7_ioctl(fd, REUNIX_KBD_IOCTL_GET_LEDS, &got) != 0 ||
            got != 3) {
            printf("FAIL kbd get leds got=%d errno=%d\n", got, v7_errno);
            v7_close(fd);
            printf("REUNIX_DRV_KBD_FAIL\n");
            return 1;
        }
        if (v7_ioctl(fd, REUNIX_KBD_IOCTL_SET_LEDS, &bad) == 0 ||
            v7_errno != EINVAL) {
            printf("FAIL kbd bad leds accepted errno=%d\n", v7_errno);
            v7_close(fd);
            printf("REUNIX_DRV_KBD_FAIL\n");
            return 1;
        }
        if (v7_ioctl(fd, 0x7fff, &got) == 0 || v7_errno != 25) {
            printf("FAIL kbd unknown ioctl errno=%d\n", v7_errno);
            v7_close(fd);
            printf("REUNIX_DRV_KBD_FAIL\n");
            return 1;
        }
        printf("KBD_LEDS ok\n");
    }
    v7_close(fd);

    /* Interrupt storm: the queue must stay bounded and the kernel must
     * survive a burst of key events larger than the 128-entry ring. */
    fd = v7_open("/dev/kbd", V7_O_RDONLY);
    if (fd < 0) {
        printf("FAIL reopen /dev/kbd errno=%d\n", v7_errno);
        printf("REUNIX_DRV_KBD_FAIL\n");
        return 1;
    }
    printf("KBD_STORM_READY\n");
    {
        int32_t hold = v7_time(0) + 4;
        int storm_count = 0;
        int32_t drain_deadline;

        while (v7_time(0) < hold) {
            /* wait while the host injects the burst */
        }
        drain_deadline = v7_time(0) + 1;
        while (v7_time(0) < drain_deadline) {
            struct reunix_kbd_event ev;
            int n = v7_read(fd, &ev, sizeof(ev));
            if (n == (int)sizeof(ev)) {
                storm_count++;
            }
        }
        printf("KBD_STORM count=%d\n", storm_count);
        if (storm_count <= 0 || storm_count > 128) {
            printf("FAIL kbd storm count %d out of bounds\n", storm_count);
            v7_close(fd);
            printf("REUNIX_DRV_KBD_FAIL\n");
            return 1;
        }
    }
    v7_close(fd);

    printf("REUNIX_DRV_KBD_OK\n");
    return 0;
}
