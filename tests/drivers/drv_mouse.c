/* ReUnix project code; not part of original Research Unix V7.
 * Guest test for /dev/mouse (char major 9): PS/2 IntelliMouse packet decoding
 * (relative motion, buttons, wheel) driven by QMP input-send-event. */

#include "v7_sys.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "reunix/v7_devices.h"

int main(void)
{
    struct reunix_mouse_event events[16];
    int count = 0;
    int saw_move = 0;
    int saw_press = 0;
    int saw_release = 0;
    int saw_wheel = 0;
    int fd;
    int i;
    int32_t deadline;

    fd = v7_open("/dev/mouse", V7_O_RDONLY);
    if (fd < 0) {
        printf("FAIL open /dev/mouse errno=%d\n", v7_errno);
        printf("REUNIX_DRV_MOUSE_FAIL\n");
        return 1;
    }
    printf("MOUSE_READY\n");
    deadline = v7_time(0) + 15;
    while (count < 16 && v7_time(0) < deadline) {
        struct reunix_mouse_event ev;
        int n = v7_read(fd, &ev, sizeof(ev));
        if (n == (int)sizeof(ev)) {
            printf("MOUSE ev dx=%d dy=%d btn=%u wheel=%d\n",
                   ev.delta_x, ev.delta_y, ev.buttons, ev.wheel);
            events[count++] = ev;
            if (count >= 4) {
                break;
            }
        }
    }

    for (i = 0; i < count; i++) {
        if (events[i].delta_x == 40 && events[i].delta_y == 20 && events[i].buttons == 0U) {
            saw_move = 1;
        }
        if (events[i].buttons == 1U) {
            saw_press = 1;
        }
        if (saw_press && events[i].buttons == 0U) {
            saw_release = 1;
        }
        if (events[i].wheel != 0) {
            saw_wheel = 1;
        }
    }
    printf("MOUSE summary events=%d move=%d press=%d release=%d wheel=%d\n",
           count, saw_move, saw_press, saw_release, saw_wheel);

    if (!saw_move || !saw_press || !saw_release || !saw_wheel) {
        printf("FAIL missing expected mouse events\n");
        printf("REUNIX_DRV_MOUSE_FAIL\n");
        return 1;
    }

    /* Interrupt storm: inject 100 motion events while the guest is not
     * reading; the 128-entry queue must stay bounded and the kernel alive. */
    printf("MOUSE_STORM_READY\n");
    {
        int32_t hold = v7_time(0) + 2;
        int storm_count = 0;
        int storm_dx = 0;
        int32_t drain_deadline;

        while (v7_time(0) < hold) {
            /* wait while the host injects the burst */
        }
        drain_deadline = v7_time(0) + 1;
        while (v7_time(0) < drain_deadline) {
            struct reunix_mouse_event ev;
            int n = v7_read(fd, &ev, sizeof(ev));
            if (n == (int)sizeof(ev)) {
                storm_count++;
                storm_dx += ev.delta_x;
            }
        }
        printf("MOUSE_STORM count=%d sum_dx=%d\n", storm_count, storm_dx);
        if (storm_count <= 0 || storm_count > 128 || storm_dx <= 0) {
            printf("FAIL mouse storm count=%d sum_dx=%d\n", storm_count, storm_dx);
            v7_close(fd);
            printf("REUNIX_DRV_MOUSE_FAIL\n");
            return 1;
        }
    }
    v7_close(fd);

    printf("REUNIX_DRV_MOUSE_OK\n");
    return 0;
}
