/* ReUnix project code; not part of original Research Unix V7.
 * Non-blocking PS/2 mouse (/dev/mouse, char major 9) and raw keyboard
 * (/dev/kbd, char major 10) device drivers for UDE. */

#define REUNIX_KERNEL
#include "../h/param.h"
#include "../h/systm.h"
#include "../h/dir.h"
#include "../h/user.h"
#include "../h/buf.h"
#include "reunix/v7_devices.h"

#define KBD_DATA_PORT 0x60
#define KBD_STAT_PORT 0x64
#define KBD_STAT_OBF 0x01
#define KBD_STAT_IBF 0x02
#define KBD_STAT_AUX 0x20

extern void reunix_fb_wake_idle(void);
extern int reunix_kbd_led_state(void);
extern int reunix_kbd_set_leds(int mask);

#define INPUT_QUEUE_CAPACITY 128U

static struct reunix_mouse_event mouse_queue[INPUT_QUEUE_CAPACITY];
static unsigned int mouse_head = 0U;
static unsigned int mouse_tail = 0U;
static unsigned char mouse_packet[4];
static unsigned int mouse_packet_index = 0U;
static unsigned int mouse_packet_size = 3U;
static unsigned char mouse_device_id = 0U;
static int mouse_initialized = 0;
static int mouse_open_count = 0;

static struct reunix_kbd_event kbd_queue[INPUT_QUEUE_CAPACITY];
static unsigned int kbd_head = 0U;
static unsigned int kbd_tail = 0U;
static int kbd_active = 0;
static int kbd_open_count = 0;

static void ps2_wait_write(void)
{
    for (int timeout = 100000; timeout > 0; timeout--) {
        if ((inb(KBD_STAT_PORT) & KBD_STAT_IBF) == 0) {
            return;
        }
    }
}

static void ps2_wait_read(void)
{
    for (int timeout = 100000; timeout > 0; timeout--) {
        if ((inb(KBD_STAT_PORT) & KBD_STAT_OBF) != 0) {
            return;
        }
    }
}

static void ps2_mouse_write(int byte_val)
{
    ps2_wait_write();
    outb(KBD_STAT_PORT, 0xd4);
    ps2_wait_write();
    outb(KBD_DATA_PORT, byte_val);
}

static void ps2_drain_output(void)
{
    for (int limit = 64; limit > 0; limit--) {
        if ((inb(KBD_STAT_PORT) & KBD_STAT_OBF) == 0) {
            break;
        }
        (void)inb(KBD_DATA_PORT);
    }
}

static void ps2_mouse_cmd_arg(int cmd, int arg)
{
    ps2_mouse_write(cmd);
    ps2_wait_read();
    (void)inb(KBD_DATA_PORT);
    ps2_mouse_write(arg);
    ps2_wait_read();
    (void)inb(KBD_DATA_PORT);
}

static void ps2_mouse_init(void)
{
    int status;

    ps2_drain_output();

    ps2_wait_write();
    outb(KBD_STAT_PORT, 0xa8); /* Enable auxiliary PS/2 port */

    ps2_wait_write();
    outb(KBD_STAT_PORT, 0x20); /* Read controller command byte */
    ps2_wait_read();
    status = inb(KBD_DATA_PORT);

    status |= 0x02;  /* Enable IRQ 12 */
    status &= ~0x20; /* Enable aux clock */

    ps2_wait_write();
    outb(KBD_STAT_PORT, 0x60); /* Write controller command byte */
    ps2_wait_write();
    outb(KBD_DATA_PORT, status);

    ps2_mouse_write(0xf6); /* Set defaults */
    ps2_wait_read();
    (void)inb(KBD_DATA_PORT);

    /* IntelliMouse knock sequence (200, 100, 80) to enable scroll wheel. */
    ps2_mouse_cmd_arg(0xf3, 200);
    ps2_mouse_cmd_arg(0xf3, 100);
    ps2_mouse_cmd_arg(0xf3, 80);

    ps2_mouse_write(0xf2); /* Get Device ID */
    ps2_wait_read();
    (void)inb(KBD_DATA_PORT); /* ACK */
    ps2_wait_read();
    mouse_device_id = (unsigned char)inb(KBD_DATA_PORT);
    mouse_packet_size = (mouse_device_id == 3U || mouse_device_id == 4U) ? 4U : 3U;

    ps2_mouse_write(0xf4); /* Enable data reporting */
    ps2_wait_read();
    (void)inb(KBD_DATA_PORT);

    ps2_drain_output();
}

static int clamp_mouse_delta(int value)
{
    if (value < -10000) {
        return -10000;
    }
    if (value > 10000) {
        return 10000;
    }
    return value;
}

static int clamp_mouse_wheel(int value)
{
    if (value < -120) {
        return -120;
    }
    if (value > 120) {
        return 120;
    }
    return value;
}

static void mouse_queue_push(int dx, int dy, int wheel, unsigned int buttons)
{
    reunix_u8 masked_buttons = (reunix_u8)(buttons & 0x07U);
    unsigned int next_head;

    next_head = (mouse_head + 1U) % INPUT_QUEUE_CAPACITY;
    if (next_head == mouse_tail) {
        /* Queue full: fold the movement into the newest entry so no motion is
         * lost. Moves are otherwise queued individually so the consumer sees
         * the same path (and clamping at the screen edge stays exact). */
        if (mouse_head != mouse_tail) {
            unsigned int prev =
                (mouse_head + INPUT_QUEUE_CAPACITY - 1U) % INPUT_QUEUE_CAPACITY;
            if (mouse_queue[prev].buttons == masked_buttons) {
                mouse_queue[prev].delta_x =
                    (reunix_i16)clamp_mouse_delta((int)mouse_queue[prev].delta_x + dx);
                mouse_queue[prev].delta_y =
                    (reunix_i16)clamp_mouse_delta((int)mouse_queue[prev].delta_y + dy);
                mouse_queue[prev].wheel =
                    (reunix_i8)clamp_mouse_wheel((int)mouse_queue[prev].wheel + wheel);
            }
        }
        return;
    }
    mouse_queue[mouse_head].delta_x = (reunix_i16)clamp_mouse_delta(dx);
    mouse_queue[mouse_head].delta_y = (reunix_i16)clamp_mouse_delta(dy);
    mouse_queue[mouse_head].buttons = masked_buttons;
    mouse_queue[mouse_head].wheel = (reunix_i8)clamp_mouse_wheel(wheel);
    mouse_head = next_head;
    reunix_fb_wake_idle();
}

int mouseopen(dev_t dev, int flag)
{
    int saved_ipl;

    (void)flag;
    if (minor(dev) != 0) {
        u.u_error = ENXIO;
        return 0;
    }

    saved_ipl = spl7();
    if (mouse_open_count == 0) {
        mouse_head = 0U;
        mouse_tail = 0U;
        mouse_packet_index = 0U;
        if (!mouse_initialized) {
            ps2_mouse_init();
            mouse_initialized = 1;
        }
    }
    mouse_open_count++;
    splx(saved_ipl);
    return 0;
}

int mouseclose(dev_t dev, int flag)
{
    (void)dev;
    (void)flag;
    if (mouse_open_count > 0) {
        mouse_open_count--;
    }
    return 0;
}

int mouseread(dev_t dev)
{
    int saved_ipl;

    (void)dev;
    while (u.u_count >= (int)sizeof(struct reunix_mouse_event)) {
        struct reunix_mouse_event event;

        saved_ipl = spl5();
        if (mouse_tail == mouse_head) {
            splx(saved_ipl);
            break;
        }
        event = mouse_queue[mouse_tail];
        mouse_tail = (mouse_tail + 1U) % INPUT_QUEUE_CAPACITY;
        splx(saved_ipl);

        iomove((caddr_t)&event, (int)sizeof(event), B_READ);
        if (u.u_error != 0) {
            break;
        }
    }
    return 0;
}

void mouseintr(int dev)
{
    (void)dev;

    for (int limit = 64; limit > 0; limit--) {
        int status = inb(KBD_STAT_PORT);
        int data;

        if ((status & KBD_STAT_OBF) == 0 || (status & KBD_STAT_AUX) == 0) {
            break;
        }
        data = inb(KBD_DATA_PORT);

        if (mouse_packet_index == 0U && (data & 0x08) == 0) {
            continue;
        }

        mouse_packet[mouse_packet_index++] = (unsigned char)data;
        if (mouse_packet_index == mouse_packet_size) {
            unsigned int flags = mouse_packet[0];
            int dx = (int)mouse_packet[1];
            int dy = (int)mouse_packet[2];
            int wheel = 0;

            if (mouse_packet_size == 4U) {
                if (mouse_device_id == 4U) {
                    int z = (int)(mouse_packet[3] & 0x0fU);
                    wheel = (z & 0x08) != 0 ? (z - 16) : z;
                } else {
                    wheel = (int)(signed char)mouse_packet[3];
                }
            }

            mouse_packet_index = 0U;
            if ((flags & 0xc0U) != 0U) {
                continue;
            }
            if ((flags & 0x10U) != 0U) {
                dx -= 256;
            }
            if ((flags & 0x20U) != 0U) {
                dy -= 256;
            }
            /* Invert Y so positive delta_y moves cursor downward on screen. */
            mouse_queue_push(dx, -dy, wheel, flags & 0x07U);
        }
    }
}

int kbdopen(dev_t dev, int flag)
{
    int saved_ipl;

    (void)flag;
    if (minor(dev) != 0) {
        u.u_error = ENXIO;
        return 0;
    }

    saved_ipl = spl5();
    if (kbd_open_count == 0) {
        kbd_head = 0U;
        kbd_tail = 0U;
        kbd_active = 1;
    }
    kbd_open_count++;
    splx(saved_ipl);
    return 0;
}

int kbdclose(dev_t dev, int flag)
{
    int saved_ipl;

    (void)dev;
    (void)flag;
    saved_ipl = spl5();
    if (kbd_open_count > 0) {
        kbd_open_count--;
    }
    if (kbd_open_count == 0) {
        kbd_active = 0;
        kbd_head = 0U;
        kbd_tail = 0U;
    }
    splx(saved_ipl);
    return 0;
}

int kbdread(dev_t dev)
{
    int saved_ipl;

    (void)dev;
    while (u.u_count >= (int)sizeof(struct reunix_kbd_event)) {
        struct reunix_kbd_event event;

        saved_ipl = spl5();
        if (kbd_tail == kbd_head) {
            splx(saved_ipl);
            break;
        }
        event = kbd_queue[kbd_tail];
        kbd_tail = (kbd_tail + 1U) % INPUT_QUEUE_CAPACITY;
        splx(saved_ipl);

        iomove((caddr_t)&event, (int)sizeof(event), B_READ);
        if (u.u_error != 0) {
            break;
        }
    }
    return 0;
}

int kbdioctl(dev_t dev, int cmd, caddr_t addr, int flag)
{
    int v;

    (void)flag;
    if (minor(dev) != 0) {
        u.u_error = ENXIO;
        return 0;
    }
    if (cmd == REUNIX_KBD_IOCTL_GET_LEDS) {
        v = reunix_kbd_led_state();
        if (copyout((caddr_t)&v, addr, sizeof(v)) != 0)
            u.u_error = EFAULT;
        return 0;
    }
    if (cmd == REUNIX_KBD_IOCTL_SET_LEDS) {
        if (copyin(addr, (caddr_t)&v, sizeof(v)) != 0) {
            u.u_error = EFAULT;
            return 0;
        }
        if (v < 0 || v > 7) {
            u.u_error = EINVAL;
            return 0;
        }
        reunix_kbd_set_leds(v);
        return 0;
    }
    u.u_error = ENOTTY;
    return 0;
}

int reunix_kbd_is_active(void)
{
    return kbd_active;
}

void reunix_kbd_push(int scancode, int ascii, int pressed, int modifiers)
{
    unsigned int next_head;

    if (!kbd_active) {
        return;
    }
    next_head = (kbd_head + 1U) % INPUT_QUEUE_CAPACITY;
    if (next_head == kbd_tail) {
        return;
    }
    kbd_queue[kbd_head].scancode = (reunix_u8)scancode;
    kbd_queue[kbd_head].ascii = (reunix_u8)ascii;
    kbd_queue[kbd_head].pressed = (reunix_u8)(pressed ? 1U : 0U);
    kbd_queue[kbd_head].modifiers = (reunix_u8)modifiers;
    kbd_head = next_head;
    reunix_fb_wake_idle();
}
