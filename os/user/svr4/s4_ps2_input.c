/* ReUnix project code; not part of original AT&T Unix.
 * Direct i8042 PS/2 keyboard and mouse input for the ReUnix X11 server on
 * AT&T SVR4.2 (UnixWare 1.0).  UnixWare has no /dev/kbd and its /dev/mouse
 * speaks the UnixWare mse_event format, so the server polls the PS/2
 * controller itself (I/O privileges come from the same iopl sysi86 call as
 * the Bochs VBE presenter). */

#include "v7_sys.h"
#include "reunix/v7_devices.h"
#include <stdint.h>
#include <stdio.h>

void x11_inject_key(const struct reunix_kbd_event *kev);
void x11_inject_mouse(const struct reunix_mouse_event *mev);
int reunix_s4_sysi86(int cmd, int a1, int a2);

#define PS2_DATA 0x60
#define PS2_STAT 0x64
#define PS2_CMD  0x64

static int ps2_ready;
static uint8_t kbd_mods;
static int kbd_ext;
static uint8_t ms_pkt[3];
static int ms_idx;

static inline uint8_t ps2_inb(uint16_t port)
{
    uint8_t v;
    __asm__ volatile("inb %1, %0" : "=a"(v) : "Nd"(port));
    return v;
}

static inline void ps2_outb(uint16_t port, uint8_t v)
{
    __asm__ volatile("outb %0, %1" : : "a"(v), "Nd"(port));
}

static void ps2_wait_write(void)
{
    int i;
    for (i = 0; i < 100000; i++) {
        if ((ps2_inb(PS2_STAT) & 0x02U) == 0U)
            return;
    }
}

static void ps2_wait_read(void)
{
    int i;
    for (i = 0; i < 100000; i++) {
        if ((ps2_inb(PS2_STAT) & 0x01U) != 0U)
            return;
    }
}

static void ps2_flush(void)
{
    int i;
    for (i = 0; i < 64; i++) {
        if ((ps2_inb(PS2_STAT) & 0x01U) == 0U)
            break;
        (void)ps2_inb(PS2_DATA);
    }
}

static void ps2_mouse_cmd(uint8_t c)
{
    int i;
    ps2_wait_write();
    ps2_outb(PS2_CMD, 0xD4U);
    ps2_wait_write();
    ps2_outb(PS2_DATA, c);
    for (i = 0; i < 100000; i++) {
        if ((ps2_inb(PS2_STAT) & 0x01U) != 0U) {
            (void)ps2_inb(PS2_DATA);
            break;
        }
    }
}

int reunix_s4_ps2_init(void)
{
    uint8_t cfg;

    if (reunix_s4_sysi86(71, 4, 0x3000) < 0)
        return -1;
    /* Mask IRQ1/IRQ12 in the 8259 PIC: the UnixWare console keyboard and
     * mouse drivers stop receiving bytes, leaving the i8042 to this poller. */
    ps2_outb(0x21, (uint8_t)(ps2_inb(0x21) | 0x02U));
    ps2_outb(0xA1, (uint8_t)(ps2_inb(0xA1) | 0x10U));
    ps2_flush();
    ps2_outb(PS2_CMD, 0xAEU);          /* enable keyboard port */
    ps2_outb(PS2_CMD, 0xA8U);          /* enable auxiliary (mouse) port */
    ps2_outb(PS2_CMD, 0x20U);          /* read controller command byte */
    ps2_wait_read();
    cfg = ps2_inb(PS2_DATA);
    cfg &= (uint8_t)~0x03U;            /* no i8042 IRQs: polled by this server */
    cfg |= 0x40U;                      /* translate to scancode set 1 */
    cfg &= (uint8_t)~0x30U;            /* enable keyboard and mouse clocks */
    ps2_wait_write();
    ps2_outb(PS2_CMD, 0x60U);
    ps2_wait_write();
    ps2_outb(PS2_DATA, cfg);
    ps2_mouse_cmd(0xF6U);              /* set defaults */
    ps2_mouse_cmd(0xF3U);              /* set sample rate ... */
    ps2_mouse_cmd(0x64U);              /* ... 100 reports/s */
    ps2_mouse_cmd(0xF4U);              /* enable data reporting */
    ps2_flush();
    kbd_mods = 0U;
    ms_idx = 0;
    ps2_ready = 1;
    printf("REUNIX_S4_PS2 ready\n");
    fflush(stdout);
    return 0;
}

static void ps2_kbd_byte(uint8_t b)
{
    struct reunix_kbd_event kev;
    int release;
    uint8_t code;

    if (b == 0xE0U) {
        kbd_ext = 1;
        return;
    }
    kbd_ext = 0;
    release = (b & 0x80U) != 0U;
    code = (uint8_t)(b & 0x7fU);
    if (code == 0U)
        return;
    if (code == 0x2aU || code == 0x36U) {
        if (release) kbd_mods = (uint8_t)(kbd_mods & ~REUNIX_KBD_MOD_SHIFT);
        else kbd_mods = (uint8_t)(kbd_mods | REUNIX_KBD_MOD_SHIFT);
    } else if (code == 0x1dU) {
        if (release) kbd_mods = (uint8_t)(kbd_mods & ~REUNIX_KBD_MOD_CTRL);
        else kbd_mods = (uint8_t)(kbd_mods | REUNIX_KBD_MOD_CTRL);
    } else if (code == 0x38U) {
        if (release) kbd_mods = (uint8_t)(kbd_mods & ~REUNIX_KBD_MOD_ALT);
        else kbd_mods = (uint8_t)(kbd_mods | REUNIX_KBD_MOD_ALT);
    }
    kev.scancode = code;
    kev.ascii = 0U;
    kev.pressed = release ? 0U : 1U;
    kev.modifiers = kbd_mods;
    x11_inject_key(&kev);
}

static void ps2_mouse_byte(uint8_t b)
{
    struct reunix_mouse_event mev;
    uint8_t b0;
    int dx;
    int dy;

    if (ms_idx == 0 && (b & 0x08U) == 0U)
        return;
    ms_pkt[ms_idx++] = b;
    if (ms_idx < 3)
        return;
    ms_idx = 0;
    b0 = ms_pkt[0];
    dx = (int)ms_pkt[1] - ((b0 & 0x10U) ? 256 : 0);
    dy = (int)ms_pkt[2] - ((b0 & 0x20U) ? 256 : 0);
    if ((b0 & 0xc0U) != 0U) {
        dx = 0;
        dy = 0;
    }
    mev.delta_x = (reunix_i16)dx;
    mev.delta_y = (reunix_i16)(-dy);
    mev.buttons = (reunix_u8)(b0 & 0x07U);
    mev.wheel = 0;
    x11_inject_mouse(&mev);
}

void reunix_s4_ps2_poll(void)
{
    int guard = 0;

    if (!ps2_ready)
        return;
    while (guard++ < 64) {
        uint8_t st = ps2_inb(PS2_STAT);
        uint8_t d;
        if ((st & 0x01U) == 0U)
            break;
        d = ps2_inb(PS2_DATA);
        if ((st & 0x20U) != 0U)
            ps2_mouse_byte(d);
        else
            ps2_kbd_byte(d);
    }
}
