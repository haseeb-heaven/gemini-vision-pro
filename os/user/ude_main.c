/* ReUnix project code; not part of original Research Unix V7. */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <v7_sys.h>

#include "reunix/v7_devices.h"
#include "ude/UApps.h"
#include "ude/ude_desktop.h"
#include "ude/UEditor.h"
#include "ude/ude_event.h"
#include "ude/ude_cursor.h"
#include "ude/ude_fb.h"
#include "ude/UFiles.h"
#include "ude/ude_font.h"
#include "ude/ude_platform.h"
#include "ude/UTerminal.h"

#define BLIT_STRIP_ROWS 32
#define CURSOR_PATCH_WIDTH UDE_CURSOR_WIDTH
#define CURSOR_PATCH_HEIGHT UDE_CURSOR_HEIGHT

void reunix_v7_set_active_user(const char *username);

static uint32_t *blit_strip_buffer = NULL;

static uint32_t present_pixel32(const ude_framebuffer *framebuffer, int x, int y)
{
    const uint8_t *pixel = framebuffer->pixels + (size_t)y * (size_t)framebuffer->pitch +
                           (size_t)x * (size_t)framebuffer->bytes_per_pixel;

    if (framebuffer->format == UDE_PIXEL_FORMAT_RGB565) {
        uint32_t value = (uint32_t)pixel[0] | ((uint32_t)pixel[1] << 8);
        uint32_t red = (value >> 11) & 0x1fU;
        uint32_t green = (value >> 5) & 0x3fU;
        uint32_t blue = value & 0x1fU;

        red = (red << 3) | (red >> 2);
        green = (green << 2) | (green >> 4);
        blue = (blue << 3) | (blue >> 2);
        return (red << 16) | (green << 8) | blue;
    }
    return ((uint32_t)pixel[0] << 16) | ((uint32_t)pixel[1] << 8) | (uint32_t)pixel[2];
}

static void present_cursor_patch(int fb_fd, const ude_framebuffer *framebuffer,
                                 int pointer_x, int pointer_y, bool draw_cursor,
                                 ude_cursor_shape shape)
{
    uint32_t patch[CURSOR_PATCH_WIDTH * CURSOR_PATCH_HEIGHT];
    const char *const *bitmap = ude_cursor_bitmap(shape);
    struct reunix_fb_blit blit;
    int hot_x;
    int hot_y;
    int patch_x;
    int patch_y;
    int width;
    int height;

    ude_cursor_hotspot(shape, &hot_x, &hot_y);
    patch_x = pointer_x - hot_x;
    patch_y = pointer_y - hot_y;
    if (patch_x < 0) {
        patch_x = 0;
    }
    if (patch_y < 0) {
        patch_y = 0;
    }
    if (patch_x >= framebuffer->width || patch_y >= framebuffer->height) {
        return;
    }

    width = framebuffer->width - patch_x;
    if (width > CURSOR_PATCH_WIDTH) {
        width = CURSOR_PATCH_WIDTH;
    }
    height = framebuffer->height - patch_y;
    if (height > CURSOR_PATCH_HEIGHT) {
        height = CURSOR_PATCH_HEIGHT;
    }

    for (int row = 0; row < height; row++) {
        for (int col = 0; col < width; col++) {
            char pixel = draw_cursor && col < CURSOR_PATCH_WIDTH
                             ? bitmap[row][col]
                             : '.';
            if (pixel == 'X') {
                patch[row * width + col] = 0x000f172aU;
            } else if (pixel == 'W') {
                patch[row * width + col] = 0x00f8fafcU;
            } else {
                patch[row * width + col] =
                    present_pixel32(framebuffer, patch_x + col, patch_y + row);
            }
        }
    }

    blit.x = patch_x;
    blit.y = patch_y;
    blit.width = (uint32_t)width;
    blit.height = (uint32_t)height;
    blit.src_stride_pixels = (uint32_t)width;
    blit.pixels = patch;
    v7_ioctl(fb_fd, REUNIX_FB_IOCTL_BLIT_RECT, &blit);
}

static void present_rect(int fb_fd, const ude_framebuffer *framebuffer, ude_rect rect,
             int cursor_x, int cursor_y, ude_cursor_shape cursor_shape)
{
    int cx1 = rect.x < 0 ? 0 : rect.x;
    int cy1 = rect.y < 0 ? 0 : rect.y;
    int cx2 = rect.x + rect.width;
    int cy2 = rect.y + rect.height;
    ude_rect clipped;

    if (cx2 > framebuffer->width) {
        cx2 = framebuffer->width;
    }
    if (cy2 > framebuffer->height) {
        cy2 = framebuffer->height;
    }
    if (blit_strip_buffer == NULL || cx2 <= cx1 || cy2 <= cy1) {
        return;
    }
    clipped = ude_rect_make(cx1, cy1, cx2 - cx1, cy2 - cy1);

    for (int y0 = clipped.y; y0 < clipped.y + clipped.height; y0 += BLIT_STRIP_ROWS) {
        int rows = (clipped.y + clipped.height) - y0;
        struct reunix_fb_blit blit;

        if (rows > BLIT_STRIP_ROWS) {
            rows = BLIT_STRIP_ROWS;
        }
        for (int row = 0; row < rows; row++) {
            uint32_t *dst = blit_strip_buffer + (size_t)row * (size_t)clipped.width;
            for (int x = 0; x < clipped.width; x++) {
                dst[x] = present_pixel32(framebuffer, clipped.x + x, y0 + row);
            }
        }

        blit.x = clipped.x;
        blit.y = y0;
        blit.width = (uint32_t)clipped.width;
        blit.height = (uint32_t)rows;
        blit.src_stride_pixels = (uint32_t)clipped.width;
        blit.pixels = blit_strip_buffer;
        v7_ioctl(fb_fd, REUNIX_FB_IOCTL_BLIT_RECT, &blit);
    }

    {
        int hot_x;
        int hot_y;
        int origin_x;
        int origin_y;

        ude_cursor_hotspot(cursor_shape, &hot_x, &hot_y);
        origin_x = cursor_x - hot_x;
        origin_y = cursor_y - hot_y;
        if (origin_x < clipped.x + clipped.width &&
            origin_x + CURSOR_PATCH_WIDTH > clipped.x &&
            origin_y < clipped.y + clipped.height &&
            origin_y + CURSOR_PATCH_HEIGHT > clipped.y) {
            present_cursor_patch(fb_fd, framebuffer, cursor_x, cursor_y, true, cursor_shape);
        }
    }
}

static void present_full_framebuffer(int fb_fd, const ude_framebuffer *framebuffer,
                         int cursor_x, int cursor_y, ude_cursor_shape cursor_shape)
{
    int width = framebuffer->width;
    int height = framebuffer->height;

    if (blit_strip_buffer == NULL) {
        return;
    }

    for (int y0 = 0; y0 < height; y0 += BLIT_STRIP_ROWS) {
        int rows = height - y0;
        struct reunix_fb_blit blit;

        if (rows > BLIT_STRIP_ROWS) {
            rows = BLIT_STRIP_ROWS;
        }
        for (int row = 0; row < rows; row++) {
            uint32_t *dst = blit_strip_buffer + (size_t)row * (size_t)width;
            for (int x = 0; x < width; x++) {
                dst[x] = present_pixel32(framebuffer, x, y0 + row);
            }
        }

        blit.x = 0;
        blit.y = y0;
        blit.width = (uint32_t)width;
        blit.height = (uint32_t)rows;
        blit.src_stride_pixels = (uint32_t)width;
        blit.pixels = blit_strip_buffer;
        v7_ioctl(fb_fd, REUNIX_FB_IOCTL_BLIT_RECT, &blit);
    }

    present_cursor_patch(fb_fd, framebuffer, cursor_x, cursor_y, true, cursor_shape);
}

typedef struct present_cursor {
    int x;
    int y;
    ude_cursor_shape shape;
} present_cursor;

static bool cursor_moved(int pointer_x, int pointer_y, ude_cursor_shape want_shape,
                         const present_cursor *presented)
{
    return pointer_x != presented->x || pointer_y != presented->y ||
           want_shape != presented->shape;
}

static void refresh_presentation(int fb_fd, const ude_framebuffer *framebuffer,
                                 ude_desktop *desktop, int pointer_x, int pointer_y,
                                 ude_cursor_shape want_shape, present_cursor *presented)
{
    bool was_full = desktop->dirty_full;
    bool was_has_rect = desktop->has_dirty_rect;
    ude_rect was_rect = desktop->dirty_rect;
    bool moved = cursor_moved(pointer_x, pointer_y, want_shape, presented);

    desktop->scene_dirty = false;
    desktop->dirty_full = false;
    desktop->has_dirty_rect = false;
    ude_desktop_render(desktop);
    if (desktop->dirty_full) {
        was_full = true;
        desktop->scene_dirty = false;
        desktop->dirty_full = false;
        desktop->has_dirty_rect = false;
        ude_desktop_render(desktop);
    }
    if (was_full || !was_has_rect) {
        present_full_framebuffer(fb_fd, framebuffer, pointer_x, pointer_y, want_shape);
    } else {
        if (moved) {
            present_cursor_patch(fb_fd, framebuffer, presented->x, presented->y, false,
                                 presented->shape);
        }
        present_rect(fb_fd, framebuffer, was_rect, pointer_x, pointer_y, want_shape);
        if (moved) {
            present_cursor_patch(fb_fd, framebuffer, pointer_x, pointer_y, true, want_shape);
        }
    }
    presented->x = pointer_x;
    presented->y = pointer_y;
    presented->shape = want_shape;
}

static void update_cursor_only(int fb_fd, const ude_framebuffer *framebuffer, int pointer_x,
                               int pointer_y, ude_cursor_shape want_shape,
                               present_cursor *presented)
{
    if (!cursor_moved(pointer_x, pointer_y, want_shape, presented)) {
        return;
    }
    present_cursor_patch(fb_fd, framebuffer, presented->x, presented->y, false, presented->shape);
    present_cursor_patch(fb_fd, framebuffer, pointer_x, pointer_y, true, want_shape);
    presented->x = pointer_x;
    presented->y = pointer_y;
    presented->shape = want_shape;
}

static int load_user_accounts(ude_user_account *accounts, int max_accounts)
{
    ude_account_entry entries[UDE_PLATFORM_MAX_ACCOUNTS];
    int count = ude_platform_list_accounts(entries, UDE_PLATFORM_MAX_ACCOUNTS);

    if (count > max_accounts) {
        count = max_accounts;
    }
    for (int index = 0; index < count; index++) {
        snprintf(accounts[index].username, sizeof(accounts[index].username), "%s",
                 entries[index].username);
        accounts[index].is_admin = entries[index].is_admin;
    }
    return count;
}

static int translate_scancode(const struct reunix_kbd_event *kbd)
{
    static const char letter_scancodes[0x3a] = {
        [0x02] = '1', [0x03] = '2', [0x04] = '3', [0x05] = '4', [0x06] = '5',
        [0x07] = '6', [0x08] = '7', [0x09] = '8', [0x0a] = '9', [0x0b] = '0',
        [0x10] = 'q', [0x11] = 'w', [0x12] = 'e', [0x13] = 'r', [0x14] = 't',
        [0x15] = 'y', [0x16] = 'u', [0x17] = 'i', [0x18] = 'o', [0x19] = 'p',
        [0x1e] = 'a', [0x1f] = 's', [0x20] = 'd', [0x21] = 'f', [0x22] = 'g',
        [0x23] = 'h', [0x24] = 'j', [0x25] = 'k', [0x26] = 'l',
        [0x2c] = 'z', [0x2d] = 'x', [0x2e] = 'c', [0x2f] = 'v', [0x30] = 'b',
        [0x31] = 'n', [0x32] = 'm', [0x39] = ' ',
    };

    switch (kbd->scancode) {
    case 0x48:
        return UDE_KEY_UP;
    case 0x50:
        return UDE_KEY_DOWN;
    case 0x4b:
        return UDE_KEY_LEFT;
    case 0x4d:
        return UDE_KEY_RIGHT;
    case 0x47:
        return UDE_KEY_HOME;
    case 0x4f:
        return UDE_KEY_END;
    case 0x53:
        return UDE_KEY_DELETE;
    case 0x0e:
        return UDE_KEY_BACKSPACE;
    case 0x1c:
        return UDE_KEY_ENTER;
    case 0x01:
        return UDE_KEY_ESCAPE;
    case 0x0f:
        return UDE_KEY_TAB;
    default:
        if (kbd->scancode < sizeof(letter_scancodes) &&
            letter_scancodes[kbd->scancode] != '\0') {
            return letter_scancodes[kbd->scancode];
        }
        return (int)(unsigned char)kbd->ascii;
    }
}

static uint32_t translate_modifiers(uint8_t raw_modifiers)
{
    uint32_t result = 0;
    if ((raw_modifiers & REUNIX_KBD_MOD_SHIFT) != 0) {
        result |= UDE_MODIFIER_SHIFT;
    }
    if ((raw_modifiers & REUNIX_KBD_MOD_CTRL) != 0) {
        result |= UDE_MODIFIER_CONTROL;
    }
    if ((raw_modifiers & REUNIX_KBD_MOD_ALT) != 0) {
        result |= UDE_MODIFIER_ALT;
    }
    return result;
}

static bool run_boot_splash(int fb_fd, int kbd_fd, ude_framebuffer *framebuffer)
{
    int bar_w = 380;
    int bar_h = 18;
    int bar_x = (framebuffer->width - bar_w) / 2;
    int bar_y = framebuffer->height / 2 + 24;
    int cx = framebuffer->width / 2;
    int cy = framebuffer->height / 2 - 48;
    struct reunix_kbd_event kbd_evt;

    /* Drain any leftover keystroke from bootloader Enter. */
    while (kbd_fd >= 0 && v7_read(kbd_fd, &kbd_evt, sizeof(kbd_evt)) == (int)sizeof(kbd_evt)) {
    }

    ude_fb_fill_gradient(framebuffer,
                         ude_rect_make(0, 0, framebuffer->width, framebuffer->height),
                         (ude_color){12, 20, 38}, (ude_color){6, 10, 20});

    /* ReUnix geometric emblem */
    ude_fb_fill_rect(framebuffer, ude_rect_make(cx - 20, cy - 20, 40, 40),
                     (ude_color){0x1e, 0x3a, 0x8a});
    ude_fb_draw_outline(framebuffer, ude_rect_make(cx - 20, cy - 20, 40, 40), 2,
                        (ude_color){0x38, 0xbd, 0xf8});
    ude_fb_fill_rect(framebuffer, ude_rect_make(cx - 12, cy - 12, 10, 22),
                     (ude_color){0x38, 0xbd, 0xf8});
    ude_fb_fill_rect(framebuffer, ude_rect_make(cx + 2, cy - 12, 10, 22),
                     (ude_color){0xf8, 0xfa, 0xfc});
    ude_fb_fill_rect(framebuffer, ude_rect_make(cx - 12, cy + 6, 24, 6),
                     (ude_color){0x22, 0xc5, 0x5e});

    ude_fb_draw_text(framebuffer, cx - 20, cy + 32,
                     "ReUnix",
                     (ude_color){236, 242, 250}, 1,
                     ude_rect_make(0, 0, framebuffer->width, framebuffer->height));

    ude_fb_fill_rect(framebuffer, ude_rect_make(bar_x, bar_y, bar_w, bar_h),
                     (ude_color){24, 34, 56});
    ude_fb_draw_outline(framebuffer, ude_rect_make(bar_x, bar_y, bar_w, bar_h), 1,
                        (ude_color){72, 118, 178});
    ude_fb_fill_rect(framebuffer, ude_rect_make(bar_x + 2, bar_y + 2, bar_w - 4, bar_h - 4),
                     (ude_color){56, 189, 248});

    ude_fb_draw_text(framebuffer, cx - 108, bar_y + 34,
                     "Press any key for recovery shell...",
                     (ude_color){148, 163, 184}, 1,
                     ude_rect_make(0, 0, framebuffer->width, framebuffer->height));

    present_full_framebuffer(fb_fd, framebuffer, -100, -100, UDE_CURSOR_ARROW);

    for (int sub = 0; sub < 4; sub++) {
        if (kbd_fd >= 0 &&
            v7_read(kbd_fd, &kbd_evt, sizeof(kbd_evt)) == (int)sizeof(kbd_evt) &&
            kbd_evt.pressed) {
            return false;
        }
        ude_platform_sleep_milliseconds(0);
    }
    return true;
}

int main(int argc, char **argv, char **envp)
{
    int fb_fd;
    int mouse_fd;
    int kbd_fd;
    struct reunix_fb_info fb_info;
    ude_framebuffer framebuffer;
    static ude_desktop desktop;
    ude_user_account loaded_accounts[UDE_DESKTOP_MAX_USERS];
    int loaded_count;
    bool session_launched = false;
    int pointer_x;
    int pointer_y;
    present_cursor presented_cursor = {0, 0, UDE_CURSOR_ARROW};
    uint8_t prev_buttons = 0;

    (void)argc;
    (void)argv;
    (void)envp;

    fb_fd = v7_open("/dev/fb0", V7_O_RDWR);
    if (fb_fd < 0) {
        fprintf(stderr, "ude: unable to open /dev/fb0\n");
        return 1;
    }
    memset(&fb_info, 0, sizeof(fb_info));
    if (v7_ioctl(fb_fd, REUNIX_FB_IOCTL_GET_INFO, &fb_info) < 0 ||
        fb_info.width == 0 || fb_info.height == 0) {
        fprintf(stderr, "ude: REUNIX_FB_IOCTL_GET_INFO failed\n");
        v7_close(fb_fd);
        return 1;
    }

    mouse_fd = v7_open("/dev/mouse", V7_O_RDONLY);
    kbd_fd = v7_open("/dev/kbd", V7_O_RDONLY);

    blit_strip_buffer = (uint32_t *)malloc((size_t)fb_info.width * BLIT_STRIP_ROWS *
                                           sizeof(uint32_t));
    if (blit_strip_buffer == NULL) {
        fprintf(stderr, "ude: out of memory allocating blit buffer\n");
        if (kbd_fd >= 0) {
            v7_close(kbd_fd);
        }
        if (mouse_fd >= 0) {
            v7_close(mouse_fd);
        }
        v7_close(fb_fd);
        return 1;
    }

    if (!ude_fb_create(&framebuffer, (int)fb_info.width, (int)fb_info.height,
                       UDE_PIXEL_FORMAT_RGB565)) {
        fprintf(stderr, "ude: unable to create framebuffer\n");
        free(blit_strip_buffer);
        if (kbd_fd >= 0) {
            v7_close(kbd_fd);
        }
        if (mouse_fd >= 0) {
            v7_close(mouse_fd);
        }
        v7_close(fb_fd);
        return 1;
    }

    if (!run_boot_splash(fb_fd, kbd_fd, &framebuffer)) {
        ude_fb_destroy(&framebuffer);
        free(blit_strip_buffer);
        if (kbd_fd >= 0) {
            v7_close(kbd_fd);
        }
        if (mouse_fd >= 0) {
            v7_close(mouse_fd);
        }
        v7_close(fb_fd);
        return 0;
    }

    ude_desktop_init(&desktop, &framebuffer, "/");
    desktop.skip_software_cursor = true;

    loaded_count = load_user_accounts(loaded_accounts, UDE_DESKTOP_MAX_USERS);
    if (loaded_count > 0) {
        ude_desktop_set_accounts(&desktop, loaded_accounts, loaded_count);
    }
    /* Always open the normal sign-in screen; new accounts are created from its
     * "Setup / New User" button, the way a MATE greeter works. */
    ude_desktop_begin_login(&desktop, false);

    pointer_x = (int)fb_info.width / 2;
    pointer_y = (int)fb_info.height / 2;
    desktop.pointer_x = pointer_x;
    desktop.pointer_y = pointer_y;

    ude_desktop_tick(&desktop);
    ude_desktop_render(&desktop);
    present_full_framebuffer(fb_fd, &framebuffer, pointer_x, pointer_y, UDE_CURSOR_ARROW);
    desktop.scene_dirty = false;
    presented_cursor.x = pointer_x;
    presented_cursor.y = pointer_y;
    presented_cursor.shape = UDE_CURSOR_ARROW;

    fprintf(stderr, "REUNIX_UDE_READY %ux%ux%u\n",
            fb_info.width, fb_info.height, fb_info.bpp);

    (void)session_launched;
    while (!desktop.exit_requested) {
        bool had_event = false;
        struct reunix_mouse_event mouse_evt;
        struct reunix_kbd_event kbd_evt;

        bool pending_move = false;
        uint8_t pending_buttons = prev_buttons;

        while (mouse_fd >= 0 &&
               v7_read(mouse_fd, &mouse_evt, sizeof(mouse_evt)) == (int)sizeof(mouse_evt)) {
            int speed = desktop.pointer_speed > 1 ? 2 : 1;
            int next_x = pointer_x + (int)mouse_evt.delta_x * speed;
            int next_y = pointer_y + (int)mouse_evt.delta_y * speed;

            if (next_x < 0) {
                next_x = 0;
            } else if (next_x >= (int)fb_info.width) {
                next_x = (int)fb_info.width - 1;
            }
            if (next_y < 0) {
                next_y = 0;
            } else if (next_y >= (int)fb_info.height) {
                next_y = (int)fb_info.height - 1;
            }

            if (next_x != pointer_x || next_y != pointer_y) {
                pointer_x = next_x;
                pointer_y = next_y;
                pending_move = true;
                pending_buttons = mouse_evt.buttons;
            }

            if ((mouse_evt.buttons & 0x07U) != (prev_buttons & 0x07U) || mouse_evt.wheel != 0) {
                if (pending_move) {
                    ude_event mev = ude_event_make_mouse(UDE_EVENT_MOUSE_MOVE, pointer_x, pointer_y,
                                                         pending_buttons);
                    ude_desktop_handle_event(&desktop, &mev);
                    pending_move = false;
                    had_event = true;
                }
            }

            if ((mouse_evt.buttons & 0x01U) != (prev_buttons & 0x01U)) {
                ude_event_type type = (mouse_evt.buttons & 0x01U) != 0
                                          ? UDE_EVENT_MOUSE_DOWN
                                          : UDE_EVENT_MOUSE_UP;
                ude_event ev = ude_event_make_mouse(type, pointer_x, pointer_y,
                                                    UDE_MOUSE_BUTTON_LEFT);
                ude_desktop_handle_event(&desktop, &ev);
                had_event = true;
            }
            if ((mouse_evt.buttons & 0x02U) != (prev_buttons & 0x02U)) {
                ude_event_type type = (mouse_evt.buttons & 0x02U) != 0
                                          ? UDE_EVENT_MOUSE_DOWN
                                          : UDE_EVENT_MOUSE_UP;
                ude_event ev = ude_event_make_mouse(type, pointer_x, pointer_y,
                                                    UDE_MOUSE_BUTTON_RIGHT);
                ude_desktop_handle_event(&desktop, &ev);
                had_event = true;
            }
            if ((mouse_evt.buttons & 0x04U) != (prev_buttons & 0x04U)) {
                ude_event_type type = (mouse_evt.buttons & 0x04U) != 0
                                          ? UDE_EVENT_MOUSE_DOWN
                                          : UDE_EVENT_MOUSE_UP;
                ude_event ev = ude_event_make_mouse(type, pointer_x, pointer_y,
                                                    UDE_MOUSE_BUTTON_MIDDLE);
                ude_desktop_handle_event(&desktop, &ev);
                had_event = true;
            }
            if (mouse_evt.wheel != 0) {
                ude_event ev = ude_event_make_wheel(pointer_x, pointer_y, (int32_t)mouse_evt.wheel);
                ude_desktop_handle_event(&desktop, &ev);
                had_event = true;
            }
            prev_buttons = mouse_evt.buttons;
        }
        if (pending_move) {
            ude_event mev = ude_event_make_mouse(UDE_EVENT_MOUSE_MOVE, pointer_x, pointer_y,
                                                 pending_buttons);
            ude_desktop_handle_event(&desktop, &mev);
            had_event = true;
        }

        while (kbd_fd >= 0 &&
               v7_read(kbd_fd, &kbd_evt, sizeof(kbd_evt)) == (int)sizeof(kbd_evt)) {
            uint32_t mods = translate_modifiers(kbd_evt.modifiers);
            int keycode = translate_scancode(&kbd_evt);

            if (!desktop.lock_active && kbd_evt.pressed &&
                (mods & UDE_MODIFIER_CONTROL) != 0 &&
                (kbd_evt.ascii == 'q' || kbd_evt.ascii == 'Q' || kbd_evt.ascii == 0x11)) {
                desktop.exit_requested = true;
                break;
            }

            if (kbd_evt.pressed && (keycode != 0 || kbd_evt.ascii != 0)) {
                ude_event ev = ude_event_make_key(UDE_EVENT_KEY_DOWN, keycode,
                                                  (char)kbd_evt.ascii, mods);
                ude_desktop_handle_event(&desktop, &ev);
                had_event = true;
            }
        }

        ude_desktop_tick(&desktop);
        if (desktop.screenshot_requested) {
            (void)ude_desktop_process_screenshot(&desktop);
        }

        if (!desktop.login_active && !desktop.lock_active) {
            reunix_v7_set_active_user(desktop.active_username);
            if (!desktop.session_ready) {
                ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_LAUNCH_FILE_MANAGER);
                ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_LAUNCH_TERMINAL);
                desktop.session_ready = true;
                desktop.scene_dirty = true;
                desktop.dirty_full = true;
            }
        }

        if (desktop.scene_dirty) {
            ude_cursor_shape want_shape = (ude_cursor_shape)desktop.pointer_shape;

            refresh_presentation(fb_fd, &framebuffer, &desktop, pointer_x, pointer_y,
                                 want_shape, &presented_cursor);
            if (desktop.anim_active) {
                int one = 1;
                v7_ioctl(fb_fd, REUNIX_FB_IOCTL_WAIT_TICK, &one);
            }
        } else {
            update_cursor_only(fb_fd, &framebuffer, pointer_x, pointer_y,
                               (ude_cursor_shape)desktop.pointer_shape, &presented_cursor);
        }

        if (!had_event && !desktop.scene_dirty && !desktop.anim_active) {
            v7_ioctl(fb_fd, REUNIX_FB_IOCTL_WAIT_TICK, NULL);
        }
    }

    ude_apps_reset();
    ude_editor_window_reset();
    ude_terminal_window_reset();
    ude_fileman_window_reset();
    ude_fb_destroy(&framebuffer);
    free(blit_strip_buffer);
    blit_strip_buffer = NULL;

    if (kbd_fd >= 0) {
        v7_close(kbd_fd);
    }
    if (mouse_fd >= 0) {
        v7_close(mouse_fd);
    }
    v7_close(fb_fd);
    return 0;
}
