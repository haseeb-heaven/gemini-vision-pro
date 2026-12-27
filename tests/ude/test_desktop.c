/* ReUnix project code; not part of original Research Unix V7. */

#include <stdio.h>
#include <string.h>

#include "test_harness.h"
#include "ude/UApps.h"
#include "ude/ude_desktop.h"
#include "ude/UEditor.h"
#include "ude/ude_fb.h"
#include "ude/UFiles.h"
#include "ude/ude_platform.h"
#include "ude/UTerminal.h"

#ifndef UDE_TEST_OUTPUT_DIR
#define UDE_TEST_OUTPUT_DIR "."
#endif

static void send_text_keys(ude_desktop *desktop, const char *text)
{
    for (int i = 0; text[i] != '\0'; i++) {
        ude_event event = ude_event_make_key(UDE_EVENT_KEY_DOWN, text[i], text[i], 0);
        UDE_CHECK(ude_desktop_handle_event(desktop, &event));
    }
}

void ude_test_desktop(void)
{
    ude_framebuffer framebuffer;
    ude_desktop desktop;
    char screenshot_path[512];
    ude_event event;
    uint32_t dark_checksum;
    uint32_t light_checksum;

    UDE_CHECK(ude_fb_create(&framebuffer, 1024, 768, UDE_PIXEL_FORMAT_RGB888));
    ude_desktop_init(&desktop, &framebuffer, ".");

    /* Launch Unix Terminal, Unix Files, Unix Editor, Unix Calculator, Unix Apps, and Unix Settings. */
    UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_LAUNCH_TERMINAL));
    UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_LAUNCH_FILE_MANAGER));
    UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_LAUNCH_TEXT_EDITOR));
    UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_OPEN_CALCULATOR));
    UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_OPEN_APP_MANAGER));
    UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_OPEN_SETTINGS));
    UDE_CHECK_EQUAL_INT(6, ude_wm_visible_window_count(&desktop.window_manager));

    /* Verify left-clicking inside Unix Settings content toggles Light theme (regression check). */
    {
        ude_window *settings = ude_wm_window_by_title(&desktop.window_manager, "Unix - Settings");
        ude_rect content;
        UDE_CHECK(settings != NULL);
        content = ude_wm_window_content_area(settings);
        event = ude_event_make_mouse(UDE_EVENT_MOUSE_DOWN, content.x + 190, content.y + 46,
                                     UDE_MOUSE_BUTTON_LEFT);
        UDE_CHECK(ude_desktop_handle_event(&desktop, &event));
        UDE_CHECK(desktop.theme == ude_theme_light());
        UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_TOGGLE_THEME));
        UDE_CHECK(desktop.theme == ude_theme_dark());
    }

    /* MATE-style bottom-left panel button shows the desktop (minimizes windows). */
    event = ude_event_make_mouse(UDE_EVENT_MOUSE_DOWN, 26, 750, UDE_MOUSE_BUTTON_LEFT);
    UDE_CHECK(ude_desktop_handle_event(&desktop, &event));
    UDE_CHECK_EQUAL_INT(0, ude_wm_visible_window_count(&desktop.window_manager));

    /* Open Desktop Right-Click Context Menu on wallpaper. */
    event = ude_event_make_mouse(UDE_EVENT_MOUSE_DOWN, 900, 120, UDE_MOUSE_BUTTON_RIGHT);
    UDE_CHECK(ude_desktop_handle_event(&desktop, &event));
    UDE_CHECK(desktop.context_menu_open);
    UDE_CHECK(!desktop.start_menu_open);

    /* Open top-left Applications menu via pointer click and render. */
    event = ude_event_make_mouse(UDE_EVENT_MOUSE_DOWN, 24, 12, UDE_MOUSE_BUTTON_LEFT);
    UDE_CHECK(ude_desktop_handle_event(&desktop, &event));
    UDE_CHECK_EQUAL_INT(0, desktop.open_menu_index);

    ude_desktop_tick(&desktop);
    ude_desktop_render(&desktop);
    dark_checksum = ude_fb_checksum(&framebuffer);

    snprintf(screenshot_path, sizeof(screenshot_path), "%s/ude_desktop_shell.ppm",
             UDE_TEST_OUTPUT_DIR);
    UDE_CHECK(ude_fb_write_ppm(&framebuffer, screenshot_path));

    /* Toggle theme and verify framebuffer updates cleanly. */
    UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_TOGGLE_THEME));
    ude_desktop_render(&desktop);
    light_checksum = ude_fb_checksum(&framebuffer);
    UDE_CHECK(dark_checksum != light_checksum);

    /* First-run setup writes real passwd/shadow accounts through the platform. */
    ude_test_reset_accounts();
    ude_desktop_begin_login(&desktop, true);
    UDE_CHECK(desktop.login_active);
    UDE_CHECK(desktop.login_setup_mode);
    UDE_CHECK(desktop.setup_root_password[0] == '\0');
    send_text_keys(&desktop, "root");
    event = ude_event_make_key(UDE_EVENT_KEY_DOWN, UDE_KEY_TAB, '\t', 0);
    UDE_CHECK(ude_desktop_handle_event(&desktop, &event));
    send_text_keys(&desktop, "haseeb");
    event = ude_event_make_key(UDE_EVENT_KEY_DOWN, UDE_KEY_TAB, '\t', 0);
    UDE_CHECK(ude_desktop_handle_event(&desktop, &event));
    send_text_keys(&desktop, "unix");
    event = ude_event_make_key(UDE_EVENT_KEY_DOWN, UDE_KEY_ENTER, '\r', 0);
    UDE_CHECK(ude_desktop_handle_event(&desktop, &event));
    UDE_CHECK(!desktop.login_active);
    UDE_CHECK_EQUAL_INT(2, desktop.user_count);
    UDE_CHECK(strcmp(desktop.active_username, "haseeb") == 0);
    UDE_CHECK(ude_platform_authenticate("root", "root"));
    UDE_CHECK(ude_platform_authenticate("haseeb", "unix"));
    UDE_CHECK(!ude_platform_authenticate("haseeb", "wrong"));

    /* Log Out terminates the desktop session instead of silently re-showing it. */
    UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_SIGN_OUT));
    UDE_CHECK(desktop.exit_requested);
    UDE_CHECK(desktop.logout_requested);
    UDE_CHECK(!desktop.login_active);
    UDE_CHECK_EQUAL_INT(0, ude_wm_visible_window_count(&desktop.window_manager));

    /* A fresh login verifies through passwd/shadow. */
    desktop.exit_requested = false;
    ude_desktop_begin_login(&desktop, false);
    send_text_keys(&desktop, "haseeb");
    event = ude_event_make_key(UDE_EVENT_KEY_DOWN, UDE_KEY_TAB, '\t', 0);
    UDE_CHECK(ude_desktop_handle_event(&desktop, &event));
    send_text_keys(&desktop, "wrong");
    event = ude_event_make_key(UDE_EVENT_KEY_DOWN, UDE_KEY_ENTER, '\r', 0);
    UDE_CHECK(ude_desktop_handle_event(&desktop, &event));
    UDE_CHECK(desktop.login_active);
    ude_desktop_begin_login(&desktop, false);
    send_text_keys(&desktop, "root");
    event = ude_event_make_key(UDE_EVENT_KEY_DOWN, UDE_KEY_TAB, '\t', 0);
    UDE_CHECK(ude_desktop_handle_event(&desktop, &event));
    send_text_keys(&desktop, "root");
    event = ude_event_make_key(UDE_EVENT_KEY_DOWN, UDE_KEY_ENTER, '\r', 0);
    UDE_CHECK(ude_desktop_handle_event(&desktop, &event));
    UDE_CHECK(!desktop.login_active);
    UDE_CHECK(strcmp(desktop.active_username, "root") == 0);

    /* Exit action sets exit_requested flag. */
    desktop.exit_requested = false;
    UDE_CHECK(!desktop.exit_requested);
    UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_EXIT));
    UDE_CHECK(desktop.exit_requested);

    ude_apps_reset();
    ude_editor_window_reset();
    ude_terminal_window_reset();
    ude_fileman_window_reset();
    ude_fb_destroy(&framebuffer);
}
