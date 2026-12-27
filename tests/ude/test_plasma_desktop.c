/* ReUnix project code; not part of original Research Unix V7. */

#include <stdio.h>
#include <string.h>

#include "test_harness.h"
#include "ude/UApps.h"
#include "ude/UEditor.h"
#include "ude/UFiles.h"
#include "ude/UTerminal.h"
#include "ude/ude_desktop.h"
#include "ude/ude_fb.h"
#include "ude/ude_font.h"
#include "ude/ude_shortcut.h"
#include "ude/ude_theme.h"
#include "ude/ude_widgets.h"

#ifndef UDE_TEST_OUTPUT_DIR
#define UDE_TEST_OUTPUT_DIR "."
#endif

static void plasma_click(ude_desktop *desktop, int x, int y)
{
    ude_event event = ude_event_make_mouse(UDE_EVENT_MOUSE_DOWN, x, y, UDE_MOUSE_BUTTON_LEFT);
    UDE_CHECK(ude_desktop_handle_event(desktop, &event));
    event = ude_event_make_mouse(UDE_EVENT_MOUSE_UP, x, y, UDE_MOUSE_BUTTON_LEFT);
    UDE_CHECK(ude_desktop_handle_event(desktop, &event));
}

static void plasma_drag(ude_desktop *desktop, int from_x, int from_y, int to_x, int to_y)
{
    ude_event event = ude_event_make_mouse(UDE_EVENT_MOUSE_DOWN, from_x, from_y,
                                           UDE_MOUSE_BUTTON_LEFT);
    UDE_CHECK(ude_desktop_handle_event(desktop, &event));
    event = ude_event_make_mouse(UDE_EVENT_MOUSE_MOVE, to_x, to_y, UDE_MOUSE_BUTTON_LEFT);
    UDE_CHECK(ude_desktop_handle_event(desktop, &event));
    event = ude_event_make_mouse(UDE_EVENT_MOUSE_UP, to_x, to_y, UDE_MOUSE_BUTTON_LEFT);
    UDE_CHECK(ude_desktop_handle_event(desktop, &event));
}

static int plasma_widget_center_x(const ude_widget *widget)
{
    return widget->bounds.x + widget->bounds.width / 2;
}

static int plasma_widget_center_y(const ude_widget *widget)
{
    return widget->bounds.y + widget->bounds.height / 2;
}

static void test_theme_registry(void)
{
    UDE_CHECK(ude_theme_count() >= 6);
    UDE_CHECK(ude_theme_at(0) == ude_theme_dark());
    UDE_CHECK(ude_theme_at(1) == ude_theme_light());
    UDE_CHECK(ude_theme_is_dark(ude_theme_dark()));
    UDE_CHECK(!ude_theme_is_dark(ude_theme_light()));
    UDE_CHECK(ude_theme_by_name("Breeze Dark") != NULL);
    UDE_CHECK(ude_theme_is_dark(ude_theme_by_name("Breeze Dark")));
    UDE_CHECK(ude_theme_by_name("Nord") != NULL);
    UDE_CHECK(!ude_theme_is_dark(ude_theme_by_name("Solarized Light")));
    UDE_CHECK(ude_theme_by_name("Does Not Exist") == NULL);
    UDE_CHECK_EQUAL_INT(3, ude_theme_index_of(ude_theme_at(3)));
    UDE_CHECK(ude_theme_cycle(ude_theme_dark(), 1) == ude_theme_at(1));
    UDE_CHECK(ude_theme_cycle(ude_theme_dark(), -1) == ude_theme_at(ude_theme_count() - 1));
    UDE_CHECK(ude_theme_cycle(ude_theme_at(ude_theme_count() - 1), 1) == ude_theme_dark());
}

static void test_widget_registry(void)
{
    ude_widget_registry widgets;
    const ude_widget *widget;

    ude_widgets_init(&widgets, 1024);
    ude_widgets_layout(&widgets, 1024, 768);
    UDE_CHECK_EQUAL_INT(3, ude_widgets_enabled_count(&widgets));
    widget = ude_widgets_find(&widgets, UDE_WIDGET_CLOCK);
    UDE_CHECK(widget != NULL);
    UDE_CHECK(widget->enabled);
    UDE_CHECK(ude_widgets_at_point(&widgets, plasma_widget_center_x(widget),
                                   plasma_widget_center_y(widget)) == widget);
    UDE_CHECK(ude_widgets_at_point(&widgets, 0, 0) == NULL);

    UDE_CHECK(ude_widgets_toggle(&widgets, UDE_WIDGET_NOTES));
    UDE_CHECK_EQUAL_INT(4, ude_widgets_enabled_count(&widgets));
    UDE_CHECK(ude_widgets_is_enabled(&widgets, UDE_WIDGET_NOTES));

    widget = ude_widgets_find(&widgets, UDE_WIDGET_CLOCK);
    UDE_CHECK(ude_widgets_move(&widgets, UDE_WIDGET_CLOCK, 40, 80));
    UDE_CHECK_EQUAL_INT(40, widget->bounds.x);
    UDE_CHECK_EQUAL_INT(80, widget->bounds.y);

    UDE_CHECK(ude_widgets_set_enabled(&widgets, UDE_WIDGET_SYSTEM, false));
    UDE_CHECK(!ude_widgets_is_enabled(&widgets, UDE_WIDGET_SYSTEM));
    UDE_CHECK(ude_widgets_name(UDE_WIDGET_SYSTEM) != NULL);
    UDE_CHECK(ude_widgets_description(UDE_WIDGET_SYSTEM) != NULL);
    UDE_CHECK(ude_widgets_glyph(UDE_WIDGET_SYSTEM) != NULL);

    ude_widgets_layout(&widgets, 320, 240);
    widget = ude_widgets_find(&widgets, UDE_WIDGET_CLOCK);
    UDE_CHECK(widget->bounds.x >= 16);
    UDE_CHECK(widget->bounds.width <= 320 - 32);
}

static void test_desktop_widgets(void)
{
    ude_framebuffer framebuffer;
    ude_desktop desktop;
    const ude_widget *search;
    const ude_widget *clock;
    const ude_widget *notes;
    ude_event event;
    uint32_t before;
    uint32_t after;
    int clock_x;
    int clock_y;
    size_t note_length;

    UDE_CHECK(ude_fb_create(&framebuffer, 1024, 768, UDE_PIXEL_FORMAT_RGB888));
    ude_desktop_init(&desktop, &framebuffer, ".");
    UDE_CHECK(desktop.panel_visible);
    UDE_CHECK(desktop.dock_visible);

    ude_desktop_render(&desktop);
    before = ude_fb_checksum(&framebuffer);

    /* Clicking the Search widget opens the launcher search panel. */
    search = ude_widgets_find(&desktop.widgets, UDE_WIDGET_SEARCH);
    UDE_CHECK(search != NULL);
    plasma_click(&desktop, plasma_widget_center_x(search), plasma_widget_center_y(search));
    UDE_CHECK(desktop.search_open);
    ude_desktop_render(&desktop);
    after = ude_fb_checksum(&framebuffer);
    UDE_CHECK(before != after);

    event = ude_event_make_key(UDE_EVENT_KEY_DOWN, UDE_KEY_ESCAPE, ' ', 0);
    UDE_CHECK(ude_desktop_handle_event(&desktop, &event));
    UDE_CHECK(!desktop.search_open);

    /* Clicking the Clock widget launches the Calendar application. */
    clock = ude_widgets_find(&desktop.widgets, UDE_WIDGET_CLOCK);
    clock_x = plasma_widget_center_x(clock);
    clock_y = plasma_widget_center_y(clock);
    plasma_click(&desktop, clock_x, clock_y);
    UDE_CHECK(ude_wm_window_by_title(&desktop.window_manager, "Unix - Calendar") != NULL);

    /* Dragging a widget moves it without opening its application. */
    {
        ude_rect original = clock->bounds;
        plasma_drag(&desktop, clock_x, clock_y, clock_x + 40, clock_y + 30);
        UDE_CHECK(clock->bounds.x != original.x || clock->bounds.y != original.y);
    }

    /* Notes widget: toggled on, click focuses it, typing edits the note. */
    UDE_CHECK(ude_widgets_set_enabled(&desktop.widgets, UDE_WIDGET_NOTES, true));
    ude_widgets_layout(&desktop.widgets, framebuffer.width, framebuffer.height);
    notes = ude_widgets_find(&desktop.widgets, UDE_WIDGET_NOTES);
    UDE_CHECK(notes != NULL);
    note_length = strlen(desktop.desktop_note);
    plasma_click(&desktop, plasma_widget_center_x(notes), plasma_widget_center_y(notes));
    UDE_CHECK(desktop.notes_editing);
    event = ude_event_make_key(UDE_EVENT_KEY_DOWN, 'H', 'H', 0);
    UDE_CHECK(ude_desktop_handle_event(&desktop, &event));
    event = ude_event_make_key(UDE_EVENT_KEY_DOWN, 'i', 'i', 0);
    UDE_CHECK(ude_desktop_handle_event(&desktop, &event));
    UDE_CHECK(strlen(desktop.desktop_note) == note_length + 2);
    UDE_CHECK(strstr(desktop.desktop_note, "Hi") != NULL);

    ude_desktop_render(&desktop);
    UDE_CHECK(ude_fb_write_ppm(&framebuffer, UDE_TEST_OUTPUT_DIR "/ude_plasma_widgets.ppm"));

    ude_apps_reset();
    ude_editor_window_reset();
    ude_terminal_window_reset();
    ude_fileman_window_reset();
    ude_fb_destroy(&framebuffer);
}

static void test_settings_centre(void)
{
    ude_framebuffer framebuffer;
    ude_desktop desktop;
    ude_window *settings;
    ude_rect content;
    int tab_width;
    int tab_gap = 4;
    int x;
    int y;

    UDE_CHECK(ude_fb_create(&framebuffer, 1024, 768, UDE_PIXEL_FORMAT_RGB888));
    ude_desktop_init(&desktop, &framebuffer, ".");
    UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_OPEN_SETTINGS));
    settings = ude_wm_window_by_title(&desktop.window_manager, "Unix - Settings");
    UDE_CHECK(settings != NULL);
    content = ude_wm_window_content_area(settings);
    tab_width = (content.width - 24 - tab_gap * 7) / 8;

    /* Widgets page: toggle the Notes widget from Settings. */
    {
        bool before = ude_widgets_is_enabled(&desktop.widgets, UDE_WIDGET_NOTES);
        x = content.x + 12 + 4 * (tab_width + tab_gap) + tab_width / 2;
        y = content.y + 20;
        plasma_click(&desktop, x, y);
        UDE_CHECK_EQUAL_INT(4, desktop.settings_page);
        x = content.x + 16 + (content.width - 32) / 2;
        y = content.y + 40 + 3 * 44 + 19;
        plasma_click(&desktop, x, y);
        UDE_CHECK(ude_widgets_is_enabled(&desktop.widgets, UDE_WIDGET_NOTES) != before);
    }

    /* Appearance page: select the third theme in the gallery. */
    x = content.x + 12 + tab_width / 2;
    y = content.y + 20;
    plasma_click(&desktop, x, y);
    UDE_CHECK_EQUAL_INT(0, desktop.settings_page);
    x = content.x + 16 + 100;
    y = content.y + 96 + 26 + 11;
    plasma_click(&desktop, x, y);
    UDE_CHECK(desktop.theme == ude_theme_at(2));

    /* Desktop page: hide the panel; the work area grows to the top edge. */
    x = content.x + 12 + (tab_width + tab_gap) + tab_width / 2;
    y = content.y + 20;
    plasma_click(&desktop, x, y);
    UDE_CHECK_EQUAL_INT(1, desktop.settings_page);
    x = content.x + 16 + 100;
    y = content.y + 40 + 13;
    plasma_click(&desktop, x, y);
    UDE_CHECK(!desktop.panel_visible);
    UDE_CHECK_EQUAL_INT(0, desktop.window_manager.work_area.y);
    plasma_click(&desktop, x, y);
    UDE_CHECK(desktop.panel_visible);
    UDE_CHECK_EQUAL_INT(UDE_DESKTOP_TOP_PANEL_HEIGHT, desktop.window_manager.work_area.y);

    ude_desktop_render(&desktop);
    UDE_CHECK(ude_fb_write_ppm(&framebuffer, UDE_TEST_OUTPUT_DIR "/ude_plasma_settings.ppm"));

    ude_apps_reset();
    ude_editor_window_reset();
    ude_terminal_window_reset();
    ude_fileman_window_reset();
    ude_fb_destroy(&framebuffer);
}

static void test_task_switcher_and_tray(void)
{
    ude_framebuffer framebuffer;
    ude_desktop desktop;
    ude_window *active_before;
    ude_window *active_after;
    ude_event event;
    UDE_CHECK(ude_fb_create(&framebuffer, 1024, 768, UDE_PIXEL_FORMAT_RGB888));
    ude_desktop_init(&desktop, &framebuffer, ".");

    /* Every catalog icon, including the ninth and tenth entries, is now created. */
    UDE_CHECK_EQUAL_INT(10, desktop.icon_count);

    UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_LAUNCH_TERMINAL));
    UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_LAUNCH_FILE_MANAGER));
    active_before = ude_wm_active_window(&desktop.window_manager);

    UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_SWITCHER_NEXT));
    UDE_CHECK(desktop.switcher_open);
    UDE_CHECK(desktop.switcher_count >= 2);
    active_after = ude_wm_active_window(&desktop.window_manager);
    UDE_CHECK(active_after != NULL);
    UDE_CHECK(active_after != active_before);

    UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_SWITCHER_NEXT));
    UDE_CHECK(desktop.switcher_open);
    event = ude_event_make_key(UDE_EVENT_KEY_DOWN, UDE_KEY_ESCAPE, ' ', 0);
    UDE_CHECK(ude_desktop_handle_event(&desktop, &event));
    UDE_CHECK(!desktop.switcher_open);

    /* Alt+Tab is bound to the switcher. */
    {
        ude_desktop_action matched = UDE_DESKTOP_ACTION_NONE;
        event = ude_event_make_key(UDE_EVENT_KEY_DOWN, UDE_KEY_TAB, '\t', UDE_MODIFIER_ALT);
        UDE_CHECK(ude_shortcuts_match(&desktop.shortcuts, &event, &matched));
        UDE_CHECK_EQUAL_INT(UDE_DESKTOP_ACTION_SWITCHER_NEXT, matched);
        event = ude_event_make_key(UDE_EVENT_KEY_DOWN, UDE_KEY_TAB, '\t',
                                   UDE_MODIFIER_ALT | UDE_MODIFIER_SHIFT);
        UDE_CHECK(ude_shortcuts_match(&desktop.shortcuts, &event, &matched));
        UDE_CHECK_EQUAL_INT(UDE_DESKTOP_ACTION_SWITCHER_PREVIOUS, matched);
    }

    /* Panel indicators and actions toggle their panels. */
    UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_OPEN_NOTIFICATIONS));
    UDE_CHECK(desktop.notification_center_open);
    UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_OPEN_NOTIFICATIONS));
    UDE_CHECK(!desktop.notification_center_open);
    {
        ude_rect indicator =
            ude_desktop_indicator_rect(&desktop, UDE_DESKTOP_INDICATOR_CLIPBOARD);
        int ix = indicator.x + indicator.width / 2;
        int iy = indicator.y + indicator.height / 2;

        plasma_click(&desktop, ix, iy);
        UDE_CHECK(desktop.clipboard_open);
        plasma_click(&desktop, ix, iy);
        UDE_CHECK(!desktop.clipboard_open);
    }

    /* Escape closes the start menu. */
    plasma_click(&desktop, 26, framebuffer.height - UDE_DESKTOP_TASKBAR_HEIGHT + 14);
    UDE_CHECK(desktop.start_menu_open);
    event = ude_event_make_key(UDE_EVENT_KEY_DOWN, UDE_KEY_ESCAPE, ' ', 0);
    UDE_CHECK(ude_desktop_handle_event(&desktop, &event));
    UDE_CHECK(!desktop.start_menu_open);

    ude_apps_reset();
    ude_editor_window_reset();
    ude_terminal_window_reset();
    ude_fileman_window_reset();
    ude_fb_destroy(&framebuffer);
}

static void test_lock_screen(void)
{
    ude_framebuffer framebuffer;
    ude_desktop desktop;
    ude_event event;

    ude_test_reset_accounts();
    UDE_CHECK(ude_test_add_account("root", "root", 1));
    UDE_CHECK(ude_fb_create(&framebuffer, 1024, 768, UDE_PIXEL_FORMAT_RGB888));
    ude_desktop_init(&desktop, &framebuffer, ".");

    UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_LOCK_SESSION));
    UDE_CHECK(desktop.lock_active);

    /* Keys must not reach windows while locked; they drive the lock field. */
    for (const char *cursor = "root"; *cursor != '\0'; cursor++) {
        event = ude_event_make_key(UDE_EVENT_KEY_DOWN, *cursor, *cursor, 0);
        UDE_CHECK(ude_desktop_handle_event(&desktop, &event));
    }
    UDE_CHECK(strcmp(desktop.lock_password, "root") == 0);
    event = ude_event_make_key(UDE_EVENT_KEY_DOWN, UDE_KEY_ENTER, '\r', 0);
    UDE_CHECK(ude_desktop_handle_event(&desktop, &event));
    UDE_CHECK(!desktop.lock_active);

    /* Wrong password keeps the session locked and reports an error. */
    UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_LOCK_SESSION));
    for (const char *cursor = "wrong"; *cursor != '\0'; cursor++) {
        event = ude_event_make_key(UDE_EVENT_KEY_DOWN, *cursor, *cursor, 0);
        UDE_CHECK(ude_desktop_handle_event(&desktop, &event));
    }
    event = ude_event_make_key(UDE_EVENT_KEY_DOWN, UDE_KEY_ENTER, '\r', 0);
    UDE_CHECK(ude_desktop_handle_event(&desktop, &event));
    UDE_CHECK(desktop.lock_active);
    UDE_CHECK(desktop.lock_error[0] != '\0');
    UDE_CHECK(desktop.lock_password[0] == '\0');

    /* Escape does not dismiss the lock screen; only the account password does. */
    event = ude_event_make_key(UDE_EVENT_KEY_DOWN, UDE_KEY_ESCAPE, ' ', 0);
    UDE_CHECK(ude_desktop_handle_event(&desktop, &event));
    UDE_CHECK(desktop.lock_active);
    for (const char *cursor = "root"; *cursor != '\0'; cursor++) {
        event = ude_event_make_key(UDE_EVENT_KEY_DOWN, *cursor, *cursor, 0);
        UDE_CHECK(ude_desktop_handle_event(&desktop, &event));
    }
    event = ude_event_make_key(UDE_EVENT_KEY_DOWN, UDE_KEY_ENTER, '\r', 0);
    UDE_CHECK(ude_desktop_handle_event(&desktop, &event));
    UDE_CHECK(!desktop.lock_active);

    ude_apps_reset();
    ude_editor_window_reset();
    ude_terminal_window_reset();
    ude_fileman_window_reset();
    ude_fb_destroy(&framebuffer);
}

static void test_quick_settings(void)
{
    ude_framebuffer framebuffer;
    ude_desktop desktop;
    ude_rect panel;
    ude_rect row;
    const ude_theme *before_theme;
    uint32_t before_checksum;
    uint32_t after_checksum;

    UDE_CHECK(ude_fb_create(&framebuffer, 1024, 768, UDE_PIXEL_FORMAT_RGB888));
    ude_desktop_init(&desktop, &framebuffer, ".");
    UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_OPEN_QUICK_SETTINGS));
    UDE_CHECK(desktop.quick_settings_open);
    panel = ude_rect_make(framebuffer.width - 280, UDE_DESKTOP_TOP_PANEL_HEIGHT, 280,
                          framebuffer.height - UDE_DESKTOP_TOP_PANEL_HEIGHT -
                              UDE_DESKTOP_TASKBAR_HEIGHT);

    /* Reduce Motion toggle (row 1). */
    {
        bool before = desktop.reduce_motion;
        row = ude_rect_make(panel.x + 12, panel.y + 40 + 32, panel.width - 24, 28);
        plasma_click(&desktop, row.x + row.width / 2, row.y + row.height / 2);
        UDE_CHECK(desktop.reduce_motion != before);
    }

    /* Theme cycle button (row 3). */
    before_theme = desktop.theme;
    row = ude_rect_make(panel.x + 12, panel.y + 40 + 3 * 32, panel.width - 24, 28);
    plasma_click(&desktop, row.x + row.width / 2, row.y + row.height / 2);
    UDE_CHECK(desktop.theme != before_theme);

    /* Night Light tints the rendered scene. */
    ude_desktop_render(&desktop);
    before_checksum = ude_fb_checksum(&framebuffer);
    row = ude_rect_make(panel.x + 12, panel.y + 40 + 2 * 32, panel.width - 24, 28);
    plasma_click(&desktop, row.x + row.width / 2, row.y + row.height / 2);
    UDE_CHECK(desktop.night_light);
    ude_desktop_render(&desktop);
    after_checksum = ude_fb_checksum(&framebuffer);
    UDE_CHECK(before_checksum != after_checksum);

    /* Close button (row 6). */
    row = ude_rect_make(panel.x + 12, panel.y + 40 + 6 * 32, panel.width - 24, 28);
    plasma_click(&desktop, row.x + row.width / 2, row.y + row.height / 2);
    UDE_CHECK(!desktop.quick_settings_open);

    ude_apps_reset();
    ude_editor_window_reset();
    ude_terminal_window_reset();
    ude_fileman_window_reset();
    ude_fb_destroy(&framebuffer);
}

static void test_notification_and_clipboard_panels(void)
{
    ude_framebuffer framebuffer;
    ude_desktop desktop;
    ude_rect panel;

    UDE_CHECK(ude_fb_create(&framebuffer, 1024, 768, UDE_PIXEL_FORMAT_RGB888));
    ude_desktop_init(&desktop, &framebuffer, ".");

    (void)ude_notifications_push(&desktop.notifications, "Build finished",
                                 "All UDE suites passed", "ctest", 1, 1000);
    (void)ude_notifications_push(&desktop.notifications, "Disk warning",
                                 "Root filesystem is nearly full", "kernel", 2, 2000);
    UDE_CHECK_EQUAL_INT(2, desktop.notifications.count);
    UDE_CHECK_EQUAL_INT(2, desktop.notifications.unread_count);

    UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_OPEN_NOTIFICATIONS));
    UDE_CHECK(desktop.notification_center_open);
    panel = ude_rect_make(framebuffer.width - 320, UDE_DESKTOP_TOP_PANEL_HEIGHT, 320,
                          framebuffer.height - UDE_DESKTOP_TOP_PANEL_HEIGHT -
                              UDE_DESKTOP_TASKBAR_HEIGHT);

    /* Mark Read control. */
    {
        ude_rect control = ude_rect_make(panel.x + 12, panel.y + 36, 92, 24);
        plasma_click(&desktop, control.x + control.width / 2, control.y + control.height / 2);
        UDE_CHECK_EQUAL_INT(0, desktop.notifications.unread_count);
    }

    /* Do Not Disturb control. */
    {
        ude_rect control = ude_rect_make(panel.x + 12 + 200, panel.y + 36, 92, 24);
        plasma_click(&desktop, control.x + control.width / 2, control.y + control.height / 2);
        UDE_CHECK(desktop.notifications.do_not_disturb);
    }

    /* Dismiss the newest item by clicking its card. */
    {
        ude_rect card = ude_rect_make(panel.x + 12, panel.y + 68, panel.width - 24, 42);
        int before = desktop.notifications.count;
        plasma_click(&desktop, card.x + card.width / 2, card.y + card.height / 2);
        UDE_CHECK_EQUAL_INT(before - 1, desktop.notifications.count);
    }

    /* Clear All control. */
    {
        ude_rect control = ude_rect_make(panel.x + 12 + 100, panel.y + 36, 92, 24);
        plasma_click(&desktop, control.x + control.width / 2, control.y + control.height / 2);
        UDE_CHECK_EQUAL_INT(0, desktop.notifications.count);
    }

    /* Clipboard history: clicking an older entry restores it. */
    ude_clipboard_set("alpha");
    ude_clipboard_set("beta");
    UDE_CHECK(strcmp(ude_clipboard_get(), "beta") == 0);
    UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_OPEN_CLIPBOARD));
    UDE_CHECK(desktop.clipboard_open);
    panel = ude_rect_make(framebuffer.width - 340, UDE_DESKTOP_TOP_PANEL_HEIGHT, 340,
                          framebuffer.height - UDE_DESKTOP_TOP_PANEL_HEIGHT -
                              UDE_DESKTOP_TASKBAR_HEIGHT);
    {
        ude_rect row = ude_rect_make(panel.x + 12, panel.y + 40 + 26, panel.width - 24, 22);
        plasma_click(&desktop, row.x + row.width / 2, row.y + row.height / 2);
        UDE_CHECK(strcmp(ude_clipboard_get(), "alpha") == 0);
        UDE_CHECK(!desktop.clipboard_open);
    }

    ude_apps_reset();
    ude_editor_window_reset();
    ude_terminal_window_reset();
    ude_fileman_window_reset();
    ude_fb_destroy(&framebuffer);
}

static void test_popup_and_overview(void)
{
    ude_framebuffer framebuffer;
    ude_desktop desktop;
    ude_notification popup;
    ude_window *first;
    ude_window *second;
    ude_rect popup_rect;
    ude_rect panel;
    uint32_t without_popup;
    uint32_t with_popup;

    UDE_CHECK(ude_fb_create(&framebuffer, 1024, 768, UDE_PIXEL_FORMAT_RGB888));
    ude_desktop_init(&desktop, &framebuffer, ".");
    ude_desktop_render(&desktop);
    without_popup = ude_fb_checksum(&framebuffer);

    (void)ude_notifications_push(&desktop.notifications, "Toast", "Body text", "test", 1,
                                 ude_platform_ticks_milliseconds());
    ude_desktop_render(&desktop);
    with_popup = ude_fb_checksum(&framebuffer);
    UDE_CHECK(without_popup != with_popup);
    UDE_CHECK(ude_notifications_popup(&desktop.notifications,
                                      ude_platform_ticks_milliseconds(), &popup));

    /* Clicking the toast opens the notification centre and hides the toast. */
    popup_rect = ude_rect_make(framebuffer.width - 320,
                               framebuffer.height - UDE_DESKTOP_TASKBAR_HEIGHT - 86, 300, 68);
    plasma_click(&desktop, popup_rect.x + 40, popup_rect.y + 20);
    UDE_CHECK(desktop.notification_center_open);
    UDE_CHECK(desktop.notifications.popup_identifier < 0);

    /* Overview thumbnails focus the clicked window. */
    UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_LAUNCH_TERMINAL));
    UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_LAUNCH_FILE_MANAGER));
    first = ude_wm_window_by_title(&desktop.window_manager, "Unix - Terminal");
    second = ude_wm_window_by_title(&desktop.window_manager, "Unix - Files");
    UDE_CHECK(first != NULL && second != NULL);
    ude_wm_focus_window(&desktop.window_manager, first);

    UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_OPEN_OVERVIEW));
    UDE_CHECK(desktop.overview_open);
    panel = ude_rect_make(0, UDE_DESKTOP_TOP_PANEL_HEIGHT, framebuffer.width,
                          framebuffer.height - UDE_DESKTOP_TOP_PANEL_HEIGHT -
                              UDE_DESKTOP_TASKBAR_HEIGHT);
    plasma_click(&desktop, panel.x + 16 + 160 + 75, panel.y + 50 + 50);
    UDE_CHECK(!desktop.overview_open);
    UDE_CHECK(ude_wm_active_window(&desktop.window_manager) == second);

    ude_apps_reset();
    ude_editor_window_reset();
    ude_terminal_window_reset();
    ude_fileman_window_reset();
    ude_fb_destroy(&framebuffer);
}

static void test_platform_guards(void)
{
    char buffer[64];
    size_t length = 0;
    char error[64];

    /* Directories and special files must be refused instead of blocking. */
    error[0] = '\0';
    UDE_CHECK(!ude_platform_read_file(".", buffer, sizeof(buffer), &length, error,
                                      sizeof(error)));
    UDE_CHECK(error[0] != '\0');
    UDE_CHECK(length == 0);
}

void ude_test_plasma_desktop(void)
{
    test_platform_guards();
    test_theme_registry();
    test_widget_registry();
    test_desktop_widgets();
    test_settings_centre();
    test_task_switcher_and_tray();
    test_lock_screen();
    test_quick_settings();
    test_notification_and_clipboard_panels();
    test_popup_and_overview();
}
