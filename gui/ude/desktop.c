/* ReUnix project code; not part of original Research Unix V7.
 * Fullscreen ReUnix UDE desktop shell with a classic two-panel MATE-like layout:
 * top panel with Applications/Places/System menus and tray/clock, bottom panel
 * with Show Desktop, window list, workspace switcher and trash, desktop icons,
 * right-click context menu, Unix Apps, Unix Editor, Unix Calculator, Unix Monitor,
 * Unix Calendar, Unix Utils, Unix Settings, frosted-glass Login/Setup screen, and
 * fast dirty-cursor rendering. */

#include "ude/ude_desktop.h"
#include "monitor.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "reunix/version.h"

#include "ude/UApps.h"
#include "ude/UAppsExtra.h"
#include "ude/UGames.h"
#include "ude/USnake.h"
#include "ude/UEditor.h"
#include "ude/UFiles.h"
#include "ude/ude_font.h"
#include "ude/ude_platform.h"
#include "ude/UTerminal.h"
#include "ude/ude_catalog.h"

#define UDE_START_MENU_COUNT 12
#define UDE_DOUBLE_CLICK_MS 1500U
#define UDE_WALLPAPER_COUNT 4

typedef struct ude_menu_item {
    const char *label;
    ude_desktop_action action;
} ude_menu_item;

/* Single consolidated "Applications" menu driven by the shared app catalog.
 * Replaces the old five duplicated top menus (Applications, Utilities, View,
 * Settings, Help) with one menu so app names and lists appear only once.
 */
static const ude_app_catalog_entry *catalog = NULL;
static int catalog_count = 0;

static void desktop_load_catalog(void)
{
    catalog = ude_catalog_entries();
    catalog_count = ude_catalog_count();
}

/* Start menu items are now drawn from the shared app catalog (pinned first,
 * then the rest). Fallback to the original static list when the catalog is
 * empty (for example during early init or tests).
 */
static const ude_app_catalog_entry *start_menu_items = NULL;
static int start_menu_count = 0;

/* Fallback start menu items using the catalog entry layout (for when the
 * shared catalog is unavailable, e.g. during early init or tests).
 */
static const ude_app_catalog_entry ude_start_menu_fallback[] = {
    {0, "Apps", "Apps", "System", "::", {0x06, 0xb6, 0xd4},
     UDE_DESKTOP_ACTION_OPEN_APP_MANAGER, false, "MODERN"},
    {0, "Terminal", "Term", "System", ">_", {0x22, 0xc5, 0x5e},
     UDE_DESKTOP_ACTION_LAUNCH_TERMINAL, false, "MODERN"},
    {0, "Files", "Files", "System", "[]", {0x3d, 0xae, 0xe9},
     UDE_DESKTOP_ACTION_LAUNCH_FILE_MANAGER, false, "MODERN"},
    {0, "Editor", "Edit", "Office", "Ed", {0xf5, 0x9e, 0x0b},
     UDE_DESKTOP_ACTION_LAUNCH_TEXT_EDITOR, false, "MODERN"},
    {0, "Paint", "Paint", "Graphics", "Pt", {0xa8, 0x55, 0xf7},
     UDE_DESKTOP_ACTION_OPEN_PAINT, false, "MODERN"},
    {0, "Trash", "Trash", "System", "Tr", {0xef, 0x44, 0x44},
     UDE_DESKTOP_ACTION_OPEN_TRASH, false, "MODERN"},
    {0, "Calculator", "Calc", "Utilities", "+=", {0x06, 0xb6, 0xd4},
     UDE_DESKTOP_ACTION_OPEN_CALCULATOR, false, "MODERN"},
    {0, "Calendar", "Clock", "Utilities", "31", {0xec, 0x48, 0x99},
     UDE_DESKTOP_ACTION_OPEN_CLOCK, false, "MODERN"},
    {0, "Monitor", "Sysmon", "System", "%%", {0x8b, 0x5c, 0xf6},
     UDE_DESKTOP_ACTION_OPEN_SYSMON, false, "MODERN"},
    {0, "Utilities", "Utils", "AT&T Unix", "$ ", {0x10, 0xb9, 0x81},
     UDE_DESKTOP_ACTION_OPEN_CMD_BROWSER, false, "MODERN"},
    {0, "Settings", "Prefs", "System", "* ", {0xf4, 0x3f, 0x5e},
     UDE_DESKTOP_ACTION_OPEN_SETTINGS, false, "MODERN"},
    {0, "Nuklear Studio", "UNuklear", "Utilities", "Nk", {0x14, 0xb8, 0xa6},
     UDE_DESKTOP_ACTION_OPEN_NUKLEAR, false, "MODERN"},
    {0, "Games", "Games", "Games", "Gm", {0xa8, 0x55, 0xf7},
     UDE_DESKTOP_ACTION_OPEN_GAMES, false, "MODERN"},
    {0, "Snake", "Snake", "Games", "Sn", {0x22, 0xc5, 0x5e},
     UDE_DESKTOP_ACTION_OPEN_SNAKE, false, "MODERN"},
    {0, "Lock Screen", "Lock", "System", "@|", {0xdc, 0x26, 0x26},
     UDE_DESKTOP_ACTION_LOCK_SESSION, false, "MODERN"},
    {0, "Log Out", "Out", "System", "->", {0xdc, 0x26, 0x26},
     UDE_DESKTOP_ACTION_SIGN_OUT, false, "MODERN"},
};

static void desktop_load_start_menu(void)
{
    start_menu_items = NULL;
    start_menu_count = 0;
    if (catalog == NULL) {
        start_menu_items = ude_start_menu_fallback;
        start_menu_count = (int)(sizeof(ude_start_menu_fallback) / sizeof(ude_start_menu_fallback[0]));
        return;
    }
    for (int i = 0; i < catalog_count; i++) {
        if (catalog[i].pinned) {
            start_menu_items = &catalog[i];
            start_menu_count = 1;
            for (int j = i + 1; j < catalog_count; j++) {
                if (catalog[j].pinned) {
                    start_menu_count++;
                }
            }
            break;
        }
    }
}

const ude_menu_item ude_context_menu_items[] = {
    {"Apps", UDE_DESKTOP_ACTION_OPEN_APP_MANAGER},
    {"Terminal", UDE_DESKTOP_ACTION_LAUNCH_TERMINAL},
    {"Files", UDE_DESKTOP_ACTION_LAUNCH_FILE_MANAGER},
    {"Editor", UDE_DESKTOP_ACTION_LAUNCH_TEXT_EDITOR},
    {"Settings", UDE_DESKTOP_ACTION_OPEN_SETTINGS},
    {"Toggle Theme", UDE_DESKTOP_ACTION_TOGGLE_THEME},
    {"Toggle Icons", UDE_DESKTOP_ACTION_TOGGLE_ICONS},
    {"Lock Screen", UDE_DESKTOP_ACTION_LOCK_SESSION},
    {"Log Out", UDE_DESKTOP_ACTION_SIGN_OUT},
};
#define UDE_CONTEXT_MENU_COUNT (int)(sizeof(ude_context_menu_items) / sizeof(ude_context_menu_items[0]))
#define UDE_ICON_CONTEXT_MENU_COUNT 4

static void desktop_update_work_area(ude_desktop *desktop)
{
    int top;
    int bottom;

    if (desktop == NULL || desktop->framebuffer == NULL) {
        return;
    }
    top = desktop->panel_visible ? UDE_DESKTOP_TOP_PANEL_HEIGHT : 0;
    bottom = desktop->dock_visible ? UDE_DESKTOP_TASKBAR_HEIGHT : 0;
    desktop->window_manager.work_area =
        ude_rect_make(0, top, desktop->framebuffer->width,
                      desktop->framebuffer->height - top - bottom);
}

static bool desktop_needs_redraw(const ude_desktop *desktop, ude_rect rect)
{
    if (desktop == NULL) {
        return false;
    }
    if (!desktop->frame_partial) {
        return true;
    }
    return ude_rects_intersect(desktop->frame_dirty_rect, rect);
}

static void mark_scene_dirty(ude_desktop *desktop)
{
    ude_compositor_invalidate_all(&desktop->compositor);
    desktop->scene_dirty = true;
    desktop->dirty_full = true;
    desktop->has_dirty_rect = false;
}

static void mark_rect_dirty(ude_desktop *desktop, ude_rect rect)
{
    int cx1 = rect.x < 0 ? 0 : rect.x;
    int cy1 = rect.y < 0 ? 0 : rect.y;
    int cx2 = rect.x + rect.width;
    int cy2 = rect.y + rect.height;
    ude_rect clipped;

    if (cx2 > desktop->framebuffer->width) {
        cx2 = desktop->framebuffer->width;
    }
    if (cy2 > desktop->framebuffer->height) {
        cy2 = desktop->framebuffer->height;
    }
    if (cx2 <= cx1 || cy2 <= cy1) {
        return;
    }
    clipped = ude_rect_make(cx1, cy1, cx2 - cx1, cy2 - cy1);

    desktop->scene_dirty = true;
    if (desktop->dirty_full) {
        return;
    }
    if (!desktop->has_dirty_rect) {
        desktop->dirty_rect = clipped;
        desktop->has_dirty_rect = true;
    } else {
        int x1 = desktop->dirty_rect.x < clipped.x ? desktop->dirty_rect.x : clipped.x;
        int y1 = desktop->dirty_rect.y < clipped.y ? desktop->dirty_rect.y : clipped.y;
        int rx1 = desktop->dirty_rect.x + desktop->dirty_rect.width;
        int rx2 = clipped.x + clipped.width;
        int ry1 = desktop->dirty_rect.y + desktop->dirty_rect.height;
        int ry2 = clipped.y + clipped.height;
        int x2 = rx1 > rx2 ? rx1 : rx2;
        int y2 = ry1 > ry2 ? ry1 : ry2;
        desktop->dirty_rect = ude_rect_make(x1, y1, x2 - x1, y2 - y1);
    }
}

static void start_window_anim(ude_desktop *desktop, ude_rect from, ude_rect to)
{
    (void)from;
    (void)to;
    /* Window operations (open, close, minimize, maximize, move) are applied
     * immediately. The old outline animation cost an extra display tick per
     * frame and drew a rectangle that did not match the real window, which
     * made closing and moving windows feel laggy and glitchy. */
    if (desktop != NULL) {
        mark_scene_dirty(desktop);
    }
}

static bool point_in_rect(int x, int y, ude_rect rect)
{
    return x >= rect.x && y >= rect.y && x < rect.x + rect.width && y < rect.y + rect.height;
}

/* Pick readable ink for a filled header, matching the compositor's titlebar rule. */
static ude_color title_ink(const ude_theme *theme, ude_color background)
{
    int luminance =
        (background.red * 299 + background.green * 587 + background.blue * 114) / 1000;
    return luminance > 150 ? theme->text : theme->title_text;
}

/* Classic top panel menubar: Applications, Places and System menus. */
#define UDE_TOP_MENU_COUNT 3

static const char *top_menu_titles[UDE_TOP_MENU_COUNT] = {"Applications", "Places", "System"};

typedef struct ude_top_menu_entry {
    const char *label;
    ude_desktop_action action;
} ude_top_menu_entry;

static const ude_top_menu_entry places_menu_items[] = {
    {"Home Folder", UDE_DESKTOP_ACTION_LAUNCH_FILE_MANAGER},
    {"Computer", UDE_DESKTOP_ACTION_OPEN_DEVICES},
    {"Trash", UDE_DESKTOP_ACTION_OPEN_TRASH},
    {"Search Files", UDE_DESKTOP_ACTION_OPEN_SEARCH},
};

static const ude_top_menu_entry system_menu_items[] = {
    {"Preferences", UDE_DESKTOP_ACTION_OPEN_SETTINGS},
    {"System Monitor", UDE_DESKTOP_ACTION_OPEN_SYSMON},
    {"System Info", UDE_DESKTOP_ACTION_OPEN_SYSTEM_INFO},
    {"Lock Screen", UDE_DESKTOP_ACTION_LOCK_SESSION},
    {"Log Out", UDE_DESKTOP_ACTION_SIGN_OUT},
};

#define UDE_PLACES_MENU_COUNT ((int)(sizeof(places_menu_items) / sizeof(places_menu_items[0])))
#define UDE_SYSTEM_MENU_COUNT ((int)(sizeof(system_menu_items) / sizeof(system_menu_items[0])))

static int
top_menu_item_count(int menu_index)
{
    if (menu_index == 1) {
        return UDE_PLACES_MENU_COUNT;
    }
    if (menu_index == 2) {
        return UDE_SYSTEM_MENU_COUNT;
    }
    return catalog_count;
}

static ude_rect
menu_button_rect(int menu_index)
{
    int x = 8;
    for (int i = 0; i < menu_index; i++) {
        x += ude_font_text_width(top_menu_titles[i], 1) + 14 + 4;
    }
    return ude_rect_make(x, 3, ude_font_text_width(top_menu_titles[menu_index], 1) + 14,
                         UDE_DESKTOP_TOP_PANEL_HEIGHT - 6);
}

static ude_rect
menu_dropdown_rect(int menu_index)
{
    ude_rect button = menu_button_rect(menu_index);
    int item_height = 24;
    int height = top_menu_item_count(menu_index) * item_height + 6;
    int width = (menu_index == 0) ? 196 : 176;
    return ude_rect_make(button.x, UDE_DESKTOP_TOP_PANEL_HEIGHT, width, height);
}

static ude_rect
menu_item_rect(int menu_index, int item_index)
{
    ude_rect dropdown = menu_dropdown_rect(menu_index);
    return ude_rect_make(dropdown.x + 3, dropdown.y + 3 + item_index * 24, dropdown.width - 6, 22);
}

static ude_rect
start_button_rect(const ude_desktop *desktop)
{
    int bar_y = desktop->framebuffer->height - UDE_DESKTOP_TASKBAR_HEIGHT;
    return ude_rect_make(8, bar_y + 4, 44, UDE_DESKTOP_TASKBAR_HEIGHT - 8);
}

/* Kickoff-style application launcher panel (KDE Plasma look, native C11). */
#define UDE_KICKOFF_SIDEBAR_WIDTH 118
#define UDE_KICKOFF_VISIBLE_ITEMS 8

static ude_rect
start_menu_rect(const ude_desktop *desktop)
{
    int bar_y = desktop->framebuffer->height - UDE_DESKTOP_TASKBAR_HEIGHT;
    int width = 460;
    int height = 392;
    int available_width = desktop->framebuffer->width - 16;
    int available_height = desktop->framebuffer->height - UDE_DESKTOP_TOP_PANEL_HEIGHT -
                           UDE_DESKTOP_TASKBAR_HEIGHT - 12;

    if (width > available_width)
        width = available_width;
    if (width < 300)
        width = 300;
    if (height > available_height)
        height = available_height;
    if (height < 220)
        height = 220;
    if (bar_y - height < UDE_DESKTOP_TOP_PANEL_HEIGHT + 4)
        height = bar_y - UDE_DESKTOP_TOP_PANEL_HEIGHT - 8;
    if (height < 160)
        height = 160;
    return ude_rect_make(8, bar_y - height, width, height);
}

static ude_rect
launcher_category_rect(const ude_desktop *desktop, int index)
{
    ude_rect menu = start_menu_rect(desktop);
    return ude_rect_make(menu.x + 6, menu.y + 38 + index * 30, UDE_KICKOFF_SIDEBAR_WIDTH - 12,
                         26);
}

static ude_rect
launcher_search_rect(const ude_desktop *desktop)
{
    ude_rect menu = start_menu_rect(desktop);
    return ude_rect_make(menu.x + UDE_KICKOFF_SIDEBAR_WIDTH + 8, menu.y + 38,
                         menu.width - UDE_KICKOFF_SIDEBAR_WIDTH - 16, 24);
}

static ude_rect
launcher_item_rect(const ude_desktop *desktop, int index)
{
    ude_rect menu = start_menu_rect(desktop);
    return ude_rect_make(menu.x + UDE_KICKOFF_SIDEBAR_WIDTH + 8, menu.y + 70 + index * 34,
                         menu.width - UDE_KICKOFF_SIDEBAR_WIDTH - 16, 30);
}

static ude_rect
launcher_leave_rect(const ude_desktop *desktop, int index)
{
    ude_rect menu = start_menu_rect(desktop);
    int gap = 6;
    int width = (menu.width - 12 - gap * (UDE_KDE_LEAVE_COUNT - 1)) / UDE_KDE_LEAVE_COUNT;
    return ude_rect_make(menu.x + 6 + index * (width + gap), menu.y + menu.height - 34, width,
                         28);
}

static ude_rect
context_menu_rect(const ude_desktop *desktop)
{
    int count = (desktop->context_menu_icon_index >= 0) ? UDE_ICON_CONTEXT_MENU_COUNT : UDE_CONTEXT_MENU_COUNT;
    int height = count * 24 + 8;
    int x = desktop->context_menu_x;
    int y = desktop->context_menu_y;
    if (x + 188 > desktop->framebuffer->width) {
        x = desktop->framebuffer->width - 192;
    }
    if (y + height > desktop->framebuffer->height - UDE_DESKTOP_TASKBAR_HEIGHT) {
        y = desktop->framebuffer->height - UDE_DESKTOP_TASKBAR_HEIGHT - height - 4;
    }
    if (x < 4) {
        x = 4;
    }
    if (y < UDE_DESKTOP_TOP_PANEL_HEIGHT + 2) {
        y = UDE_DESKTOP_TOP_PANEL_HEIGHT + 2;
    }
    return ude_rect_make(x, y, 188, height);
}

static ude_rect
context_menu_item_rect(const ude_desktop *desktop, int item_index)
{
    ude_rect box = context_menu_rect(desktop);
    return ude_rect_make(box.x + 4, box.y + 4 + item_index * 24, box.width - 8, 22);
}

#define UDE_TASKBAR_MENU_COUNT 3

static ude_rect
taskbar_menu_rect(const ude_desktop *desktop)
{
    int width = 156;
    int height = UDE_TASKBAR_MENU_COUNT * 24 + 8;
    int x = desktop->taskbar_menu_x;
    int y;

    if (desktop->taskbar_menu_y < desktop->framebuffer->height - UDE_DESKTOP_TASKBAR_HEIGHT) {
        y = desktop->taskbar_menu_y;
        if (y + height > desktop->framebuffer->height - UDE_DESKTOP_TASKBAR_HEIGHT - 4) {
            y = desktop->framebuffer->height - UDE_DESKTOP_TASKBAR_HEIGHT - height - 4;
        }
    } else {
        y = desktop->framebuffer->height - UDE_DESKTOP_TASKBAR_HEIGHT - height - 4;
    }

    if (x + width > desktop->framebuffer->width - 4) {
        x = desktop->framebuffer->width - width - 4;
    }
    if (x < 4) {
        x = 4;
    }
    if (y < UDE_DESKTOP_TOP_PANEL_HEIGHT + 2) {
        y = UDE_DESKTOP_TOP_PANEL_HEIGHT + 2;
    }
    return ude_rect_make(x, y, width, height);
}

static ude_rect
taskbar_menu_item_rect(const ude_desktop *desktop, int item_index)
{
    ude_rect box = taskbar_menu_rect(desktop);
    return ude_rect_make(box.x + 4, box.y + 4 + item_index * 24, box.width - 8, 22);
}

static ude_window *
find_window_by_id(ude_window_manager *manager, int identifier)
{
    if (manager == NULL || identifier <= 0) {
        return NULL;
    }
    for (int idx = 0; idx < UDE_MAX_WINDOWS; idx++) {
        ude_window *win = &manager->windows[idx];
        if (win->in_use && win->identifier == identifier) {
            return win;
        }
    }
    return NULL;
}

#define UDE_TASKBAR_QUICK_COUNT 4
#define UDE_TASKBAR_WINDOW_START_X 294
#define UDE_TASKBAR_RIGHT_RESERVE 220

static ude_rect
taskbar_window_button_rect(const ude_desktop *desktop, int visible_slot)
{
    int bar_y = desktop->framebuffer->height - UDE_DESKTOP_TASKBAR_HEIGHT;
    int start_x = 60;
    return ude_rect_make(start_x + visible_slot * 126, bar_y + 5, 120,
                         UDE_DESKTOP_TASKBAR_HEIGHT - 10);
}

static ude_rect
workspace_pill_rect(const ude_desktop *desktop, int workspace)
{
    int bar_y = desktop->framebuffer->height - UDE_DESKTOP_TASKBAR_HEIGHT;
    const int cell_w = 24;
    const int cell_h = 10;
    const int gap = 4;
    int start_x = desktop->framebuffer->width - 92;
    int column = workspace % 2;
    int row = workspace / 2;
    return ude_rect_make(start_x + column * (cell_w + gap), bar_y + 4 + row * (cell_h + 3),
                         cell_w, cell_h);
}

static ude_rect
trash_button_rect(const ude_desktop *desktop)
{
    int bar_y = desktop->framebuffer->height - UDE_DESKTOP_TASKBAR_HEIGHT;
    return ude_rect_make(desktop->framebuffer->width - 34, bar_y + 5, 26,
                         UDE_DESKTOP_TASKBAR_HEIGHT - 10);
}

static ude_icon_kind desktop_action_icon(ude_desktop_action action)
{
    switch (action) {
    case UDE_DESKTOP_ACTION_OPEN_APP_MANAGER:
        return UDE_ICON_APPS;
    case UDE_DESKTOP_ACTION_LAUNCH_TERMINAL:
        return UDE_ICON_TERMINAL;
    case UDE_DESKTOP_ACTION_LAUNCH_FILE_MANAGER:
        return UDE_ICON_FILES;
    case UDE_DESKTOP_ACTION_LAUNCH_TEXT_EDITOR:
        return UDE_ICON_EDITOR;
    case UDE_DESKTOP_ACTION_OPEN_SETTINGS:
        return UDE_ICON_SETTINGS;
    case UDE_DESKTOP_ACTION_OPEN_SYSMON:
        return UDE_ICON_MONITOR;
    case UDE_DESKTOP_ACTION_OPEN_GAMES:
    case UDE_DESKTOP_ACTION_OPEN_SNAKE:
        return UDE_ICON_GAMES;
    case UDE_DESKTOP_ACTION_OPEN_PAINT:
        return UDE_ICON_PAINT;
    case UDE_DESKTOP_ACTION_OPEN_TRASH:
        return UDE_ICON_TRASH;
    case UDE_DESKTOP_ACTION_OPEN_SEARCH:
        return UDE_ICON_SEARCH;
    case UDE_DESKTOP_ACTION_OPEN_NOTIFICATIONS:
        return UDE_ICON_BELL;
    case UDE_DESKTOP_ACTION_OPEN_CLIPBOARD:
        return UDE_ICON_CLIPBOARD;
    case UDE_DESKTOP_ACTION_OPEN_CLOCK:
        return UDE_ICON_CLOCK;
    case UDE_DESKTOP_ACTION_LOCK_SESSION:
        return UDE_ICON_USER;
    case UDE_DESKTOP_ACTION_EXIT:
        return UDE_ICON_POWER;
    default:
        return UDE_ICON_APPS;
    }
}

static void desktop_save_user_prefs(const ude_desktop *desktop);
static bool open_file_as_gui(void *context, const char *path);

static void desktop_close_all_windows(ude_desktop *desktop)
{
    if (desktop == NULL) {
        return;
    }
    for (int i = 0; i < UDE_MAX_WINDOWS; i++) {
        if (desktop->window_manager.windows[i].in_use) {
            ude_wm_close_window(&desktop->window_manager, &desktop->window_manager.windows[i]);
        }
    }
    ude_apps_reset();
    ude_apps_extra_reset();
    ude_editor_window_reset();
    ude_terminal_window_reset();
    ude_fileman_window_reset();
    ude_fileman_window_set_gui_callback(open_file_as_gui, desktop);
    ude_clipboard_set("");
}

static void desktop_user_prefs_path(const char *user, char *path, size_t capacity)
{
    if (user == NULL || user[0] == '\0') {
        snprintf(path, capacity, "/root/.ude.conf");
    } else if (strcmp(user, "root") == 0) {
        snprintf(path, capacity, "/root/.ude.conf");
    } else {
        snprintf(path, capacity, "/home/%s/.ude.conf", user);
    }
}

static void desktop_save_user_prefs(const ude_desktop *desktop)
{
    char path[UDE_PATH_CAPACITY];
    char buf[1024];
    char err[UDE_ERROR_CAPACITY] = {0};
    int len;
    int offset = 0;

    if (desktop == NULL || desktop->active_username[0] == '\0') {
        return;
    }
    desktop_user_prefs_path(desktop->active_username, path, sizeof(path));
    len = snprintf(buf, sizeof(buf),
                   "theme=%s\ntheme_index=%d\nwallpaper=%d\nclock24=%d\nspeed=%d\n"
                   "icons=%d\npanel=%d\ndock=%d\nautolock=%d\n"
                   "widget.clock=%d\nwidget.system=%d\nwidget.search=%d\nwidget.notes=%d\n",
                   desktop->theme != NULL ? desktop->theme->name : "Midnight",
                   ude_theme_index_of(desktop->theme), desktop->wallpaper_index,
                   desktop->clock_24h ? 1 : 0, desktop->pointer_speed,
                   desktop->show_desktop_icons ? 1 : 0, desktop->panel_visible ? 1 : 0,
                   desktop->dock_visible ? 1 : 0, desktop->auto_lock_minutes,
                   ude_widgets_is_enabled(&desktop->widgets, UDE_WIDGET_CLOCK) ? 1 : 0,
                   ude_widgets_is_enabled(&desktop->widgets, UDE_WIDGET_SYSTEM) ? 1 : 0,
                   ude_widgets_is_enabled(&desktop->widgets, UDE_WIDGET_SEARCH) ? 1 : 0,
                   ude_widgets_is_enabled(&desktop->widgets, UDE_WIDGET_NOTES) ? 1 : 0);
    if (len <= 0) {
        return;
    }
    offset = len;

    for (int kind = 0; kind < 4; kind++) {
        const ude_widget *widget = ude_widgets_find(&desktop->widgets, (ude_widget_kind)kind);
        if (widget != NULL && offset < (int)sizeof(buf) - 64) {
            offset += snprintf(buf + offset, sizeof(buf) - (size_t)offset, "widget.%d.pos=%d,%d\n",
                               kind, (int)widget->bounds.x, (int)widget->bounds.y);
        }
    }

    if (offset < (int)sizeof(buf) - 8) {
        offset += snprintf(buf + offset, sizeof(buf) - (size_t)offset, "note=");
        for (size_t i = 0; desktop->desktop_note[i] != '\0' && offset < (int)sizeof(buf) - 4; i++) {
            char character = desktop->desktop_note[i];
            if (character == '\n') {
                buf[offset++] = '\\';
                buf[offset++] = 'n';
            } else {
                buf[offset++] = character;
            }
        }
        buf[offset++] = '\n';
        buf[offset] = '\0';
    }

    (void)ude_platform_write_file(path, buf, (size_t)offset, err, sizeof(err));
}

static const char *desktop_prefs_value(const char *text, const char *key)
{
    size_t key_len;
    const char *cursor = text;

    if (text == NULL || key == NULL) {
        return NULL;
    }
    key_len = strlen(key);
    while (cursor != NULL && *cursor != '\0') {
        const char *line_end = strchr(cursor, '\n');
        size_t line_len = line_end != NULL ? (size_t)(line_end - cursor) : strlen(cursor);
        if (line_len > key_len && strncmp(cursor, key, key_len) == 0 && cursor[key_len] == '=') {
            return cursor + key_len + 1;
        }
        cursor = line_end != NULL ? line_end + 1 : NULL;
    }
    return NULL;
}

static int desktop_prefs_int(const char *text, const char *key, int fallback)
{
    const char *value = desktop_prefs_value(text, key);
    int result = 0;
    bool negative = false;

    if (value == NULL) {
        return fallback;
    }
    if (*value == '-') {
        negative = true;
        value++;
    }
    if (*value < '0' || *value > '9') {
        return fallback;
    }
    while (*value >= '0' && *value <= '9') {
        result = result * 10 + (*value - '0');
        value++;
    }
    return negative ? -result : result;
}

static void desktop_prefs_parse_pair(const char *text, const char *key, int *x, int *y)
{
    const char *value = desktop_prefs_value(text, key);
    int parsed_x = 0;
    int parsed_y = 0;
    bool negative = false;

    if (value == NULL || x == NULL || y == NULL) {
        return;
    }
    if (*value == '-') {
        negative = true;
        value++;
    }
    while (*value >= '0' && *value <= '9') {
        parsed_x = parsed_x * 10 + (*value - '0');
        value++;
    }
    if (negative) {
        parsed_x = -parsed_x;
    }
    if (*value != ',') {
        return;
    }
    value++;
    negative = false;
    if (*value == '-') {
        negative = true;
        value++;
    }
    while (*value >= '0' && *value <= '9') {
        parsed_y = parsed_y * 10 + (*value - '0');
        value++;
    }
    if (negative) {
        parsed_y = -parsed_y;
    }
    *x = parsed_x;
    *y = parsed_y;
}

static void desktop_prefs_decode_note(const char *text, char *out, size_t capacity)
{
    const char *value = desktop_prefs_value(text, "note");
    size_t written = 0;

    if (out == NULL || capacity == 0) {
        return;
    }
    out[0] = '\0';
    if (value == NULL) {
        return;
    }
    while (*value != '\0' && *value != '\n' && written + 1 < capacity) {
        if (value[0] == '\\' && value[1] == 'n') {
            out[written++] = '\n';
            value += 2;
        } else {
            out[written++] = *value++;
        }
    }
    out[written] = '\0';
}

static void desktop_prepare_user_session(ude_desktop *desktop)
{
    char home[UDE_PATH_CAPACITY];
    char prefs_path[UDE_PATH_CAPACITY];
    char prefs_buf[1024];
    size_t prefs_len = 0;
    char err[UDE_ERROR_CAPACITY] = {0};
    const char *user = (desktop->active_username[0] != '\0') ? desktop->active_username : "root";

    desktop_close_all_windows(desktop);

    if (strcmp(user, "root") == 0) {
        snprintf(home, sizeof(home), "/root");
    } else {
        (void)ude_platform_create_directory("/home", err, sizeof(err));
        snprintf(home, sizeof(home), "/home/%s", user);
    }
    if (!ude_platform_create_directory(home, err, sizeof(err))) {
        ude_path_information info;
        if (!ude_platform_get_path_information(home, &info, err, sizeof(err)) ||
            !info.is_directory) {
            snprintf(home, sizeof(home), "/");
        }
    }
    snprintf(desktop->working_directory, sizeof(desktop->working_directory), "%s", home);

    snprintf(desktop->trash_directory, sizeof(desktop->trash_directory), "/tmp/trash_%s", user);
    (void)ude_platform_create_directory(desktop->trash_directory, err, sizeof(err));
    ude_trash_set_directory(desktop->trash_directory);

    desktop->theme = ude_theme_light();
    desktop->window_manager.theme = desktop->theme;
    desktop->compositor.theme = desktop->theme;
    desktop->clock_24h = true;
    desktop->pointer_speed = 1;
    desktop->show_desktop_icons = true;
    desktop->panel_visible = true;
    desktop->dock_visible = true;
    desktop->wallpaper_index = 0;
    desktop->notes_editing = false;

    desktop_user_prefs_path(user, prefs_path, sizeof(prefs_path));
    if (ude_platform_read_file(prefs_path, prefs_buf, sizeof(prefs_buf) - 1U, &prefs_len,
                               err, sizeof(err))) {
        const char *theme_value;
        int theme_index;

        prefs_buf[prefs_len] = '\0';
        theme_value = desktop_prefs_value(prefs_buf, "theme");
        theme_index = desktop_prefs_int(prefs_buf, "theme_index", -1);
        if (theme_index >= 0 && theme_index < ude_theme_count()) {
            desktop->theme = ude_theme_at(theme_index);
        } else if (theme_value != NULL) {
            if (strncmp(theme_value, "light", 5) == 0) {
                desktop->theme = ude_theme_light();
            } else if (strncmp(theme_value, "dark", 4) != 0) {
                const ude_theme *named = ude_theme_by_name(theme_value);
                size_t name_len = 0;
                char name_buffer[40];

                while (theme_value[name_len] != '\0' && theme_value[name_len] != '\n' &&
                       name_len + 1 < sizeof(name_buffer)) {
                    name_len++;
                }
                if (named == NULL) {
                    memcpy(name_buffer, theme_value, name_len);
                    name_buffer[name_len] = '\0';
                    named = ude_theme_by_name(name_buffer);
                }
                if (named != NULL) {
                    desktop->theme = named;
                }
            }
        }
        desktop->window_manager.theme = desktop->theme;
        desktop->compositor.theme = desktop->theme;
        desktop->clock_24h = desktop_prefs_int(prefs_buf, "clock24", 1) != 0;
        desktop->pointer_speed = desktop_prefs_int(prefs_buf, "speed", 1) > 1 ? 2 : 1;
        desktop->show_desktop_icons = desktop_prefs_int(prefs_buf, "icons", 1) != 0;
        desktop->auto_lock_minutes = desktop_prefs_int(prefs_buf, "autolock", 5);
        if (desktop->auto_lock_minutes < 0) {
            desktop->auto_lock_minutes = 0;
        }
        desktop->panel_visible = desktop_prefs_int(prefs_buf, "panel", 1) != 0;
        desktop->dock_visible = desktop_prefs_int(prefs_buf, "dock", 1) != 0;
        desktop->wallpaper_index = desktop_prefs_int(prefs_buf, "wallpaper", 0);
        if (desktop->wallpaper_index < 0 || desktop->wallpaper_index >= UDE_WALLPAPER_COUNT) {
            desktop->wallpaper_index = 0;
        }
        ude_widgets_layout(&desktop->widgets, desktop->framebuffer->width,
                           desktop->framebuffer->height);
        for (int kind = 0; kind < 4; kind++) {
            char key[24];
            int saved_x;
            int saved_y;

            snprintf(key, sizeof(key), "widget.%d", kind);
            if (desktop_prefs_value(prefs_buf, key) != NULL) {
                (void)ude_widgets_set_enabled(&desktop->widgets, (ude_widget_kind)kind,
                                              desktop_prefs_int(prefs_buf, key, 0) != 0);
            }
            snprintf(key, sizeof(key), "widget.%d.pos", kind);
            desktop_prefs_parse_pair(prefs_buf, key, &saved_x, &saved_y);
            if (saved_x >= 0 && saved_y >= 0) {
                (void)ude_widgets_move(&desktop->widgets, (ude_widget_kind)kind, saved_x, saved_y);
            }
        }
        desktop_prefs_decode_note(prefs_buf, desktop->desktop_note,
                                  sizeof(desktop->desktop_note));
    }

    desktop->open_menu_index = -1;
    desktop->start_menu_open = false;
    desktop->context_menu_open = false;
    desktop->session_ready = false;
    desktop_update_work_area(desktop);
    mark_scene_dirty(desktop);
}

static bool has_suffix_ci(const char *path, const char *suffix)
{
    size_t path_len = strlen(path);
    size_t suffix_len = strlen(suffix);
    if (path_len < suffix_len) {
        return false;
    }
    for (size_t i = 0; i < suffix_len; i++) {
        char a = path[path_len - suffix_len + i];
        char b = suffix[i];
        if (a >= 'A' && a <= 'Z') {
            a = (char)(a - 'A' + 'a');
        }
        if (b >= 'A' && b <= 'Z') {
            b = (char)(b - 'A' + 'a');
        }
        if (a != b) {
            return false;
        }
    }
    return true;
}

static bool is_aout_executable(const char *header, size_t len)
{
    uint16_t magic;
    if (len < 2U) {
        return false;
    }
    magic = (uint16_t)((uint8_t)header[0] | ((uint8_t)header[1] << 8));
    /* V7 a.out magics: 0407 (0x0107), 0410 (0x0108), 0411 (0x0109), ELF 0x7f'E' */
    return magic == 0407U || magic == 0410U || magic == 0411U ||
           (len >= 4U && header[0] == 0x7f && header[1] == 'E' && header[2] == 'L' &&
            header[3] == 'F');
}

static bool looks_like_text(const char *sample, size_t len)
{
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)sample[i];
        if (c == '\0') {
            return false;
        }
        if (c < 0x20 && c != '\n' && c != '\r' && c != '\t') {
            return false;
        }
    }
    return true;
}

static bool open_file_from_fileman(void *context, const char *path)
{
    ude_desktop *desktop = (ude_desktop *)context;
    ude_path_information info;
    char sample[128];
    size_t sample_len = 0;
    char err[UDE_ERROR_CAPACITY];
    char cmd[320];

    if (desktop == NULL || path == NULL) {
        return false;
    }

    memset(&info, 0, sizeof(info));
    (void)ude_platform_get_path_information(path, &info, err, sizeof(err));

    /* Directories navigate instead of being read as files. */
    if (info.is_directory) {
        return ude_fileman_window_open(&desktop->window_manager, path,
                                       open_file_from_fileman, desktop);
    }

    /* 1. Images -> Unix Viewer */
    if (has_suffix_ci(path, ".ppm") || has_suffix_ci(path, ".pbm") ||
        has_suffix_ci(path, ".pgm") || has_suffix_ci(path, ".bmp")) {
        return ude_app_open_image_viewer(&desktop->window_manager, path);
    }

    /* Devices and other special files are inspected, never read (a tty read
     * would block the single UDE process and freeze the desktop). */
    if (!info.is_regular) {
        snprintf(cmd, sizeof(cmd), "ls -l %s", path);
        return ude_terminal_window_run_command(&desktop->window_manager,
                                               desktop->working_directory, cmd);
    }

    (void)ude_platform_read_file(path, sample, sizeof(sample), &sample_len, err, sizeof(err));

    /* 2. Shell scripts (.sh or #!) -> run in Unix Terminal */
    if (has_suffix_ci(path, ".sh") ||
        (sample_len >= 2U && sample[0] == '#' && sample[1] == '!')) {
        snprintf(cmd, sizeof(cmd), "/bin/sh %s", path);
        return ude_terminal_window_run_command(&desktop->window_manager,
                                               desktop->working_directory, cmd);
    }

    /* 3. Executables & V7 games (mode +x, a.out magic, or /bin /usr/bin /usr/games) -> run */
    if ((info.mode & 0111U) != 0U || is_aout_executable(sample, sample_len) ||
        strncmp(path, "/bin/", 5) == 0 || strncmp(path, "/usr/bin/", 9) == 0 ||
        strncmp(path, "/usr/games/", 11) == 0) {
        return ude_terminal_window_run_command(&desktop->window_manager,
                                               desktop->working_directory, path);
    }

    /* 4. Text / source / config files -> Unix Editor */
    if (has_suffix_ci(path, ".txt") || has_suffix_ci(path, ".c") ||
        has_suffix_ci(path, ".h") || has_suffix_ci(path, ".s") ||
        has_suffix_ci(path, ".md") || has_suffix_ci(path, ".rc") ||
        looks_like_text(sample, sample_len)) {
        return ude_editor_window_open(&desktop->window_manager, path);
    }

    /* 5. Other non-executable binary files -> inspect safely in Unix Terminal */
    snprintf(cmd, sizeof(cmd), "ls -l %s", path);
    return ude_terminal_window_run_command(&desktop->window_manager,
                                           desktop->working_directory, cmd);
}

static bool open_file_as_gui(void *context, const char *path)
{
    ude_desktop *desktop = (ude_desktop *)context;
    if (desktop == NULL || path == NULL) {
        return false;
    }
    if (ude_game_is_supported(path)) {
        return ude_game_open_gui(&desktop->window_manager, path);
    }
    if (has_suffix_ci(path, ".ppm") || has_suffix_ci(path, ".pbm") ||
        has_suffix_ci(path, ".pgm") || has_suffix_ci(path, ".bmp")) {
        return ude_app_open_image_viewer(&desktop->window_manager, path);
    }
    return ude_editor_window_open(&desktop->window_manager, path);
}

static bool app_launch_bridge(void *context, int action_id, const char *argument)
{
    ude_desktop *desktop = (ude_desktop *)context;
    if (desktop == NULL) {
        return false;
    }
    if (argument != NULL && action_id == UDE_DESKTOP_ACTION_LAUNCH_TERMINAL) {
        bool ok = ude_terminal_window_run_command(&desktop->window_manager,
                                                  desktop->working_directory, argument);
        mark_scene_dirty(desktop);
        return ok;
    }
    bool ok = ude_desktop_execute_action(desktop, (ude_desktop_action)action_id);
    mark_scene_dirty(desktop);
    return ok;
}

static void format_display_clock(const ude_desktop *desktop, char *buffer, size_t capacity)
{
    char raw[16];
    int hours = 0;
    int mins = 0;
    int secs = 0;

    ude_platform_format_clock(raw, sizeof(raw));
    if (desktop->clock_24h) {
        snprintf(buffer, capacity, "%s", raw);
        return;
    }

    if (strlen(raw) >= 8 && raw[2] == ':' && raw[5] == ':') {
        hours = (raw[0] - '0') * 10 + (raw[1] - '0');
        mins = (raw[3] - '0') * 10 + (raw[4] - '0');
        secs = (raw[6] - '0') * 10 + (raw[7] - '0');
    }
    {
        const char *ampm = hours >= 12 ? "PM" : "AM";
        int h12 = hours % 12;
        if (h12 == 0) {
            h12 = 12;
        }
        snprintf(buffer, capacity, "%02d:%02d:%02d %s", h12, mins, secs, ampm);
    }
}

static void blur_framebuffer(ude_framebuffer *framebuffer)
{
    if (framebuffer == NULL || framebuffer->pixels == NULL) {
        return;
    }
    ude_fb_blend_rect(framebuffer, ude_rect_make(0, 0, framebuffer->width, framebuffer->height),
                      (ude_color){10, 14, 22}, 140U);
}

/* -------------------------------------------------------------------------
 * System Settings centre
 * ---------------------------------------------------------------------- */

enum {
    UDE_SETTINGS_PAGE_APPEARANCE = 0,
    UDE_SETTINGS_PAGE_DESKTOP,
    UDE_SETTINGS_PAGE_DISPLAY,
    UDE_SETTINGS_PAGE_ACCESSIBILITY,
    UDE_SETTINGS_PAGE_WIDGETS,
    UDE_SETTINGS_PAGE_INPUT,
    UDE_SETTINGS_PAGE_SESSION,
    UDE_SETTINGS_PAGE_ABOUT,
    UDE_SETTINGS_PAGE_COUNT
};

static const char *const settings_page_names[UDE_SETTINGS_PAGE_COUNT] = {
    "Appearance", "Desktop", "Display", "A11y", "Widgets", "Input", "Session", "About",
};

static ude_rect settings_tab_rect(ude_rect content, int index)
{
    int gap = 4;
    int width = (content.width - 24 - gap * (UDE_SETTINGS_PAGE_COUNT - 1)) /
                UDE_SETTINGS_PAGE_COUNT;
    return ude_rect_make(content.x + 12 + index * (width + gap), content.y + 8, width, 24);
}

static ude_rect settings_quick_theme_rect(ude_rect content, int index)
{
    return ude_rect_make(content.x + 16 + index * 150, content.y + 40, 138, 28);
}

static ude_rect settings_theme_rect(ude_rect content, int index)
{
    int column = index % 2;
    int row = index / 2;
    int width = (content.width - 48) / 2;
    return ude_rect_make(content.x + 16 + column * (width + 16), content.y + 96 + row * 26,
                         width, 22);
}

static ude_rect settings_wallpaper_button(ude_rect content, bool next)
{
    return ude_rect_make(content.x + (next ? 226 : 16), content.y + 216, 64, 24);
}

static ude_rect settings_toggle_rect(ude_rect content, int index)
{
    return ude_rect_make(content.x + 16, content.y + 40 + index * 30, content.width - 32, 26);
}

/* Appearance page toggles sit below the wallpaper row so they do not cover
 * the quick theme buttons and the theme list. */
static ude_rect settings_appearance_toggle_rect(ude_rect content, int index)
{
    return ude_rect_make(content.x + 16, content.y + 252 + index * 30, content.width - 32, 26);
}

static ude_rect settings_widget_row_rect(ude_rect content, int index)
{
    return ude_rect_make(content.x + 16, content.y + 40 + index * 44, content.width - 32, 38);
}

static ude_rect settings_action_rect(ude_rect content, int index)
{
    int column = index % 2;
    int row = index / 2;
    int width = (content.width - 44) / 2;
    return ude_rect_make(content.x + 16 + column * (width + 12), content.y + 40 + row * 42,
                         width, 32);
}

static void draw_settings_toggle(ude_framebuffer *framebuffer, ude_rect row,
                                 const ude_theme *theme, const char *label, bool enabled)
{
    ude_rect box = ude_rect_make(row.x + 6, row.y + 6, 14, 14);

    ude_fb_fill_rect(framebuffer, row, theme->button);
    ude_fb_draw_outline(framebuffer, row, 1, theme->window_border_inactive);
    ude_fb_fill_rect(framebuffer, box, enabled ? theme->accent : theme->field);
    ude_fb_draw_outline(framebuffer, box, 1, theme->window_border_inactive);
    if (enabled) {
        ude_fb_draw_text(framebuffer, box.x + 4, box.y + 4, "x", theme->accent_text, 1, box);
    }
    ude_fb_draw_text(framebuffer, row.x + 28, row.y + 9, label, theme->text, 1, row);
}

static void draw_settings_button(ude_framebuffer *framebuffer, ude_rect area,
                                 const ude_theme *theme, const char *label, bool highlighted)
{
    int text_width = ude_font_text_width(label, 1);

    ude_fb_fill_rect(framebuffer, area, highlighted ? theme->accent : theme->button);
    ude_fb_draw_outline(framebuffer, area, 1,
                        highlighted ? theme->accent : theme->window_border_inactive);
    ude_fb_draw_text(framebuffer, area.x + (area.width - text_width) / 2,
                     area.y + (area.height - ude_font_text_height(1)) / 2, label,
                     highlighted ? theme->accent_text : theme->text, 1, area);
}

static void format_shortcut_label(const ude_shortcut *binding, char *out, size_t capacity)
{
    char key[16];

    if (binding->keycode >= 32 && binding->keycode < 127) {
        snprintf(key, sizeof(key), "%c", binding->keycode);
    } else if (binding->keycode == UDE_KEY_LEFT) {
        snprintf(key, sizeof(key), "Left");
    } else if (binding->keycode == UDE_KEY_RIGHT) {
        snprintf(key, sizeof(key), "Right");
    } else if (binding->keycode == UDE_KEY_UP) {
        snprintf(key, sizeof(key), "Up");
    } else if (binding->keycode == UDE_KEY_DOWN) {
        snprintf(key, sizeof(key), "Down");
    } else {
        snprintf(key, sizeof(key), "Key%d", binding->keycode);
    }

    snprintf(out, capacity, "%s%s%s%s",
             (binding->modifiers & UDE_MODIFIER_CONTROL) != 0 ? "Ctrl+" : "",
             (binding->modifiers & UDE_MODIFIER_ALT) != 0 ? "Alt+" : "",
             (binding->modifiers & UDE_MODIFIER_SHIFT) != 0 ? "Shift+" : "", key);
}

static void draw_settings_window(ude_window *window, ude_framebuffer *framebuffer,
                                 ude_rect content_area, void *context)
{
    ude_desktop *desktop = (ude_desktop *)context;
    const ude_theme *theme = desktop->theme;
    int page = desktop->settings_page;

    (void)window;
    ude_fb_fill_rect(framebuffer, content_area, theme->window_background);

    for (int index = 0; index < UDE_SETTINGS_PAGE_COUNT; index++) {
        ude_rect tab = settings_tab_rect(content_area, index);
        draw_settings_button(framebuffer, tab, theme, settings_page_names[index],
                             index == page);
    }

    if (page == UDE_SETTINGS_PAGE_APPEARANCE) {
        bool is_dark = desktop->theme == ude_theme_dark();
        bool is_light = desktop->theme == ude_theme_light();

        draw_settings_button(framebuffer, settings_quick_theme_rect(content_area, 0), theme,
                             "Midnight Dark", is_dark);
        draw_settings_button(framebuffer, settings_quick_theme_rect(content_area, 1), theme,
                             "Paper Light", is_light);
        ude_fb_draw_text(framebuffer, content_area.x + 16, content_area.y + 80,
                         "Themes", theme->text_muted, 1, content_area);
        for (int index = 0; index < ude_theme_count(); index++) {
            ude_rect row = settings_theme_rect(content_area, index);
            const ude_theme *entry = ude_theme_at(index);
            bool selected = entry == desktop->theme;

            ude_fb_fill_rect(framebuffer, row, selected ? theme->menu_hover : theme->button);
            ude_fb_draw_outline(framebuffer, row, 1,
                                selected ? theme->accent : theme->window_border_inactive);
            ude_fb_fill_rect(framebuffer,
                             ude_rect_make(row.x + 5, row.y + 5, 12, 12),
                             entry->accent);
            ude_fb_draw_text(framebuffer, row.x + 24, row.y + 8, entry->name,
                             selected ? theme->title_text : theme->text, 1, row);
            if (ude_theme_is_dark(entry)) {
                ude_fb_draw_text(framebuffer, row.x + row.width - 14, row.y + 8, "D",
                                 theme->text_muted, 1, row);
            }
        }

        ude_fb_draw_text(framebuffer, content_area.x + 16, content_area.y + 202,
                         "Wallpaper", theme->text_muted, 1, content_area);
        draw_settings_button(framebuffer, settings_wallpaper_button(content_area, false), theme,
                             "Prev", false);
        draw_settings_button(framebuffer, settings_wallpaper_button(content_area, true), theme,
                             "Next", false);
        ude_fb_draw_text(framebuffer, content_area.x + 90, content_area.y + 224,
                         ude_desktop_wallpaper_name(desktop->wallpaper_index), theme->text, 1,
                         content_area);

        draw_settings_toggle(framebuffer, settings_appearance_toggle_rect(content_area, 0), theme,
                             "Desktop icons", desktop->show_desktop_icons);
        draw_settings_toggle(framebuffer, settings_appearance_toggle_rect(content_area, 1), theme,
                             "24-hour clock", desktop->clock_24h);
    } else if (page == UDE_SETTINGS_PAGE_DESKTOP) {
        draw_settings_toggle(framebuffer, settings_toggle_rect(content_area, 0), theme,
                             "Top panel", desktop->panel_visible);
        draw_settings_toggle(framebuffer, settings_toggle_rect(content_area, 1), theme,
                             "Bottom dock", desktop->dock_visible);
        draw_settings_toggle(framebuffer, settings_toggle_rect(content_area, 2), theme,
                             "Desktop icons", desktop->show_desktop_icons);
        draw_settings_toggle(framebuffer, settings_toggle_rect(content_area, 3), theme,
                             "24-hour clock", desktop->clock_24h);
        draw_settings_toggle(framebuffer, settings_toggle_rect(content_area, 4), theme,
                             "Reduce motion", desktop->reduce_motion);
        draw_settings_button(framebuffer, settings_toggle_rect(content_area, 5), theme,
                             "Show Desktop", false);
    } else if (page == UDE_SETTINGS_PAGE_DISPLAY) {
        ude_display_info dinfo;
        char line[160];

        memset(&dinfo, 0, sizeof(dinfo));
        (void)ude_platform_get_display_info(&dinfo);
        snprintf(line, sizeof(line), "Framebuffer %dx%d @ %d bpp (phys 0x%x)",
                 desktop->framebuffer->width, desktop->framebuffer->height,
                 desktop->framebuffer->bytes_per_pixel * 8,
                 (unsigned)dinfo.physical_address);
        ude_fb_draw_text(framebuffer, content_area.x + 16, content_area.y + 40, line,
                         theme->text, 1, content_area);
        snprintf(line, sizeof(line), "Workspaces: %d  (click to cycle 2/4/6)",
                 desktop->window_manager.workspace_count);
        draw_settings_button(framebuffer, settings_toggle_rect(content_area, 0), theme, line,
                             false);
        draw_settings_toggle(framebuffer, settings_toggle_rect(content_area, 1), theme,
                             "Top panel", desktop->panel_visible);
        draw_settings_toggle(framebuffer, settings_toggle_rect(content_area, 2), theme,
                             "Bottom dock", desktop->dock_visible);
        draw_settings_toggle(framebuffer, settings_toggle_rect(content_area, 3), theme,
                             "Desktop icons", desktop->show_desktop_icons);
        ude_fb_draw_text(framebuffer, content_area.x + 16, content_area.y + 168,
                         "Resolution changes are served by the X11 RANDR mode path (Xorg).",
                         theme->text_muted, 1, content_area);
    } else if (page == UDE_SETTINGS_PAGE_ACCESSIBILITY) {
        char label[64];

        draw_settings_toggle(framebuffer, settings_toggle_rect(content_area, 0), theme,
                             "High contrast theme", desktop->high_contrast);
        draw_settings_toggle(framebuffer, settings_toggle_rect(content_area, 1), theme,
                             "Reduce motion", desktop->reduce_motion);
        draw_settings_toggle(framebuffer, settings_toggle_rect(content_area, 2), theme,
                             "Night light (warm tint)", desktop->night_light);
        snprintf(label, sizeof(label), "Pointer speed: %s",
                 desktop->pointer_speed > 1 ? "Fast 2x" : "Normal 1x");
        draw_settings_button(framebuffer, settings_toggle_rect(content_area, 3), theme, label,
                             false);
        draw_settings_toggle(framebuffer, settings_toggle_rect(content_area, 4), theme,
                             "24-hour clock", desktop->clock_24h);
        ude_fb_draw_text(framebuffer, content_area.x + 16, content_area.y + 190,
                         "Accessibility toggles apply immediately and persist.", theme->text_muted,
                         1, content_area);
    } else if (page == UDE_SETTINGS_PAGE_WIDGETS) {
        for (int index = 0; index < desktop->widgets.count; index++) {
            const ude_widget *widget = &desktop->widgets.widgets[index];
            ude_rect row = settings_widget_row_rect(content_area, index);
            ude_rect box = ude_rect_make(row.x + 8, row.y + 10, 16, 16);

            ude_fb_fill_rect(framebuffer, row, theme->button);
            ude_fb_draw_outline(framebuffer, row, 1, theme->window_border_inactive);
            ude_fb_fill_rect(framebuffer, box,
                             widget->enabled ? theme->accent : theme->field);
            ude_fb_draw_outline(framebuffer, box, 1, theme->window_border_inactive);
            if (widget->enabled) {
                ude_fb_draw_text(framebuffer, box.x + 5, box.y + 5, "x", theme->accent_text, 1,
                                 box);
            }
            ude_fb_draw_text(framebuffer, row.x + 34, row.y + 8, ude_widgets_name(widget->kind),
                             theme->text, 1, row);
            ude_fb_draw_text(framebuffer, row.x + 34, row.y + 22,
                             ude_widgets_description(widget->kind), theme->text_muted, 1, row);
        }
        ude_fb_draw_text(framebuffer, content_area.x + 16,
                         content_area.y + 40 + desktop->widgets.count * 44 + 8,
                         "Enabled widgets can be dragged on the desktop.", theme->text_muted, 1,
                         content_area);
    } else if (page == UDE_SETTINGS_PAGE_INPUT) {
        char label[64];

        snprintf(label, sizeof(label), "Pointer speed: %s",
                 desktop->pointer_speed > 1 ? "Fast 2x" : "Normal 1x");
        draw_settings_button(framebuffer, settings_toggle_rect(content_area, 0), theme, label,
                             false);
        draw_settings_toggle(framebuffer, settings_toggle_rect(content_area, 1), theme,
                             "Reduce motion", desktop->reduce_motion);
        ude_fb_draw_text(framebuffer, content_area.x + 16, content_area.y + 104,
                         "Keyboard shortcuts", theme->text_muted, 1, content_area);
        for (int index = 0; index < desktop->shortcuts.count && index < 10; index++) {
            const ude_shortcut *binding = &desktop->shortcuts.bindings[index];
            char combo[32];

            if (!binding->enabled) {
                continue;
            }
            format_shortcut_label(binding, combo, sizeof(combo));
            ude_fb_draw_text(framebuffer, content_area.x + 16,
                             content_area.y + 122 + index * 16,
                             ude_shortcuts_action_name(binding->action), theme->text, 1,
                             content_area);
            ude_fb_draw_text(framebuffer, content_area.x + 250,
                             content_area.y + 122 + index * 16, combo, theme->text_muted, 1,
                             content_area);
        }
    } else if (page == UDE_SETTINGS_PAGE_SESSION) {
        char line[96];
        char auto_label[48];

        snprintf(line, sizeof(line), "Signed in as %s", desktop->active_username);
        ude_fb_draw_text(framebuffer, content_area.x + 16, content_area.y + 40, line,
                         theme->text, 1, content_area);
        if (desktop->auto_lock_minutes > 0) {
            snprintf(auto_label, sizeof(auto_label), "Auto-lock: %d min",
                     desktop->auto_lock_minutes);
        } else {
            snprintf(auto_label, sizeof(auto_label), "Auto-lock: Never");
        }
        draw_settings_button(framebuffer, settings_action_rect(content_area, 0), theme,
                             auto_label, false);
        draw_settings_button(framebuffer, settings_action_rect(content_area, 1), theme,
                             "Lock Session", false);
        draw_settings_button(framebuffer, settings_action_rect(content_area, 2), theme,
                             "Log Out", false);
        draw_settings_button(framebuffer, settings_action_rect(content_area, 3), theme,
                             "Exit to Console", false);
        ude_fb_draw_text(framebuffer, content_area.x + 16, content_area.y + 124,
                         "Lock keeps apps running; unlock uses your /etc/shadow password.",
                         theme->text_muted, 1, content_area);
        ude_fb_draw_text(framebuffer, content_area.x + 16, content_area.y + 140,
                         "Log Out closes this desktop session. User switching is not offered:",
                         theme->text_muted, 1, content_area);
        ude_fb_draw_text(framebuffer, content_area.x + 16, content_area.y + 156,
                         "Research Unix V7 does not isolate concurrent graphical sessions.",
                         theme->text_muted, 1, content_area);
    } else if (page == UDE_SETTINGS_PAGE_ABOUT) {
        ude_system_information info;
        char line[192];

        ude_platform_get_system_information(&info);
        ude_fb_draw_text(framebuffer, content_area.x + 16, content_area.y + 44,
                         "ReUnix - Thompson-Ritchie Kernel", theme->accent, 1, content_area);
        ude_fb_draw_text(framebuffer, content_area.x + 16, content_area.y + 60,
                         "ReUnix UDE desktop: KDE-style, native C11 (not KDE/Qt software)",
                         theme->text, 1, content_area);
        ude_fb_draw_text(framebuffer, content_area.x + 16, content_area.y + 76,
                         "Based on AT&T Bell Labs Unix (1979)", theme->text, 1,
                         content_area);
        ude_fb_draw_text(framebuffer, content_area.x + 16, content_area.y + 92,
                         "Original Unix authors: Dennis M. Ritchie & Ken Thompson",
                         theme->text_muted, 1, content_area);
        ude_fb_draw_text(framebuffer, content_area.x + 16, content_area.y + 108,
                         "ReUnixUI/UDE is new project code, not authored by them.",
                         theme->text_muted, 1, content_area);
        snprintf(line, sizeof(line), "Version %s   Platform %s (%s)", REUNIX_VERSION,
                 info.system_name, info.machine);
        ude_fb_draw_text(framebuffer, content_area.x + 16, content_area.y + 132, line,
                         theme->text, 1, content_area);
        snprintf(line, sizeof(line), "Themes %d   Widgets %d   Workspace %d",
                 ude_theme_count(), ude_widgets_enabled_count(&desktop->widgets),
                 desktop->active_workspace + 1);
        ude_fb_draw_text(framebuffer, content_area.x + 16, content_area.y + 150, line,
                         theme->text, 1, content_area);
        snprintf(line, sizeof(line), "Display %dx%d   Theme %s", desktop->framebuffer->width,
                 desktop->framebuffer->height,
                 desktop->theme != NULL ? desktop->theme->name : "Breeze Dark");
        ude_fb_draw_text(framebuffer, content_area.x + 16, content_area.y + 168, line,
                         theme->text, 1, content_area);
    }
}

static void desktop_cycle_auto_lock(ude_desktop *desktop)
{
    static const int options[] = {0, 1, 5, 10, 15};
    int option = 0;

    for (int slot = 0; slot < (int)(sizeof(options) / sizeof(options[0])); slot++) {
        if (options[slot] == desktop->auto_lock_minutes) {
            option = (slot + 1) % (int)(sizeof(options) / sizeof(options[0]));
            break;
        }
    }
    desktop->auto_lock_minutes = options[option];
    desktop->last_activity_ms = ude_platform_ticks_milliseconds();
    desktop_save_user_prefs(desktop);
    mark_scene_dirty(desktop);
}

static bool handle_settings_event(ude_window *window, const ude_event *event, void *context)
{
    ude_desktop *desktop = (ude_desktop *)context;
    ude_rect content_area = ude_wm_window_content_area(window);
    int page = desktop->settings_page;

    if (event->type != UDE_EVENT_MOUSE_DOWN || event->data.mouse.button != UDE_MOUSE_BUTTON_LEFT) {
        return false;
    }

    for (int index = 0; index < UDE_SETTINGS_PAGE_COUNT; index++) {
        if (point_in_rect(event->data.mouse.x, event->data.mouse.y,
                          settings_tab_rect(content_area, index))) {
            desktop->settings_page = index;
            mark_scene_dirty(desktop);
            return true;
        }
    }

    if (page == UDE_SETTINGS_PAGE_APPEARANCE) {
        for (int index = 0; index < ude_theme_count(); index++) {
            if (point_in_rect(event->data.mouse.x, event->data.mouse.y,
                              settings_theme_rect(content_area, index))) {
                ude_desktop_set_theme(desktop, ude_theme_at(index));
                desktop_save_user_prefs(desktop);
                return true;
            }
        }
        for (int index = 0; index < 2; index++) {
            if (point_in_rect(event->data.mouse.x, event->data.mouse.y,
                              settings_quick_theme_rect(content_area, index))) {
                ude_desktop_set_theme(desktop, index == 0 ? ude_theme_dark() : ude_theme_light());
                desktop_save_user_prefs(desktop);
                return true;
            }
        }
        if (point_in_rect(event->data.mouse.x, event->data.mouse.y,
                          settings_wallpaper_button(content_area, false))) {
            ude_desktop_set_wallpaper(desktop, (desktop->wallpaper_index + UDE_WALLPAPER_COUNT - 1) %
                                                   UDE_WALLPAPER_COUNT);
            desktop_save_user_prefs(desktop);
            return true;
        }
        if (point_in_rect(event->data.mouse.x, event->data.mouse.y,
                          settings_wallpaper_button(content_area, true))) {
            ude_desktop_set_wallpaper(desktop, (desktop->wallpaper_index + 1) % UDE_WALLPAPER_COUNT);
            desktop_save_user_prefs(desktop);
            return true;
        }
        if (point_in_rect(event->data.mouse.x, event->data.mouse.y,
                          settings_appearance_toggle_rect(content_area, 0))) {
            ude_desktop_execute_action(desktop, UDE_DESKTOP_ACTION_TOGGLE_ICONS);
            desktop_save_user_prefs(desktop);
            return true;
        }
        if (point_in_rect(event->data.mouse.x, event->data.mouse.y,
                          settings_appearance_toggle_rect(content_area, 1))) {
            desktop->clock_24h = !desktop->clock_24h;
            format_display_clock(desktop, desktop->clock_text, sizeof(desktop->clock_text));
            desktop_save_user_prefs(desktop);
            mark_scene_dirty(desktop);
            return true;
        }
    } else if (page == UDE_SETTINGS_PAGE_DESKTOP) {
        if (point_in_rect(event->data.mouse.x, event->data.mouse.y,
                          settings_toggle_rect(content_area, 0))) {
            desktop->panel_visible = !desktop->panel_visible;
            desktop_update_work_area(desktop);
            desktop_save_user_prefs(desktop);
            mark_scene_dirty(desktop);
            return true;
        }
        if (point_in_rect(event->data.mouse.x, event->data.mouse.y,
                          settings_toggle_rect(content_area, 1))) {
            desktop->dock_visible = !desktop->dock_visible;
            desktop_update_work_area(desktop);
            desktop_save_user_prefs(desktop);
            mark_scene_dirty(desktop);
            return true;
        }
        if (point_in_rect(event->data.mouse.x, event->data.mouse.y,
                          settings_toggle_rect(content_area, 2))) {
            ude_desktop_execute_action(desktop, UDE_DESKTOP_ACTION_TOGGLE_ICONS);
            desktop_save_user_prefs(desktop);
            return true;
        }
        if (point_in_rect(event->data.mouse.x, event->data.mouse.y,
                          settings_toggle_rect(content_area, 3))) {
            desktop->clock_24h = !desktop->clock_24h;
            format_display_clock(desktop, desktop->clock_text, sizeof(desktop->clock_text));
            desktop_save_user_prefs(desktop);
            mark_scene_dirty(desktop);
            return true;
        }
        if (point_in_rect(event->data.mouse.x, event->data.mouse.y,
                          settings_toggle_rect(content_area, 4))) {
            desktop->reduce_motion = !desktop->reduce_motion;
            desktop_save_user_prefs(desktop);
            return true;
        }
        if (point_in_rect(event->data.mouse.x, event->data.mouse.y,
                          settings_toggle_rect(content_area, 5))) {
            ude_desktop_execute_action(desktop, UDE_DESKTOP_ACTION_SHOW_DESKTOP);
            return true;
        }
    } else if (page == UDE_SETTINGS_PAGE_DISPLAY) {
        if (point_in_rect(event->data.mouse.x, event->data.mouse.y,
                          settings_toggle_rect(content_area, 0))) {
            int next = 2;

            if (desktop->window_manager.workspace_count == 2)
                next = 4;
            else if (desktop->window_manager.workspace_count == 4)
                next = 6;
            (void)ude_wm_set_workspace_count(&desktop->window_manager, next);
            desktop_save_user_prefs(desktop);
            mark_scene_dirty(desktop);
            return true;
        }
        if (point_in_rect(event->data.mouse.x, event->data.mouse.y,
                          settings_toggle_rect(content_area, 1))) {
            desktop->panel_visible = !desktop->panel_visible;
            desktop_update_work_area(desktop);
            desktop_save_user_prefs(desktop);
            mark_scene_dirty(desktop);
            return true;
        }
        if (point_in_rect(event->data.mouse.x, event->data.mouse.y,
                          settings_toggle_rect(content_area, 2))) {
            desktop->dock_visible = !desktop->dock_visible;
            desktop_update_work_area(desktop);
            desktop_save_user_prefs(desktop);
            mark_scene_dirty(desktop);
            return true;
        }
        if (point_in_rect(event->data.mouse.x, event->data.mouse.y,
                          settings_toggle_rect(content_area, 3))) {
            ude_desktop_execute_action(desktop, UDE_DESKTOP_ACTION_TOGGLE_ICONS);
            desktop_save_user_prefs(desktop);
            return true;
        }
    } else if (page == UDE_SETTINGS_PAGE_ACCESSIBILITY) {
        if (point_in_rect(event->data.mouse.x, event->data.mouse.y,
                          settings_toggle_rect(content_area, 0))) {
            ude_desktop_set_theme(desktop, desktop->theme == ude_theme_by_name("High Contrast")
                                              ? ude_theme_dark()
                                              : ude_theme_by_name("High Contrast"));
            desktop->high_contrast = desktop->theme == ude_theme_by_name("High Contrast");
            desktop_save_user_prefs(desktop);
            return true;
        }
        if (point_in_rect(event->data.mouse.x, event->data.mouse.y,
                          settings_toggle_rect(content_area, 1))) {
            desktop->reduce_motion = !desktop->reduce_motion;
            desktop_save_user_prefs(desktop);
            return true;
        }
        if (point_in_rect(event->data.mouse.x, event->data.mouse.y,
                          settings_toggle_rect(content_area, 2))) {
            desktop->night_light = !desktop->night_light;
            desktop_save_user_prefs(desktop);
            mark_scene_dirty(desktop);
            return true;
        }
        if (point_in_rect(event->data.mouse.x, event->data.mouse.y,
                          settings_toggle_rect(content_area, 3))) {
            desktop->pointer_speed = desktop->pointer_speed > 1 ? 1 : 2;
            desktop_save_user_prefs(desktop);
            return true;
        }
        if (point_in_rect(event->data.mouse.x, event->data.mouse.y,
                          settings_toggle_rect(content_area, 4))) {
            desktop->clock_24h = !desktop->clock_24h;
            format_display_clock(desktop, desktop->clock_text, sizeof(desktop->clock_text));
            desktop_save_user_prefs(desktop);
            mark_scene_dirty(desktop);
            return true;
        }
    } else if (page == UDE_SETTINGS_PAGE_WIDGETS) {
        for (int index = 0; index < desktop->widgets.count; index++) {
            if (point_in_rect(event->data.mouse.x, event->data.mouse.y,
                              settings_widget_row_rect(content_area, index))) {
                (void)ude_widgets_toggle(&desktop->widgets,
                                         desktop->widgets.widgets[index].kind);
                desktop_save_user_prefs(desktop);
                mark_scene_dirty(desktop);
                return true;
            }
        }
    } else if (page == UDE_SETTINGS_PAGE_INPUT) {
        if (point_in_rect(event->data.mouse.x, event->data.mouse.y,
                          settings_toggle_rect(content_area, 0))) {
            desktop->pointer_speed = desktop->pointer_speed > 1 ? 1 : 2;
            desktop_save_user_prefs(desktop);
            return true;
        }
        if (point_in_rect(event->data.mouse.x, event->data.mouse.y,
                          settings_toggle_rect(content_area, 1))) {
            desktop->reduce_motion = !desktop->reduce_motion;
            desktop_save_user_prefs(desktop);
            return true;
        }
    } else if (page == UDE_SETTINGS_PAGE_SESSION) {
        for (int index = 0; index < 4; index++) {
            if (!point_in_rect(event->data.mouse.x, event->data.mouse.y,
                               settings_action_rect(content_area, index))) {
                continue;
            }
            if (index == 0) {
                desktop_cycle_auto_lock(desktop);
            } else if (index == 1) {
                ude_desktop_execute_action(desktop, UDE_DESKTOP_ACTION_LOCK_SESSION);
            } else if (index == 2) {
                ude_desktop_execute_action(desktop, UDE_DESKTOP_ACTION_SIGN_OUT);
            } else {
                ude_desktop_execute_action(desktop, UDE_DESKTOP_ACTION_EXIT);
            }
            return true;
        }
    }
    return false;
}

static void draw_system_info_window(ude_window *window, ude_framebuffer *framebuffer, ude_rect content_area,
                        void *context)
{
    ude_desktop *desktop = (ude_desktop *)context;
    const ude_theme *theme = desktop->theme;
    ude_system_information info;
    char line_buffer[256];

    (void)window;
    ude_fb_fill_rect(framebuffer, content_area, theme->window_background);
    ude_platform_get_system_information(&info);

    ude_fb_draw_text(framebuffer, content_area.x + 16, content_area.y + 16,
                     "ReUnix - Thompson-Ritchie Kernel", theme->accent, 1, content_area);
    ude_fb_draw_text(framebuffer, content_area.x + 16, content_area.y + 38,
                     "Based on AT&T Bell Labs Unix (1979)", theme->text, 1, content_area);
    ude_fb_draw_text(framebuffer, content_area.x + 16, content_area.y + 56,
                     "Original authors: Dennis M. Ritchie & Ken Thompson", theme->text_muted, 1,
                     content_area);

    snprintf(line_buffer, sizeof(line_buffer), "Platform: %s (%s)  User: %s",
             info.system_name, info.machine, desktop->active_username);
    ude_fb_draw_text(framebuffer, content_area.x + 16, content_area.y + 84, line_buffer,
                     theme->text, 1, content_area);

    snprintf(line_buffer, sizeof(line_buffer), "Display: %dx%d (%d bpp)",
             desktop->framebuffer->width, desktop->framebuffer->height,
             desktop->framebuffer->bytes_per_pixel * 8);
    ude_fb_draw_text(framebuffer, content_area.x + 16, content_area.y + 104, line_buffer,
                     theme->text, 1, content_area);

    snprintf(line_buffer, sizeof(line_buffer), "Desktop: UDE (%s)", theme->name);
    ude_fb_draw_text(framebuffer, content_area.x + 16, content_area.y + 124, line_buffer,
                     theme->text, 1, content_area);
}

#define UDE_WALLPAPER_COUNT 4

static void desktop_wallpaper_colors(int index, const ude_theme *theme, ude_color *top,
                                     ude_color *bottom, ude_color *glow)
{
    switch (index) {
    case 1:
        *top = (ude_color){48, 24, 16};
        *bottom = (ude_color){14, 10, 12};
        *glow = (ude_color){240, 140, 60};
        break;
    case 2:
        *top = (ude_color){8, 44, 48};
        *bottom = (ude_color){4, 14, 20};
        *glow = (ude_color){40, 210, 190};
        break;
    case 3:
        *top = (ude_color){20, 22, 28};
        *bottom = (ude_color){10, 12, 16};
        *glow = (ude_color){90, 120, 160};
        break;
    default:
        *top = (ude_color){18, 28, 52};
        *bottom = (ude_color){8, 12, 24};
        *glow = (ude_color){44, 170, 220};
        break;
    }
    if (index < 0 || index > 3) {
        *top = theme->desktop_top;
        *bottom = theme->desktop_bottom;
        *glow = theme->desktop_glow;
    }
}

static int desktop_isqrt(int value)
{
    int result = 0;

    if (value <= 0) {
        return 0;
    }
    while ((result + 1) * (result + 1) <= value) {
        result++;
    }
    return result;
}

static void draw_soft_circle(ude_framebuffer *framebuffer, int center_x, int center_y,
                             int radius, ude_color color, uint8_t alpha, ude_rect clip)
{
    int radius_squared = radius * radius;
    int dy_start;
    int dy_end;

    if (radius <= 0) {
        return;
    }
    dy_start = -radius;
    if (clip.y > center_y + dy_start) {
        dy_start = clip.y - center_y;
    }
    dy_end = radius;
    if (clip.y + clip.height - 1 < center_y + dy_end) {
        dy_end = clip.y + clip.height - 1 - center_y;
    }
    for (int dy = dy_start; dy <= dy_end; dy++) {
        int y = center_y + dy;
        int half = desktop_isqrt(radius_squared - dy * dy);
        ude_rect span;

        if (half <= 0) {
            continue;
        }
        span = ude_rect_intersection(ude_rect_make(center_x - half, y, half * 2, 1), clip);
        if (!ude_rect_is_empty(span)) {
            ude_fb_blend_rect(framebuffer, span, color, alpha);
        }
    }
}

static void draw_mate_wallpaper_art(ude_framebuffer *framebuffer, ude_rect clip);

static void draw_wallpaper_art(ude_desktop *desktop, ude_framebuffer *framebuffer,
                              ude_rect clip)
{
    int width = framebuffer->width;
    int height = framebuffer->height;

    switch (desktop->wallpaper_index) {
    case 1:
        draw_soft_circle(framebuffer, width / 2, height * 3 / 4, height / 4,
                         (ude_color){255, 176, 92}, 30U, clip);
        draw_soft_circle(framebuffer, width / 5, height / 5, height / 5,
                         (ude_color){150, 60, 40}, 24U, clip);
        break;
    case 2:
        draw_soft_circle(framebuffer, width / 4, height / 3, height / 3,
                         (ude_color){64, 230, 200}, 24U, clip);
        draw_soft_circle(framebuffer, width * 4 / 5, height * 3 / 4, height / 5,
                         (ude_color){30, 120, 160}, 30U, clip);
        break;
    case 3:
        for (int y = 0; y < height; y += 48) {
            ude_rect line = ude_rect_intersection(ude_rect_make(0, y, width, 1), clip);
            if (!ude_rect_is_empty(line)) {
                ude_fb_blend_rect(framebuffer, line, (ude_color){120, 150, 190}, 26U);
            }
        }
        for (int x = 0; x < width; x += 64) {
            ude_rect line = ude_rect_intersection(ude_rect_make(x, 0, 1, height), clip);
            if (!ude_rect_is_empty(line)) {
                ude_fb_blend_rect(framebuffer, line, (ude_color){120, 150, 190}, 20U);
            }
        }
        draw_soft_circle(framebuffer, width * 3 / 4, height / 3, height / 3,
                         (ude_color){90, 140, 220}, 20U, clip);
        break;
    default:
        draw_soft_circle(framebuffer, width * 3 / 4, height / 3, height / 3,
                         (ude_color){56, 190, 235}, 26U, clip);
        draw_soft_circle(framebuffer, width / 5, height * 2 / 3, height / 4,
                         (ude_color){130, 96, 230}, 20U, clip);
        {
            ude_rect horizon =
                ude_rect_intersection(ude_rect_make(0, height * 2 / 3, width, 1), clip);
            if (!ude_rect_is_empty(horizon)) {
                ude_fb_blend_rect(framebuffer, horizon, (ude_color){120, 210, 255}, 60U);
            }
        }
        draw_mate_wallpaper_art(framebuffer, clip);
        break;
    }
}

static void draw_widget_card(ude_framebuffer *framebuffer, ude_rect bounds,
                             const ude_theme *theme, ude_color accent, bool raised)
{
    ude_rect shadow = ude_rect_make(bounds.x + 3, bounds.y + 3, bounds.width, bounds.height);

    ude_fb_blend_rect(framebuffer, shadow, (ude_color){4, 8, 14}, raised ? 130U : 80U);
    ude_fb_fill_rect(framebuffer, bounds, theme->menu_background);
    ude_fb_draw_outline(framebuffer, bounds, 1,
                        raised ? accent : theme->window_border_inactive);
    ude_fb_fill_rect(framebuffer, ude_rect_make(bounds.x, bounds.y, 3, bounds.height), accent);
}

static void draw_wrapped_text(ude_framebuffer *framebuffer, ude_rect area, const char *text,
                              ude_color color, int max_lines)
{
    int x = area.x;
    int y = area.y;
    int lines = 1;
    int advance = ude_font_advance(1);

    for (const char *cursor = text; *cursor != '\0' && lines <= max_lines; cursor++) {
        if (*cursor == '\n') {
            x = area.x;
            y += 10;
            lines++;
            continue;
        }
        if (x + advance > area.x + area.width) {
            x = area.x;
            y += 10;
            lines++;
            if (lines > max_lines) {
                break;
            }
        }
        ude_fb_draw_char(framebuffer, x, y, *cursor, color, 1, area);
        x += advance;
    }
}

static void draw_clock_widget(ude_desktop *desktop, ude_framebuffer *framebuffer,
                              const ude_widget *widget, bool raised)
{
    const ude_theme *theme = desktop->theme;
    ude_rect bounds = widget->bounds;
    char time_text[8];
    char line[48];
    size_t length = strlen(desktop->clock_text);

    if (length > 5) {
        length = 5;
    }
    memcpy(time_text, desktop->clock_text, length);
    time_text[length] = '\0';

    draw_widget_card(framebuffer, bounds, theme, theme->accent, raised);
    ude_fb_draw_text(framebuffer, bounds.x + 14, bounds.y + 10, time_text, theme->text, 2,
                     bounds);
    snprintf(line, sizeof(line), "Workspace %d", desktop->active_workspace + 1);
    ude_fb_draw_text(framebuffer, bounds.x + 14, bounds.y + 36, line, theme->text_muted, 1,
                     bounds);
    ude_fb_draw_text(framebuffer, bounds.x + 14, bounds.y + 50, desktop->active_username,
                     theme->accent, 1, bounds);
}

static void draw_system_widget(ude_desktop *desktop, ude_framebuffer *framebuffer,
                                const ude_widget *widget, bool raised)
{
    const ude_theme *theme = desktop->theme;
    ude_rect bounds = widget->bounds;
    ude_system_information info;
    char line[160];

    memset(&info, 0, sizeof(info));
    ude_platform_get_system_information(&info);
    draw_widget_card(framebuffer, bounds, theme, theme->accent, raised);
    ude_fb_draw_text(framebuffer, bounds.x + 14, bounds.y + 8, "System", theme->accent, 1,
                     bounds);

    if (info.memory_stats_available && info.total_memory_bytes > 0) {
        ude_rect bar = ude_rect_make(bounds.x + 14, bounds.y + 26, bounds.width - 28, 8);
        uint32_t total_kb = (uint32_t)(info.total_memory_bytes >> 10);
        uint32_t used_kb = (uint32_t)(info.used_memory_bytes >> 10);
        int percent = total_kb > 0 ? (int)((used_kb * 100U) / total_kb) : 0;
        if (percent < 0) {
            percent = 0;
        } else if (percent > 100) {
            percent = 100;
        }
        ude_fb_fill_rect(framebuffer, bar, theme->field);
        ude_fb_draw_outline(framebuffer, bar, 1, theme->window_border_inactive);
        if (percent > 0) {
            ude_fb_fill_rect(framebuffer,
                             ude_rect_make(bar.x, bar.y, bar.width * percent / 100, bar.height),
                             percent > 85 ? (ude_color){239, 68, 68} : theme->accent);
        }
        snprintf(line, sizeof(line), "Memory %d%%", percent);
        ude_fb_draw_text(framebuffer, bounds.x + 14, bounds.y + 40, line, theme->text, 1,
                         bounds);
    } else {
        snprintf(line, sizeof(line), "%s %s", info.system_name, info.machine);
        ude_fb_draw_text(framebuffer, bounds.x + 14, bounds.y + 28, line, theme->text, 1,
                         bounds);
    }
    snprintf(line, sizeof(line), "Windows %d  WS %d",
             ude_wm_visible_window_count(&desktop->window_manager),
             desktop->active_workspace + 1);
    ude_fb_draw_text(framebuffer, bounds.x + 14, bounds.y + 52, line, theme->text_muted, 1,
                     bounds);
}

static void draw_search_widget(ude_desktop *desktop, ude_framebuffer *framebuffer,
                                const ude_widget *widget, bool raised)
{
    const ude_theme *theme = desktop->theme;
    ude_rect bounds = widget->bounds;

    (void)raised;
    ude_fb_fill_rect(framebuffer, bounds, theme->menu_background);
    ude_fb_draw_outline(framebuffer, bounds, 1,
                        desktop->search_open ? theme->accent : theme->window_border_inactive);
    ude_fb_draw_text(framebuffer, bounds.x + 10, bounds.y + 12, "??", theme->accent, 1,
                     bounds);
    ude_fb_draw_text(framebuffer, bounds.x + 30, bounds.y + 12, "Search apps and files...",
                     theme->text_muted, 1, bounds);
}

static void draw_notes_widget(ude_desktop *desktop, ude_framebuffer *framebuffer,
                               const ude_widget *widget, bool raised)
{
    const ude_theme *theme = desktop->theme;
    ude_rect bounds = widget->bounds;
    ude_rect body = ude_rect_make(bounds.x + 12, bounds.y + 24, bounds.width - 24,
                                  bounds.height - 32);
    ude_color note_color = {245, 200, 66};

    draw_widget_card(framebuffer, bounds, theme, note_color, raised || desktop->notes_editing);
    ude_fb_draw_text(framebuffer, bounds.x + 12, bounds.y + 8, "Notes", theme->text, 1,
                     bounds);
    ude_fb_draw_text(framebuffer, bounds.x + bounds.width - 60, bounds.y + 8,
                     desktop->notes_editing ? "editing" : "click", theme->text_muted, 1,
                     bounds);
    if (desktop->desktop_note[0] != '\0') {
        draw_wrapped_text(framebuffer, body, desktop->desktop_note, theme->text, 7);
    } else {
        draw_wrapped_text(framebuffer, body, "Click to write a note...", theme->text_muted, 7);
    }
}

static void draw_desktop_widgets(ude_desktop *desktop, ude_framebuffer *framebuffer)
{
    if (desktop->login_active || desktop->lock_active) {
        return;
    }
    for (int index = 0; index < desktop->widgets.count; index++) {
        const ude_widget *widget = &desktop->widgets.widgets[index];
        bool raised = desktop->dragging_widget_index == index;

        if (!widget->enabled || !desktop_needs_redraw(desktop, widget->bounds)) {
            continue;
        }
        switch (widget->kind) {
        case UDE_WIDGET_CLOCK:
            draw_clock_widget(desktop, framebuffer, widget, raised);
            break;
        case UDE_WIDGET_SYSTEM:
            draw_system_widget(desktop, framebuffer, widget, raised);
            break;
        case UDE_WIDGET_SEARCH:
            draw_search_widget(desktop, framebuffer, widget, raised);
            break;
        case UDE_WIDGET_NOTES:
            draw_notes_widget(desktop, framebuffer, widget, raised);
            break;
        default:
            break;
        }
    }
}

static bool activate_desktop_widget(ude_desktop *desktop, ude_widget_kind kind)
{
    switch (kind) {
    case UDE_WIDGET_CLOCK:
        return ude_desktop_execute_action(desktop, UDE_DESKTOP_ACTION_OPEN_CLOCK);
    case UDE_WIDGET_SYSTEM:
        return ude_desktop_execute_action(desktop, UDE_DESKTOP_ACTION_OPEN_SYSMON);
    case UDE_WIDGET_SEARCH:
        return ude_desktop_execute_action(desktop, UDE_DESKTOP_ACTION_OPEN_SEARCH);
    case UDE_WIDGET_NOTES:
        desktop->notes_editing = true;
        mark_scene_dirty(desktop);
        return true;
    default:
        return false;
    }
}

static uint8_t *wallpaper_cache = NULL;
static size_t wallpaper_cache_size = 0;
static const ude_theme *wallpaper_cache_theme = NULL;
static int wallpaper_cache_index = -1;
static int wallpaper_cache_width = 0;
static int wallpaper_cache_height = 0;

static bool build_wallpaper_cache(ude_desktop *desktop, ude_framebuffer *framebuffer,
                                  ude_color top, ude_color bottom, ude_color glow)
{
    size_t needed;
    ude_framebuffer scratch;

    if (framebuffer->format != UDE_PIXEL_FORMAT_RGB888 || framebuffer->pixels == NULL) {
        return false;
    }
    needed = (size_t)framebuffer->width * (size_t)framebuffer->height * 3U;
    if (wallpaper_cache_size != needed) {
        uint8_t *next = (uint8_t *)realloc(wallpaper_cache, needed);
        if (next == NULL) {
            return false;
        }
        wallpaper_cache = next;
        wallpaper_cache_size = needed;
    }
    if (!ude_fb_wrap(&scratch, wallpaper_cache, framebuffer->width, framebuffer->height,
                     framebuffer->width * 3, UDE_PIXEL_FORMAT_RGB888)) {
        return false;
    }
    ude_fb_fill_gradient(&scratch,
                         ude_rect_make(0, 0, framebuffer->width, framebuffer->height), top,
                         bottom);
    ude_fb_blend_rect(&scratch,
                      ude_rect_make(0, framebuffer->height / 3, framebuffer->width,
                                    framebuffer->height / 3),
                      glow, 28U);
    draw_wallpaper_art(desktop, &scratch,
                       ude_rect_make(0, 0, framebuffer->width, framebuffer->height));
    wallpaper_cache_theme = desktop->theme;
    wallpaper_cache_index = desktop->wallpaper_index;
    wallpaper_cache_width = framebuffer->width;
    wallpaper_cache_height = framebuffer->height;
    return true;
}

/* Large translucent facets and a wordmark, echoing OpenIndiana's default wallpaper. */

static void wallpaper_blend_span(ude_framebuffer *framebuffer, int y, int x0, int x1,
                                 ude_color color, uint8_t alpha, ude_rect clip)
{
    ude_rect span;

    if (x1 <= x0) {
        return;
    }
    span = ude_rect_intersection(ude_rect_make(x0, y, x1 - x0, 1), clip);
    if (!ude_rect_is_empty(span)) {
        ude_fb_blend_rect(framebuffer, span, color, alpha);
    }
}

static void wallpaper_blend_triangle(ude_framebuffer *framebuffer, int ax, int ay, int bx, int by,
                                     int cx, int cy, ude_color color, uint8_t alpha,
                                     ude_rect clip)
{
    int x0 = ax, y0 = ay, x1 = bx, y1 = by, x2 = cx, y2 = cy;
    int tx, ty;

    if (y0 > y1) {
        tx = x0; ty = y0; x0 = x1; y0 = y1; x1 = tx; y1 = ty;
    }
    if (y1 > y2) {
        tx = x1; ty = y1; x1 = x2; y1 = y2; x2 = tx; y2 = ty;
    }
    if (y0 > y1) {
        tx = x0; ty = y0; x0 = x1; y0 = y1; x1 = tx; y1 = ty;
    }
    if (y0 == y2) {
        return;
    }
    for (int y = y0; y <= y2; y++) {
        int xa, xb;
        if (y < y1) {
            xa = (y1 == y0) ? x0 : x0 + (x1 - x0) * (y - y0) / (y1 - y0);
            xb = x0 + (x2 - x0) * (y - y0) / (y2 - y0);
        } else {
            xa = (y2 == y1) ? x1 : x1 + (x2 - x1) * (y - y1) / (y2 - y1);
            xb = x0 + (x2 - x0) * (y - y0) / (y2 - y0);
        }
        if (xa > xb) {
            int swap = xa;
            xa = xb;
            xb = swap;
        }
        wallpaper_blend_span(framebuffer, y, xa, xb + 1, color, alpha, clip);
    }
}

static void wallpaper_draw_ellipse(ude_framebuffer *framebuffer, int cx, int cy, int rx, int ry,
                                   ude_color color, ude_rect clip)
{
    if (ry <= 0 || rx <= 0) {
        return;
    }
    for (int dy = -ry; dy <= ry; dy++) {
        int half = rx - (rx * dy * dy) / (ry * ry);
        wallpaper_blend_span(framebuffer, cy + dy, cx - half, cx - half + 2, color, 120U, clip);
        wallpaper_blend_span(framebuffer, cy + dy, cx + half - 2, cx + half, color, 120U, clip);
    }
}

static void draw_mate_wallpaper_art(ude_framebuffer *framebuffer, ude_rect clip)
{
    int w = framebuffer->width;
    int h = framebuffer->height;
    int panel_top = h - UDE_DESKTOP_TASKBAR_HEIGHT;
    ude_color facet = {120, 180, 235};
    ude_color ink = {150, 200, 240};
    const char *word = "ReUnix";
    int scale = 4;
    int text_w = ude_font_text_width(word, scale);
    int text_x = w - text_w - 44;
    int text_y = panel_top - 78;

    /* Angular shards across the desktop. */
    wallpaper_blend_triangle(framebuffer, 0, 0, w * 3 / 5, 0, 0, h * 3 / 4, facet, 22U, clip);
    wallpaper_blend_triangle(framebuffer, w, 0, w * 2 / 5, h, w, h * 2 / 3, facet, 16U, clip);
    wallpaper_blend_triangle(framebuffer, 0, h, w / 2, h / 3, w / 3, h, facet, 14U, clip);

    /* Wordmark with an elliptical swoosh, bottom-right like OpenIndiana. */
    wallpaper_draw_ellipse(framebuffer, text_x + text_w / 2, text_y + 30, text_w / 2 + 16, 12, ink,
                           clip);
    {
        ude_rect text_clip = ude_rect_intersection(
            clip, ude_rect_make(text_x - 4, text_y - 4, text_w + 8, 32));
        if (!ude_rect_is_empty(text_clip)) {
            ude_fb_draw_text(framebuffer, text_x, text_y, word, ink, scale, text_clip);
        }
    }
}

static void draw_desktop_background(void *context, ude_framebuffer *framebuffer, ude_rect area)
{
    ude_desktop *desktop = (ude_desktop *)context;
    const ude_theme *theme = desktop->theme;
    ude_color wp_top;
    ude_color wp_bottom;
    ude_color wp_glow;

    (void)area;
    desktop_wallpaper_colors(desktop->wallpaper_index, theme, &wp_top, &wp_bottom, &wp_glow);
    if (wallpaper_cache == NULL || wallpaper_cache_theme != theme ||
        wallpaper_cache_index != desktop->wallpaper_index ||
        wallpaper_cache_width != framebuffer->width ||
        wallpaper_cache_height != framebuffer->height) {
        (void)build_wallpaper_cache(desktop, framebuffer, wp_top, wp_bottom, wp_glow);
    }
    if (wallpaper_cache != NULL && wallpaper_cache_theme == theme &&
        wallpaper_cache_index == desktop->wallpaper_index &&
        wallpaper_cache_width == framebuffer->width &&
        wallpaper_cache_height == framebuffer->height) {
        int y_start = 0;
        int y_end = framebuffer->height;
        int x_start = 0;
        int x_end = framebuffer->width;
        if (desktop->frame_partial) {
            if (desktop->frame_dirty_rect.y > y_start) {
                y_start = desktop->frame_dirty_rect.y;
            }
            if (desktop->frame_dirty_rect.y + desktop->frame_dirty_rect.height < y_end) {
                y_end = desktop->frame_dirty_rect.y + desktop->frame_dirty_rect.height;
            }
            if (desktop->frame_dirty_rect.x > x_start) {
                x_start = desktop->frame_dirty_rect.x;
            }
            if (desktop->frame_dirty_rect.x + desktop->frame_dirty_rect.width < x_end) {
                x_end = desktop->frame_dirty_rect.x + desktop->frame_dirty_rect.width;
            }
        }
        if (y_start < 0) {
            y_start = 0;
        }
        if (y_end > framebuffer->height) {
            y_end = framebuffer->height;
        }
        if (x_start < 0) {
            x_start = 0;
        }
        if (x_end > framebuffer->width) {
            x_end = framebuffer->width;
        }
        if (x_end > x_start) {
            for (int y = y_start; y < y_end; y++) {
                memcpy(framebuffer->pixels + (size_t)y * (size_t)framebuffer->pitch +
                           (size_t)x_start * 3U,
                       wallpaper_cache + (size_t)y * (size_t)framebuffer->width * 3U +
                           (size_t)x_start * 3U,
                       (size_t)(x_end - x_start) * 3U);
            }
        }
    } else {
        ude_fb_fill_gradient(framebuffer,
                             ude_rect_make(0, 0, framebuffer->width, framebuffer->height),
                             wp_top, wp_bottom);
        ude_fb_blend_rect(framebuffer,
                          ude_rect_make(0, framebuffer->height / 3, framebuffer->width,
                                        framebuffer->height / 3),
                          wp_glow, 28U);
        draw_wallpaper_art(desktop, framebuffer,
                           desktop->frame_partial ? desktop->frame_dirty_rect
                                                  : ude_rect_make(0, 0, framebuffer->width,
                                                                  framebuffer->height));
    }

    if (desktop->show_desktop_icons) {
        for (int index = 0; index < desktop->icon_count; index++) {
            const ude_desktop_icon *icon = &desktop->icons[index];
            ude_rect tile;
            ude_rect shadow;
            int label_width;
            int label_x;
            if (!desktop_needs_redraw(desktop, icon->bounds)) {
                continue;
            }
            tile = ude_rect_make(icon->bounds.x + 8, icon->bounds.y + 2, 56, 46);
            shadow = ude_rect_make(tile.x + 3, tile.y + 3, tile.width, tile.height);
            label_width = ude_font_text_width(icon->label, 1);
            label_x = icon->bounds.x + (icon->bounds.width - label_width) / 2;

            if (icon->selected) {
                ude_fb_fill_rect(framebuffer, icon->bounds, theme->menu_hover);
                ude_fb_draw_outline(framebuffer, icon->bounds, 1, theme->accent);
            }
            ude_fb_blend_rect(framebuffer, shadow, (ude_color){0, 0, 0}, 90U);
            ude_fb_fill_rect(framebuffer, tile, theme->icon_tile);
            ude_fb_draw_outline(framebuffer, tile, 1,
                                icon->selected ? theme->accent
                                               : theme->window_border_inactive);
            ude_fb_fill_rect(framebuffer, ude_rect_make(tile.x, tile.y, tile.width, 3),
                             icon->badge_color);
            ude_icon_draw(framebuffer, desktop_action_icon(icon->action),
                          ude_rect_make(tile.x + 14, tile.y + 9, 28, 28), icon->badge_color,
                          theme->title_text);
            /* MATE desktop icons use plain labels with a soft shadow, no plate. */
            ude_fb_draw_text(framebuffer, label_x + 1, icon->bounds.y + 54, icon->label,
                             (ude_color){10, 18, 30}, 1, icon->bounds);
            ude_fb_draw_text(framebuffer, label_x, icon->bounds.y + 53, icon->label,
                             (ude_color){248, 250, 252}, 1, icon->bounds);
        }
    }

    draw_desktop_widgets(desktop, framebuffer);
}

static void draw_software_cursor(ude_framebuffer *framebuffer, int cursor_x, int cursor_y,
                                 ude_cursor_shape shape)
{
    const char *const *cursor_rows = ude_cursor_bitmap(shape);
    int hot_x = 0;
    int hot_y = 0;

    ude_cursor_hotspot(shape, &hot_x, &hot_y);
    for (int row = 0; row < UDE_CURSOR_HEIGHT; row++) {
        for (int col = 0; col < UDE_CURSOR_WIDTH; col++) {
            char pixel = cursor_rows[row][col];
            int px = cursor_x - hot_x + col;
            int py = cursor_y - hot_y + row;
            if (px < 0 || py < 0 || px >= framebuffer->width || py >= framebuffer->height) {
                continue;
            }
            if (pixel == 'X') {
                ude_fb_put_pixel(framebuffer, px, py, (ude_color){0x0f, 0x17, 0x2a});
            } else if (pixel == 'W') {
                ude_fb_put_pixel(framebuffer, px, py, (ude_color){0xf8, 0xfa, 0xfc});
            }
        }
    }
}

static ude_cursor_shape desktop_pointer_shape_at(ude_desktop *desktop, int x, int y)
{
    int height = desktop->framebuffer != NULL ? desktop->framebuffer->height : 720;
    ude_wm_hit hit;

    if (desktop->start_menu_open || desktop->context_menu_open ||
        desktop->taskbar_menu_open || desktop->quick_settings_open ||
        desktop->notification_center_open || desktop->overview_open) {
        return UDE_CURSOR_HAND;
    }
    if (y < UDE_DESKTOP_TOP_PANEL_HEIGHT ||
        y >= height - UDE_DESKTOP_TASKBAR_HEIGHT) {
        return UDE_CURSOR_HAND;
    }
    for (int index = 0; index < desktop->icon_count; index++) {
        if (ude_rect_contains(desktop->icons[index].bounds, x, y)) {
            return UDE_CURSOR_HAND;
        }
    }
    hit = ude_wm_hit_test(&desktop->window_manager, x, y);
    if (hit.window != NULL) {
        if (hit.region == UDE_WM_HIT_CLOSE_BUTTON ||
            hit.region == UDE_WM_HIT_MINIMIZE_BUTTON ||
            hit.region == UDE_WM_HIT_MAXIMIZE_BUTTON ||
            hit.region == UDE_WM_HIT_TITLE) {
            return UDE_CURSOR_HAND;
        }
        if (hit.region == UDE_WM_HIT_RESIZE_CORNER) {
            return UDE_CURSOR_RESIZE_HORIZONTAL;
        }
    }
    return UDE_CURSOR_ARROW;
}

static void draw_login_overlay(const ude_desktop *desktop, ude_framebuffer *framebuffer, const ude_theme *theme)
{
    if (desktop->login_setup_mode) {
        ude_rect card = ude_rect_make((framebuffer->width - 460) / 2,
                                      (framebuffer->height - 320) / 2, 460, 320);
        ude_rect title_bar = ude_rect_make(card.x + 1, card.y + 1, card.width - 2, 28);
        ude_rect root_box = ude_rect_make(card.x + 24, card.y + 70, card.width - 48, 26);
        ude_rect user_box = ude_rect_make(card.x + 24, card.y + 128, card.width - 48, 26);
        ude_rect pass_box = ude_rect_make(card.x + 24, card.y + 186, card.width - 48, 26);
        ude_rect submit_btn = ude_rect_make(card.x + 24, card.y + 236, 170, 32);
        ude_rect back_btn = ude_rect_make(card.x + 206, card.y + 236, 130, 32);
        char masked_root[32];
        char masked_pass[32];
        size_t root_len = strlen(desktop->setup_root_password);
        size_t pass_len = strlen(desktop->login_password);

        if (root_len >= sizeof(masked_root)) {
            root_len = sizeof(masked_root) - 1U;
        }
        if (pass_len >= sizeof(masked_pass)) {
            pass_len = sizeof(masked_pass) - 1U;
        }
        memset(masked_root, '*', root_len);
        masked_root[root_len] = '\0';
        memset(masked_pass, '*', pass_len);
        masked_pass[pass_len] = '\0';

        ude_fb_fill_rect(framebuffer, card, theme->window_background);
        ude_fb_draw_outline(framebuffer, card, 2, theme->accent);
        ude_fb_fill_rect(framebuffer, title_bar, theme->title_background);
        ude_fb_draw_text(framebuffer, title_bar.x + 12, title_bar.y + 9,
                         "ReUnix Account Setup - Root & User",
                         title_ink(theme, theme->title_background), 1, title_bar);

        ude_fb_draw_text(framebuffer, root_box.x, root_box.y - 15,
                         "Root Password (default: root):", theme->text, 1, card);
        ude_fb_fill_rect(framebuffer, root_box, theme->field);
        ude_fb_draw_outline(framebuffer, root_box, 1,
                            desktop->login_active_field == 0 ? theme->accent
                                                             : theme->window_border_inactive);
        ude_fb_draw_text(framebuffer, root_box.x + 8, root_box.y + 8, masked_root,
                         theme->field_text, 1, root_box);

        ude_fb_draw_text(framebuffer, user_box.x, user_box.y - 15,
                         "New Username (leave empty to login as root):", theme->text, 1, card);
        ude_fb_fill_rect(framebuffer, user_box, theme->field);
        ude_fb_draw_outline(framebuffer, user_box, 1,
                            desktop->login_active_field == 1 ? theme->accent
                                                             : theme->window_border_inactive);
        ude_fb_draw_text(framebuffer, user_box.x + 8, user_box.y + 8, desktop->login_username,
                         theme->field_text, 1, user_box);

        ude_fb_draw_text(framebuffer, pass_box.x, pass_box.y - 15,
                         "New User Password:", theme->text, 1, card);
        ude_fb_fill_rect(framebuffer, pass_box, theme->field);
        ude_fb_draw_outline(framebuffer, pass_box, 1,
                            desktop->login_active_field == 2 ? theme->accent
                                                             : theme->window_border_inactive);
        ude_fb_draw_text(framebuffer, pass_box.x + 8, pass_box.y + 8, masked_pass,
                         theme->field_text, 1, pass_box);

        ude_fb_fill_rect(framebuffer, submit_btn, theme->accent);
        ude_fb_draw_text(framebuffer, submit_btn.x + 16, submit_btn.y + 10, "Save & Login",
                         theme->accent_text, 1, submit_btn);

        ude_fb_fill_rect(framebuffer, back_btn, theme->button);
        ude_fb_draw_outline(framebuffer, back_btn, 1, theme->window_border_inactive);
        ude_fb_draw_text(framebuffer, back_btn.x + 18, back_btn.y + 10, "Sign In...",
                         theme->text, 1, back_btn);

        if (desktop->login_error[0] != '\0') {
            ude_fb_draw_text(framebuffer, card.x + 24, card.y + 284, desktop->login_error,
                             (ude_color){0xdc, 0x26, 0x26}, 1, card);
        }
        return;
    }

    {
        ude_rect card = ude_rect_make((framebuffer->width - 420) / 2,
                                      (framebuffer->height - 260) / 2, 420, 260);
        ude_rect title_bar = ude_rect_make(card.x + 1, card.y + 1, card.width - 2, 28);
        ude_rect user_box = ude_rect_make(card.x + 24, card.y + 74, card.width - 48, 28);
        ude_rect pass_box = ude_rect_make(card.x + 24, card.y + 134, card.width - 48, 28);
        ude_rect submit_btn = ude_rect_make(card.x + 24, card.y + 188, 130, 32);
        ude_rect setup_btn = ude_rect_make(card.x + 168, card.y + 188, 170, 32);
        char masked_pass[32];
        size_t pass_len = strlen(desktop->login_password);

        if (pass_len >= sizeof(masked_pass)) {
            pass_len = sizeof(masked_pass) - 1U;
        }
        memset(masked_pass, '*', pass_len);
        masked_pass[pass_len] = '\0';

        ude_fb_fill_rect(framebuffer, card, theme->window_background);
        ude_fb_draw_outline(framebuffer, card, 2, theme->accent);
        ude_fb_fill_rect(framebuffer, title_bar, theme->title_background);
        ude_fb_draw_text(framebuffer, title_bar.x + 12, title_bar.y + 9,
                         "Sign In to ReUnix",
                         title_ink(theme, theme->title_background), 1, title_bar);

        ude_fb_draw_text(framebuffer, user_box.x, user_box.y - 16, "Username:",
                         theme->text, 1, card);
        ude_fb_fill_rect(framebuffer, user_box, theme->field);
        ude_fb_draw_outline(framebuffer, user_box, 1,
                            desktop->login_active_field == 0 ? theme->accent
                                                             : theme->window_border_inactive);
        ude_fb_draw_text(framebuffer, user_box.x + 8, user_box.y + 9, desktop->login_username,
                         theme->field_text, 1, user_box);

        ude_fb_draw_text(framebuffer, pass_box.x, pass_box.y - 16, "Password:",
                         theme->text, 1, card);
        ude_fb_fill_rect(framebuffer, pass_box, theme->field);
        ude_fb_draw_outline(framebuffer, pass_box, 1,
                            desktop->login_active_field == 1 ? theme->accent
                                                             : theme->window_border_inactive);
        ude_fb_draw_text(framebuffer, pass_box.x + 8, pass_box.y + 9, masked_pass,
                         theme->field_text, 1, pass_box);

        ude_fb_fill_rect(framebuffer, submit_btn, theme->accent);
        ude_fb_draw_text(framebuffer, submit_btn.x + 28, submit_btn.y + 10, "Sign In",
                         theme->accent_text, 1, submit_btn);

        ude_fb_fill_rect(framebuffer, setup_btn, theme->button);
        ude_fb_draw_outline(framebuffer, setup_btn, 1, theme->window_border_inactive);
        ude_fb_draw_text(framebuffer, setup_btn.x + 16, setup_btn.y + 10, "Setup / New User",
                         theme->text, 1, setup_btn);

        if (desktop->login_error[0] != '\0') {
            ude_fb_draw_text(framebuffer, card.x + 24, card.y + 232, desktop->login_error,
                             (ude_color){0xdc, 0x26, 0x26}, 1, card);
        }
    }
}

/* Right-side panel clock, formatted like the MATE clock (date + time). */

static void
format_clock_date(char *buffer, size_t capacity)
{
    static const char *const weekdays[7] = {"Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"};
    static const char *const months[12] = {"Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                           "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
    uint32_t epoch = 0;
    bool rtc_valid = false;
    uint32_t local;
    int days;
    int weekday;
    int z;
    int era;
    int doe;
    int yoe;
    int doy;
    int mp;
    int day;
    int month;

    if (buffer == NULL || capacity == 0) {
        return;
    }
    buffer[0] = '\0';
    if (!ude_platform_get_time_info(&epoch, &rtc_valid) || !rtc_valid) {
        return;
    }
    local = epoch + (uint32_t)(ude_platform_get_tz_offset() * 60);
    days = (int)(local / 86400U);
    weekday = (days + 4) % 7; /* 1970-01-01 was a Thursday. */
    if (weekday < 0) {
        weekday += 7;
    }
    /* Civil-from-days conversion; all intermediate values stay 32-bit. */
    z = days + 719468;
    era = z / 146097;
    doe = z - era * 146097;
    yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    mp = (5 * doy + 2) / 153;
    day = doy - (153 * mp + 2) / 5 + 1;
    month = mp < 10 ? mp + 3 : mp - 9;
    snprintf(buffer, capacity, "%s %d %s", weekdays[weekday], day, months[month - 1]);
}

static void
format_status_text(const ude_desktop *desktop, char *buffer, size_t buffer_size)
{
    char date[24];
    char time_text[16];

    format_clock_date(date, sizeof(date));
    snprintf(time_text, sizeof(time_text), "%s", desktop->clock_text);
    /* The MATE clock shows hours and minutes only. */
    if (time_text[5] == ':') {
        time_text[5] = '\0';
    }
    if (date[0] != '\0') {
        snprintf(buffer, buffer_size, "%s  %s", date, time_text);
    } else {
        snprintf(buffer, buffer_size, "%s", time_text);
    }
}

static ude_rect
status_pill_rect(const ude_desktop *desktop)
{
    char status_text[80];
    int status_w;

    format_status_text(desktop, status_text, sizeof(status_text));
    status_w = ude_font_text_width(status_text, 1);
    return ude_rect_make(desktop->framebuffer->width - status_w - 22, 4, status_w + 14,
                         UDE_DESKTOP_TOP_PANEL_HEIGHT - 8);
}

/* MATE-style panel indicators: search, quick settings and clipboard. */

static ude_rect
top_indicator_rect(const ude_desktop *desktop, int index)
{
    ude_rect status = status_pill_rect(desktop);
    int x = status.x - 8 - 3 * 24 + index * 24;
    return ude_rect_make(x, 6, 20, UDE_DESKTOP_TOP_PANEL_HEIGHT - 12);
}

static void draw_top_panel(ude_desktop *desktop, ude_framebuffer *framebuffer)
{
    const ude_theme *theme = desktop->theme;
    ude_rect top_panel = ude_rect_make(0, 0, framebuffer->width, UDE_DESKTOP_TOP_PANEL_HEIGHT);

    ude_fb_fill_rect(framebuffer, top_panel, theme->panel_background);
    ude_fb_draw_hline(framebuffer, 0, 0, framebuffer->width, theme->window_border_inactive);
    ude_fb_draw_hline(framebuffer, 0, UDE_DESKTOP_TOP_PANEL_HEIGHT - 1, framebuffer->width,
                      theme->accent);

    for (int menu_index = 0; menu_index < UDE_TOP_MENU_COUNT; menu_index++) {
        ude_rect btn = menu_button_rect(menu_index);
        bool active_menu = (desktop->open_menu_index == menu_index);
        bool hovered = point_in_rect(desktop->pointer_x, desktop->pointer_y, btn);
        /* Flat menubar like MATE: no box unless hovered or open. */
        if (active_menu) {
            /* MATE menubar: the open menu button looks pressed, not highlighted. */
            ude_fb_fill_rect(framebuffer, btn, theme->button);
            ude_fb_draw_outline(framebuffer, btn, 1, theme->window_border_inactive);
        } else if (hovered) {
            ude_fb_fill_rect(framebuffer, btn, theme->menu_hover);
        }
        ude_fb_draw_text(framebuffer, btn.x + 7, btn.y + 7, top_menu_titles[menu_index],
                         theme->panel_text, 1, btn);
    }

    {
        bool indicator_active[UDE_DESKTOP_INDICATOR_COUNT];
        indicator_active[UDE_DESKTOP_INDICATOR_SEARCH] = desktop->search_open;
        indicator_active[UDE_DESKTOP_INDICATOR_QUICK_SETTINGS] = desktop->quick_settings_open;
        indicator_active[UDE_DESKTOP_INDICATOR_CLIPBOARD] = desktop->clipboard_open;
        for (int idx = 0; idx < UDE_DESKTOP_INDICATOR_COUNT; idx++) {
            ude_rect pill = top_indicator_rect(desktop, idx);
            bool hovered = point_in_rect(desktop->pointer_x, desktop->pointer_y, pill);
            bool active_ind = indicator_active[idx];
            ude_color glyph_color = active_ind ? theme->accent_text : theme->panel_text;
            int gx = pill.x + 5;
            int gy = pill.y + 4;

            if (active_ind) {
                ude_fb_fill_rect(framebuffer, pill, theme->accent);
            } else if (hovered) {
                ude_fb_fill_rect(framebuffer, pill, theme->menu_hover);
            }
            if (idx == UDE_DESKTOP_INDICATOR_SEARCH) {
                /* Magnifier: lens ring with a handle. */
                ude_fb_draw_outline(framebuffer, ude_rect_make(gx, gy, 7, 7), 1, glyph_color);
                ude_fb_fill_rect(framebuffer, ude_rect_make(gx + 6, gy + 6, 4, 2), glyph_color);
            } else if (idx == UDE_DESKTOP_INDICATOR_QUICK_SETTINGS) {
                /* Sliders: three stacked bars. */
                ude_fb_fill_rect(framebuffer, ude_rect_make(gx, gy, 10, 2), glyph_color);
                ude_fb_fill_rect(framebuffer, ude_rect_make(gx, gy + 4, 10, 2), glyph_color);
                ude_fb_fill_rect(framebuffer, ude_rect_make(gx, gy + 8, 10, 2), glyph_color);
            } else {
                /* Clipboard: board with a clip tab. */
                ude_fb_draw_outline(framebuffer, ude_rect_make(gx, gy + 2, 9, 8), 1, glyph_color);
                ude_fb_fill_rect(framebuffer, ude_rect_make(gx + 2, gy, 5, 3), glyph_color);
            }
        }
    }

    {
        char status_text[80];
        ude_rect pill;
        format_status_text(desktop, status_text, sizeof(status_text));
        pill = status_pill_rect(desktop);
        ude_fb_draw_text(framebuffer, pill.x + 7, pill.y + 6, status_text,
                         theme->panel_text, 1, pill);
    }
}

/*
 * Scratch buffer for Nuklear's baked font atlas (host build only).
 * The default font at 13px typically produces a ~256x32 atlas = 8 KiB.
 * We allocate 64 KiB to be safe. This buffer is only used when
 * UDE_NUKLEAR_AVAILABLE is defined and Nuklear is initialized.
 */

/* Forward declarations for overlay renderers. */
static void draw_lock_screen(ude_desktop *desktop, ude_framebuffer *framebuffer,
                             const ude_theme *theme);
static void draw_overview_overlay(ude_desktop *desktop, ude_framebuffer *framebuffer,
                                  const ude_theme *theme);
static void draw_quick_settings_overlay(ude_desktop *desktop, ude_framebuffer *framebuffer,
                                        const ude_theme *theme);
static void draw_notification_center(ude_desktop *desktop, ude_framebuffer *framebuffer,
                                     const ude_theme *theme);
static void draw_clipboard_history(ude_desktop *desktop, ude_framebuffer *framebuffer,
                                   const ude_theme *theme);
static void draw_search_panel(ude_desktop *desktop, ude_framebuffer *framebuffer,
                              const ude_theme *theme);
static void draw_task_switcher(ude_desktop *desktop, ude_framebuffer *framebuffer,
                               const ude_theme *theme);

static ude_rect notification_popup_rect(const ude_framebuffer *framebuffer)
{
    return ude_rect_make(framebuffer->width - 320,
                         framebuffer->height - UDE_DESKTOP_TASKBAR_HEIGHT - 86, 300, 68);
}

static void draw_notification_popup(ude_desktop *desktop, ude_framebuffer *framebuffer,
                                    const ude_theme *theme)
{
    ude_notification popup;
    uint64_t now = ude_platform_ticks_milliseconds();
    ude_rect card = notification_popup_rect(framebuffer);
    ude_color urgency;

    if (!ude_notifications_popup(&desktop->notifications, now, &popup)) {
        return;
    }
    urgency = popup.urgency >= 2 ? (ude_color){239, 68, 68}
                : popup.urgency == 1 ? (ude_color){245, 158, 11}
                                    : theme->accent;

    ude_fb_blend_rect(framebuffer, ude_rect_make(card.x + 3, card.y + 3, card.width, card.height),
                      (ude_color){0, 0, 0}, 110U);
    ude_fb_fill_rect(framebuffer, card, theme->menu_background);
    ude_fb_draw_outline(framebuffer, card, 1, urgency);
    ude_fb_fill_rect(framebuffer, ude_rect_make(card.x, card.y, 4, card.height), urgency);
    ude_fb_draw_text(framebuffer, card.x + 14, card.y + 10, popup.title, theme->text, 1, card);
    ude_fb_draw_text(framebuffer, card.x + 14, card.y + 28, popup.body, theme->text_muted, 1,
                     card);
    ude_fb_draw_text(framebuffer, card.x + 14, card.y + 48, popup.source,
                     theme->panel_text_muted, 1, card);
    ude_fb_draw_text(framebuffer, card.x + card.width - 74, card.y + 48, "click to open",
                     theme->panel_text_muted, 1, card);
}

static int desktop_launcher_entries(const ude_desktop *desktop,
                                    ude_kde_launcher_entry *out, int capacity)
{
    return ude_kde_launcher_build(desktop->launcher_category, desktop->launcher_query, out,
                                  capacity);
}

static void desktop_launcher_clamp_selection(ude_desktop *desktop)
{
    ude_kde_launcher_entry entries[UDE_KDE_LAUNCHER_MAX_ITEMS];
    int count = desktop_launcher_entries(desktop, entries, UDE_KDE_LAUNCHER_MAX_ITEMS);

    if (count <= 0) {
        desktop->launcher_selected = 0;
        return;
    }
    if (desktop->launcher_selected < 0)
        desktop->launcher_selected = 0;
    if (desktop->launcher_selected >= count)
        desktop->launcher_selected = count - 1;
}

static void desktop_krunner_refresh(ude_desktop *desktop)
{
    if (strlen(desktop->search_query) >= 2) {
        ude_search_run(&desktop->search_results, desktop->working_directory, desktop->search_query,
                       2, 8);
    } else {
        ude_search_init(&desktop->search_results);
    }
    ude_krunner_query(&desktop->krunner, desktop->search_query, &desktop->search_results);
}

static bool desktop_krunner_run(ude_desktop *desktop, const ude_krunner_result *result)
{
    if (result == NULL)
        return false;
    desktop->search_open = false;
    if (result->kind == UDE_KRUNNER_FILE)
        return open_file_from_fileman(desktop, result->path);
    ude_desktop_execute_action(desktop, result->action);
    return true;
}

static void draw_desktop_overlay(void *context, ude_framebuffer *framebuffer)
{
    ude_desktop *desktop = (ude_desktop *)context;
    const ude_theme *theme = desktop->theme;
    ude_rect panel = ude_rect_make(0, framebuffer->height - UDE_DESKTOP_TASKBAR_HEIGHT,
                                   framebuffer->width, UDE_DESKTOP_TASKBAR_HEIGHT);
    ude_window *active = ude_wm_active_window(&desktop->window_manager);

    if (desktop->panel_visible &&
        desktop_needs_redraw(desktop,
                             ude_rect_make(0, 0, framebuffer->width,
                                           UDE_DESKTOP_TOP_PANEL_HEIGHT))) {
        draw_top_panel(desktop, framebuffer);
    }

    /* Bottom panel (MATE-style): Show Desktop, window list, workspace switcher and
     * a small right-side trash button. */
    ude_fb_fill_rect(framebuffer, panel, theme->panel_background);
    ude_fb_draw_hline(framebuffer, 0, panel.y, framebuffer->width,
                      theme->window_border_inactive);

    /* Left-end Show Desktop button, as on the MATE panel. */
    {
        ude_rect show_btn = start_button_rect(desktop);
        bool hovered = point_in_rect(desktop->pointer_x, desktop->pointer_y, show_btn);
        int gx = show_btn.x + 14;
        int gy = show_btn.y + 7;
        ude_fb_fill_rect(framebuffer, show_btn, hovered ? theme->menu_hover : theme->button);
        ude_fb_draw_outline(framebuffer, show_btn, 1, theme->window_border_inactive);
        /* Desktop glyph: monitor with a window rectangle. */
        ude_fb_draw_outline(framebuffer, ude_rect_make(gx, gy, 16, 11), 1, theme->panel_text);
        ude_fb_fill_rect(framebuffer, ude_rect_make(gx + 2, gy + 2, 7, 5), theme->panel_text);
        ude_fb_fill_rect(framebuffer, ude_rect_make(gx + 5, gy + 12, 6, 2), theme->panel_text);
        ude_fb_fill_rect(framebuffer, ude_rect_make(gx + 3, gy + 14, 10, 1), theme->panel_text);
    }

    {
        int win_slot = 0;
        int max_win_x = framebuffer->width - 136;
        for (int idx = 0; idx < UDE_MAX_WINDOWS; idx++) {
            ude_window *win = &desktop->window_manager.windows[idx];
            ude_rect wbtn;
            bool is_focused;
            if (!win->in_use) {
                continue;
            }
            wbtn = taskbar_window_button_rect(desktop, win_slot++);
            if (wbtn.x + wbtn.width > max_win_x) {
                break;
            }
            is_focused = (win == active && win->state != UDE_WINDOW_STATE_MINIMIZED);
            ude_fb_fill_rect(framebuffer, wbtn,
                             is_focused ? theme->button : theme->panel_background);
            ude_fb_draw_outline(framebuffer, wbtn, 1,
                                is_focused ? theme->window_border_inactive
                                           : theme->panel_background);
            if (is_focused) {
                ude_fb_fill_rect(framebuffer,
                                 ude_rect_make(wbtn.x + 1, wbtn.y + wbtn.height - 3,
                                               wbtn.width - 2, 2),
                                 theme->accent);
            }
            ude_fb_draw_text(framebuffer, wbtn.x + 8, wbtn.y + 9, win->title,
                             is_focused ? theme->panel_text : theme->panel_text_muted, 1, wbtn);
        }
    }

    {
        /* MATE workspace switcher: one recessed box holding four mini workspaces. */
        ude_rect first_pill = workspace_pill_rect(desktop, 0);
        ude_rect last_pill = workspace_pill_rect(desktop, 3);
        ude_rect switcher = ude_rect_make(first_pill.x - 3, first_pill.y - 2,
                                          (last_pill.x + last_pill.width) - first_pill.x + 6,
                                          (last_pill.y + last_pill.height) - first_pill.y + 4);
        ude_fb_fill_rect(framebuffer, switcher, theme->button);
        ude_fb_draw_outline(framebuffer, switcher, 1, theme->window_border_inactive);
        for (int ws = 0; ws < 4; ws++) {
            ude_rect ws_pill = workspace_pill_rect(desktop, ws);
            bool is_cur = (ws == desktop->active_workspace);
            ude_fb_fill_rect(framebuffer, ws_pill,
                             is_cur ? theme->window_background : theme->panel_background);
            ude_fb_draw_outline(framebuffer, ws_pill, 1,
                                is_cur ? theme->accent : theme->window_border_inactive);
            /* Miniature title bar + window so each cell reads as a workspace. */
            ude_fb_fill_rect(framebuffer,
                             ude_rect_make(ws_pill.x + 2, ws_pill.y + 2, ws_pill.width - 4, 2),
                             is_cur ? theme->accent : theme->panel_text_muted);
            ude_fb_fill_rect(framebuffer,
                             ude_rect_make(ws_pill.x + 2, ws_pill.y + 6,
                                           (ws_pill.width - 4) / 2, 2),
                             theme->panel_text_muted);
        }
        {
            ude_rect trash = trash_button_rect(desktop);
            bool hovered = point_in_rect(desktop->pointer_x, desktop->pointer_y, trash);
            ude_fb_fill_rect(framebuffer, trash, hovered ? theme->menu_hover : theme->button);
            ude_fb_draw_outline(framebuffer, trash, 1, theme->window_border_inactive);
            /* Trash can glyph: lid, body and two ribs. */
            ude_fb_fill_rect(framebuffer, ude_rect_make(trash.x + 7, trash.y + 4, 12, 2),
                             theme->panel_text);
            ude_fb_fill_rect(framebuffer, ude_rect_make(trash.x + 10, trash.y + 2, 6, 2),
                             theme->panel_text);
            ude_fb_draw_outline(framebuffer, ude_rect_make(trash.x + 8, trash.y + 7, 10, 11), 1,
                                theme->panel_text);
            ude_fb_fill_rect(framebuffer, ude_rect_make(trash.x + 11, trash.y + 9, 1, 7),
                             theme->panel_text);
            ude_fb_fill_rect(framebuffer, ude_rect_make(trash.x + 14, trash.y + 9, 1, 7),
                             theme->panel_text);
        }
    }

    if (desktop->open_menu_index >= 0 && desktop->open_menu_index < UDE_TOP_MENU_COUNT) {
        int menu_index = desktop->open_menu_index;
        ude_rect drop = menu_dropdown_rect(menu_index);

        ude_fb_fill_rect(framebuffer, drop, theme->menu_background);
        ude_fb_draw_outline(framebuffer, drop, 1, theme->window_border);
        for (int item = 0; item < top_menu_item_count(menu_index); item++) {
            ude_rect irect = menu_item_rect(menu_index, item);
            const char *label;
            if (menu_index == 0) {
                label = (catalog != NULL) ? catalog[item].name : "";
            } else if (menu_index == 1) {
                label = places_menu_items[item].label;
            } else {
                label = system_menu_items[item].label;
            }
            if (point_in_rect(desktop->pointer_x, desktop->pointer_y, irect)) {
                ude_fb_fill_rect(framebuffer, irect, theme->menu_hover);
            }
            ude_fb_draw_text(framebuffer, irect.x + 8, irect.y + 7, label, theme->text, 1,
                             irect);
        }
    }

    if (desktop->start_menu_open) {
        ude_rect menu = start_menu_rect(desktop);
        ude_rect header = ude_rect_make(menu.x + 1, menu.y + 1, menu.width - 2, 30);
        ude_rect shadow = ude_rect_make(menu.x + 4, menu.y + 4, menu.width, menu.height);
        ude_rect sidebar = ude_rect_make(menu.x + 1, menu.y + 32, UDE_KICKOFF_SIDEBAR_WIDTH,
                                         menu.height - 34);
        ude_rect search = launcher_search_rect(desktop);
        ude_kde_launcher_entry entries[UDE_KDE_LAUNCHER_MAX_ITEMS];
        int entry_count = desktop_launcher_entries(desktop, entries, UDE_KDE_LAUNCHER_MAX_ITEMS);
        int category_count = ude_kde_category_count();
        char query_disp[72];

        ude_fb_blend_rect(framebuffer, shadow, (ude_color){0, 0, 0}, 110U);
        ude_fb_fill_rect(framebuffer, menu, theme->menu_background);
        ude_fb_draw_outline(framebuffer, menu, 1, theme->accent);
        ude_fb_fill_rect(framebuffer, header, theme->title_background);
        ude_fb_draw_text(framebuffer, header.x + 10, header.y + 11,
                         "ReUnix Kickoff", theme->title_text, 1, header);
        {
            int style_width = ude_font_text_width("KDE-style UDE", 1);
            ude_fb_draw_text(framebuffer, header.x + header.width - style_width - 10,
                             header.y + 11, "KDE-style UDE", theme->panel_text_muted, 1, header);
        }

        ude_fb_fill_rect(framebuffer, sidebar, theme->panel_background);
        ude_fb_draw_vline(framebuffer, sidebar.x + sidebar.width, sidebar.y, sidebar.height,
                          theme->window_border_inactive);
        for (int index = 0; index < category_count; index++) {
            const ude_kde_category *category = ude_kde_category_at(index);
            ude_rect row = launcher_category_rect(desktop, index);
            bool selected = index == desktop->launcher_category;
            bool hovered = point_in_rect(desktop->pointer_x, desktop->pointer_y, row);

            ude_fb_fill_rect(framebuffer, row,
                             selected ? theme->accent
                                      : (hovered ? theme->menu_hover : theme->panel_background));
            if (selected) {
                ude_fb_fill_rect(framebuffer, ude_rect_make(row.x, row.y, 3, row.height),
                                 theme->accent_text);
            }
            ude_fb_draw_text(framebuffer, row.x + 10, row.y + 9, category->label,
                             selected ? theme->accent_text : theme->panel_text, 1, row);
        }

        ude_fb_fill_rect(framebuffer, search, theme->field);
        ude_fb_draw_outline(framebuffer, search, 1,
                            desktop->launcher_query[0] != '\0' ? theme->accent
                                                               : theme->window_border_inactive);
        snprintf(query_disp, sizeof(query_disp), "%s%s",
                 desktop->launcher_query[0] != '\0' ? desktop->launcher_query : "Search...",
                 desktop->launcher_query[0] != '\0' ? "_" : "");
        ude_fb_draw_text(framebuffer, search.x + 8, search.y + 8, query_disp,
                         desktop->launcher_query[0] != '\0' ? theme->field_text
                                                             : theme->text_muted,
                         1, search);

        for (int index = 0; index < entry_count && index < UDE_KICKOFF_VISIBLE_ITEMS; index++) {
            ude_rect row = launcher_item_rect(desktop, index);
            ude_rect icon_area = ude_rect_make(row.x + 6, row.y + 5, 20, 20);
            bool selected = index == desktop->launcher_selected;
            bool hovered = point_in_rect(desktop->pointer_x, desktop->pointer_y, row);
            const char *name = entries[index].name;
            const char *category = entries[index].category;

            ude_fb_fill_rect(framebuffer, row,
                             selected ? theme->menu_hover
                                      : (hovered ? theme->button : theme->menu_background));
            if (selected)
                ude_fb_draw_outline(framebuffer, row, 1, theme->accent);
            ude_icon_draw(framebuffer, desktop_action_icon(entries[index].action), icon_area,
                          selected ? theme->accent_text : theme->accent, theme->title_text);
            ude_fb_draw_text(framebuffer, row.x + 34, row.y + 6, name,
                             selected ? theme->title_text : theme->text, 1, row);
            {
                int name_width = ude_font_text_width(name, 1);
                const char *origin = entries[index].origin != NULL ? entries[index].origin
                                                                   : "MODERN";
                int origin_width = ude_font_text_width(origin, 1);
                ude_fb_draw_text(framebuffer, row.x + 40 + name_width, row.y + 6, category,
                                 theme->text_muted, 1, row);
                ude_fb_draw_text(framebuffer, row.x + row.width - origin_width - 6, row.y + 6,
                                 origin, theme->text_muted, 1, row);
            }
        }
        if (entry_count == 0) {
            ude_fb_draw_text(framebuffer, launcher_item_rect(desktop, 0).x + 4,
                             launcher_item_rect(desktop, 0).y + 8,
                             "No applications match", theme->text_muted, 1, menu);
        }

        for (int index = 0; index < UDE_KDE_LEAVE_COUNT; index++) {
            ude_rect button = launcher_leave_rect(desktop, index);
            bool hovered = point_in_rect(desktop->pointer_x, desktop->pointer_y, button);
            const char *label = ude_kde_leave_label(index);
            int label_width = ude_font_text_width(label, 1);

            ude_fb_fill_rect(framebuffer, button, hovered ? theme->accent : theme->button);
            ude_fb_draw_outline(framebuffer, button, 1,
                                hovered ? theme->accent : theme->window_border_inactive);
            ude_fb_draw_text(framebuffer, button.x + (button.width - label_width) / 2,
                             button.y + 10, label,
                             hovered ? theme->accent_text : theme->panel_text, 1, button);
        }
    }

    if (desktop->drag_snap_preview != 0) {
        ude_rect wa = desktop->window_manager.work_area;
        ude_rect preview = wa;
        if (desktop->drag_snap_preview == 1) {
            preview = ude_rect_make(wa.x + 4, wa.y + 4, wa.width / 2 - 6, wa.height - 8);
        } else if (desktop->drag_snap_preview == 2) {
            preview = ude_rect_make(wa.x + wa.width / 2 + 2, wa.y + 4,
                                    wa.width - wa.width / 2 - 6, wa.height - 8);
        } else {
            preview = ude_rect_make(wa.x + 4, wa.y + 4, wa.width - 8, wa.height - 8);
        }
        ude_fb_blend_rect(framebuffer, preview, theme->accent, 56U);
        ude_fb_draw_outline(framebuffer, preview, 2, theme->accent);
    }

    if (desktop->context_menu_open) {
        ude_rect box = context_menu_rect(desktop);
        ude_rect shadow = ude_rect_make(box.x + 3, box.y + 3, box.width, box.height);
        int icon_idx = desktop->context_menu_icon_index;
        int count = (icon_idx >= 0 && icon_idx < desktop->icon_count)
                        ? UDE_ICON_CONTEXT_MENU_COUNT
                        : UDE_CONTEXT_MENU_COUNT;
        ude_fb_fill_rect(framebuffer, shadow, (ude_color){8, 12, 22});
        ude_fb_fill_rect(framebuffer, box, theme->menu_background);
        ude_fb_draw_outline(framebuffer, box, 1, theme->window_border_inactive);
        ude_fb_fill_rect(framebuffer, ude_rect_make(box.x + 1, box.y + 1, box.width - 2, 2),
                         theme->accent);
        for (int item = 0; item < count; item++) {
            ude_rect irect = context_menu_item_rect(desktop, item);
            char label_buf[48];
            const char *label = NULL;
            if (icon_idx >= 0 && icon_idx < desktop->icon_count) {
                if (item == 0) {
                    snprintf(label_buf, sizeof(label_buf), "Open %s",
                             desktop->icons[icon_idx].label);
                    label = label_buf;
                } else if (item == 1) {
                    label = "Hide Icons";
                } else if (item == 2) {
                    label = "Toggle Theme";
                } else {
                    label = "Settings";
                }
            } else {
                label = ude_context_menu_items[item].label;
            }
            if (point_in_rect(desktop->pointer_x, desktop->pointer_y, irect)) {
                ude_fb_fill_rect(framebuffer, irect, theme->menu_hover);
            }
            ude_fb_draw_text(framebuffer, irect.x + 8, irect.y + 6,
                             label, theme->text, 1, irect);
        }
    }

    if (desktop->taskbar_menu_open) {
        ude_window *t_win = find_window_by_id(&desktop->window_manager, desktop->taskbar_menu_window_id);
        if (t_win == NULL) {
            desktop->taskbar_menu_open = false;
        } else {
            ude_rect box = taskbar_menu_rect(desktop);
            ude_rect shadow = ude_rect_make(box.x + 2, box.y + 2, box.width, box.height);
            const char *labels[UDE_TASKBAR_MENU_COUNT];
            labels[0] = (t_win->state == UDE_WINDOW_STATE_MINIMIZED) ? "Restore" : "Minimize";
            labels[1] = (t_win->state == UDE_WINDOW_STATE_MAXIMIZED) ? "Restore Size" : "Maximize";
            labels[2] = "Close";

            ude_fb_fill_rect(framebuffer, shadow, (ude_color){8, 12, 22});
            ude_fb_fill_rect(framebuffer, box, theme->menu_background);
            ude_fb_draw_outline(framebuffer, box, 1, theme->window_border);
            for (int item = 0; item < UDE_TASKBAR_MENU_COUNT; item++) {
                ude_rect irect = taskbar_menu_item_rect(desktop, item);
                if (point_in_rect(desktop->pointer_x, desktop->pointer_y, irect)) {
                    ude_fb_fill_rect(framebuffer, irect, theme->menu_hover);
                }
                ude_fb_draw_text(framebuffer, irect.x + 8, irect.y + 6,
                                 labels[item], theme->text, 1, irect);
            }
        }
    }

    if (desktop->login_active) {
        blur_framebuffer(framebuffer);
        draw_login_overlay(desktop, framebuffer, theme);
    }

    if (desktop->lock_active) {
        blur_framebuffer(framebuffer);
        draw_lock_screen(desktop, framebuffer, theme);
    }

    if (desktop->overview_open) {
        draw_overview_overlay(desktop, framebuffer, theme);
    }

    if (desktop->quick_settings_open) {
        draw_quick_settings_overlay(desktop, framebuffer, theme);
    }

    if (desktop->switcher_open) {
        draw_task_switcher(desktop, framebuffer, theme);
    }

    if (desktop->notification_center_open) {
        draw_notification_center(desktop, framebuffer, theme);
    }

    if (desktop->clipboard_open) {
        draw_clipboard_history(desktop, framebuffer, theme);
    }

    if (desktop->search_open) {
        draw_search_panel(desktop, framebuffer, theme);
    }

    if (desktop->switcher_open) {
        draw_task_switcher(desktop, framebuffer, theme);
    }

    draw_notification_popup(desktop, framebuffer, theme);

    if (!desktop->skip_software_cursor) {
        draw_software_cursor(framebuffer, desktop->pointer_x, desktop->pointer_y,
                             (ude_cursor_shape)desktop->pointer_shape);
    }

    /* Bottom panel edge highlight (MATE panel bevel). */
    ude_fb_draw_hline(framebuffer, 0, framebuffer->height - 1, framebuffer->width,
                      theme->window_border_inactive);
}

static void draw_devices_window(ude_window *window, ude_framebuffer *framebuffer, ude_rect content_area, void *context)
{
    ude_desktop *desktop = (ude_desktop *)context;
    const ude_theme *theme = desktop->theme;
    ude_device_registry *registry = &desktop->devices;
    int count = ude_devices_count(registry);

    (void)window;

    /* Window chrome (same for every window). */
    ude_fb_fill_rect(framebuffer, content_area, theme->window_background);
    ude_fb_draw_text(framebuffer, content_area.x + 16, content_area.y + 14,
                     "Removable Devices & Mounted Volumes", theme->text, 1, content_area);

    /*
     * Render the device list with Nuklear (if the Nuklear context is
     * available). Each device is a label in a scrollable list.
     * Nuklear is only available in the host build (UDE_NUKLEAR_AVAILABLE).
     */
#if defined(UDE_NUKLEAR_AVAILABLE)
    if (desktop->nk.ctx != NULL && count > 0) {
        ude_rect list_area = ude_rect_make(content_area.x + 16, content_area.y + 40,
                                           content_area.width - 32,
                                           content_area.height - 56);

        ude_nuklear_begin_panel(&desktop->nk, "Devices", list_area);

        for (int i = 0; i < count && i < 20; i++) {
            const ude_device *dev = ude_devices_get(registry, i);
            char label[320];
            snprintf(label, sizeof(label), "%s [%s]", dev->name, dev->path);
            ude_nuklear_label(&desktop->nk, label);
        }

        ude_nuklear_end_panel(&desktop->nk);

        ude_nuklear_render(&desktop->nk, list_area);
    }
#endif
    if (count == 0) {
        ude_fb_draw_text(framebuffer, content_area.x + 16, content_area.y + 40,
                         "No removable devices found.", theme->text_muted, 1, content_area);
    }
}

static bool handle_devices_event(ude_window *window, const ude_event *event, void *context)
{
    ude_desktop *desktop = (ude_desktop *)context;

    (void)window;
    (void)desktop; /* Used only when UDE_NUKLEAR_AVAILABLE is defined (host build). */

    /*
     * Route events to Nuklear for the devices window. Only mouse and keyboard
     * events are routed; the devices window doesn't have interactive widgets
     * yet, so this is a placeholder for future expansion.
     *
     * Nuklear is only available in the host build (UDE_NUKLEAR_AVAILABLE).
     */
#if defined(UDE_NUKLEAR_AVAILABLE)
    if (desktop->nk.ctx != NULL &&
        (event->type == UDE_EVENT_MOUSE_MOVE ||
         event->type == UDE_EVENT_MOUSE_DOWN ||
         event->type == UDE_EVENT_MOUSE_UP ||
         event->type == UDE_EVENT_MOUSE_WHEEL ||
         event->type == UDE_EVENT_KEY_DOWN ||
         event->type == UDE_EVENT_KEY_UP)) {
        ude_nuklear_push_event(&desktop->nk, event);
    }
#endif
    (void)event;
    return false;
}

static ude_rect lock_card_rect(const ude_framebuffer *framebuffer)
{
    return ude_rect_make((framebuffer->width - 340) / 2, (framebuffer->height - 220) / 2, 340,
                         220);
}

static ude_rect lock_field_rect(ude_rect card)
{
    return ude_rect_make(card.x + 24, card.y + 86, card.width - 48, 28);
}

static ude_rect lock_unlock_rect(ude_rect card)
{
    return ude_rect_make(card.x + (card.width - 160) / 2, card.y + 132, 160, 32);
}

static void draw_lock_screen(ude_desktop *desktop, ude_framebuffer *framebuffer,
                             const ude_theme *theme)
{
    ude_rect card = lock_card_rect(framebuffer);
    ude_rect title = ude_rect_make(card.x + 1, card.y + 1, card.width - 2, 28);
    ude_rect field = lock_field_rect(card);
    ude_rect unlock = lock_unlock_rect(card);
    char masked[32];
    char account_line[64];
    size_t length = strlen(desktop->lock_password);

    if (length >= sizeof(masked)) {
        length = sizeof(masked) - 1;
    }
    memset(masked, '*', length);
    masked[length] = '\0';

    ude_fb_blend_rect(framebuffer,
                     ude_rect_make(card.x + 4, card.y + 4, card.width, card.height),
                     (ude_color){0, 0, 0}, 120U);
    ude_fb_fill_rect(framebuffer, card, theme->window_background);
    ude_fb_draw_outline(framebuffer, card, 2, theme->accent);
    ude_fb_fill_rect(framebuffer, title, theme->title_background);
    ude_fb_draw_text(framebuffer, title.x + 11, title.y + 8,
                     "Lock Screen - ReUnix", title_ink(theme, theme->title_background), 1,
                     title);

    snprintf(account_line, sizeof(account_line), "Locked user: %s", desktop->active_username);
    ude_fb_draw_text(framebuffer, card.x + 24, card.y + 42, account_line, theme->text, 1, card);
    ude_fb_draw_text(framebuffer, card.x + 24, card.y + 58,
                     "Applications stay open; input is blocked.", theme->text_muted, 1, card);

    ude_fb_draw_text(framebuffer, field.x, field.y - 14, "Account password:", theme->text, 1,
                     card);
    ude_fb_fill_rect(framebuffer, field, theme->field);
    ude_fb_draw_outline(framebuffer, field, 1, theme->accent);
    ude_fb_draw_text(framebuffer, field.x + 8, field.y + 9, masked, theme->field_text, 1,
                     field);

    ude_fb_fill_rect(framebuffer, unlock, theme->accent);
    ude_fb_draw_text(framebuffer, unlock.x + 52, unlock.y + 12, "Unlock",
                     theme->accent_text, 1, unlock);

    if (desktop->lock_error[0] != '\0') {
        ude_fb_draw_text(framebuffer, card.x + 24, card.y + 180, desktop->lock_error,
                         (ude_color){0xef, 0x44, 0x44}, 1, card);
    } else {
        ude_fb_draw_text(framebuffer, card.x + 24, card.y + 180,
                         "Authenticated via /etc/passwd and /etc/shadow", theme->text_muted, 1,
                         card);
    }
}

static void draw_overview_overlay(ude_desktop *desktop, ude_framebuffer *framebuffer,
                                   const ude_theme *theme)
{
    ude_rect panel = ude_rect_make(0, UDE_DESKTOP_TOP_PANEL_HEIGHT,
                                   framebuffer->width, framebuffer->height - UDE_DESKTOP_TOP_PANEL_HEIGHT
                                   - UDE_DESKTOP_TASKBAR_HEIGHT);
    int win_count = 0;

    ude_fb_fill_rect(framebuffer, panel, theme->menu_background);
    ude_fb_draw_text(framebuffer, panel.x + 16, panel.y + 16, "Overview",
                     theme->text, 1, panel);

    for (int idx = 0; idx < UDE_MAX_WINDOWS; idx++) {
        ude_window *win = &desktop->window_manager.windows[idx];
        if (!win->in_use || win->state == UDE_WINDOW_STATE_MINIMIZED) {
            continue;
        }
        ude_rect thumb = ude_rect_make(panel.x + 16 + win_count * 160, panel.y + 50, 150, 100);
        ude_fb_fill_rect(framebuffer, thumb, theme->window_background);
        ude_fb_draw_outline(framebuffer, thumb, 1, theme->window_border);
        ude_fb_draw_text(framebuffer, thumb.x + 8, thumb.y + 8, win->title,
                         theme->text, 1, thumb);
        win_count++;
    }
    if (win_count == 0) {
        ude_fb_draw_text(framebuffer, panel.x + 16, panel.y + 50,
                         "No open windows", theme->text_muted, 1, panel);
    }
}

static ude_rect quick_settings_panel_rect(const ude_framebuffer *framebuffer)
{
    return ude_rect_make(framebuffer->width - 280, UDE_DESKTOP_TOP_PANEL_HEIGHT, 280,
                         framebuffer->height - UDE_DESKTOP_TOP_PANEL_HEIGHT -
                             UDE_DESKTOP_TASKBAR_HEIGHT);
}

static ude_rect quick_settings_row_rect(ude_rect panel, int index)
{
    return ude_rect_make(panel.x + 12, panel.y + 40 + index * 32, panel.width - 24, 28);
}

static void draw_quick_settings_overlay(ude_desktop *desktop, ude_framebuffer *framebuffer,
                                        const ude_theme *theme)
{
    ude_rect panel = quick_settings_panel_rect(framebuffer);
    char theme_label[48];

    ude_fb_fill_rect(framebuffer, panel, theme->menu_background);
    ude_fb_draw_outline(framebuffer, panel, 1, theme->window_border);
    ude_fb_draw_text(framebuffer, panel.x + 14, panel.y + 12, "Quick Settings",
                     theme->text, 1, panel);

    draw_settings_toggle(framebuffer, quick_settings_row_rect(panel, 0), theme,
                         "High Contrast",
                         desktop->theme == ude_theme_by_name("High Contrast"));
    draw_settings_toggle(framebuffer, quick_settings_row_rect(panel, 1), theme,
                         "Reduce Motion", desktop->reduce_motion);
    draw_settings_toggle(framebuffer, quick_settings_row_rect(panel, 2), theme,
                         "Night Light", desktop->night_light);

    snprintf(theme_label, sizeof(theme_label), "Theme: %s",
             desktop->theme != NULL ? desktop->theme->name : "Midnight");
    draw_settings_button(framebuffer, quick_settings_row_rect(panel, 3), theme, theme_label,
                         false);

    snprintf(theme_label, sizeof(theme_label), "Widgets: %d enabled",
             ude_widgets_enabled_count(&desktop->widgets));
    draw_settings_button(framebuffer, quick_settings_row_rect(panel, 4), theme, theme_label,
                         false);
    draw_settings_button(framebuffer, quick_settings_row_rect(panel, 5), theme,
                         "System Settings", false);
    draw_settings_button(framebuffer, quick_settings_row_rect(panel, 6), theme, "Close", false);

    ude_fb_draw_text(framebuffer, panel.x + 12, panel.y + panel.height - 24,
                     "Shortcuts: Alt+Tab, Ctrl+Alt+Space", theme->text_muted, 1, panel);
}

static ude_rect notification_panel_rect(const ude_framebuffer *framebuffer)
{
    return ude_rect_make(framebuffer->width - 320, UDE_DESKTOP_TOP_PANEL_HEIGHT, 320,
                         framebuffer->height - UDE_DESKTOP_TOP_PANEL_HEIGHT -
                             UDE_DESKTOP_TASKBAR_HEIGHT);
}

static ude_rect notification_control_rect(ude_rect panel, int index)
{
    return ude_rect_make(panel.x + 12 + index * 100, panel.y + 36, 92, 24);
}

static ude_rect notification_item_rect(ude_rect panel, int index)
{
    return ude_rect_make(panel.x + 12, panel.y + 68 + index * 46, panel.width - 24, 42);
}

static void draw_notification_center(ude_desktop *desktop, ude_framebuffer *framebuffer,
                                     const ude_theme *theme)
{
    ude_rect panel = notification_panel_rect(framebuffer);
    ude_rect header = ude_rect_make(panel.x + 1, panel.y + 1, panel.width - 2, 28);
    char label[64];

    ude_fb_fill_rect(framebuffer, panel, theme->menu_background);
    ude_fb_draw_outline(framebuffer, panel, 1, theme->window_border);
    ude_fb_fill_rect(framebuffer, header, theme->title_background);
    ude_fb_draw_text(framebuffer, header.x + 10, header.y + 8, "Notifications",
                     title_ink(theme, theme->title_background), 1, header);

    snprintf(label, sizeof(label), "%d unread", desktop->notifications.unread_count);
    ude_fb_draw_text(framebuffer, panel.x + 12, panel.y + 22, label, theme->text_muted, 1,
                     panel);

    draw_settings_button(framebuffer, notification_control_rect(panel, 0), theme,
                         "Mark Read", false);
    draw_settings_button(framebuffer, notification_control_rect(panel, 1), theme,
                         "Clear All", false);
    draw_settings_button(framebuffer, notification_control_rect(panel, 2), theme,
                         desktop->notifications.do_not_disturb ? "DND: On" : "DND: Off",
                         desktop->notifications.do_not_disturb);

    if (desktop->notifications.count == 0) {
        ude_fb_draw_text(framebuffer, panel.x + 12, panel.y + 76, "No notifications",
                         theme->text_muted, 1, panel);
        return;
    }

    for (int row = 0; row < desktop->notifications.count && row < 8; row++) {
        const ude_notification *item =
            &desktop->notifications.items[desktop->notifications.count - 1 - row];
        ude_rect card = notification_item_rect(panel, row);
        ude_rect dot = ude_rect_make(card.x + 8, card.y + 8, 8, 8);
        ude_color urgency = item->urgency >= 2 ? (ude_color){239, 68, 68}
                             : item->urgency == 1 ? (ude_color){245, 158, 11}
                                                 : theme->accent;

        ude_fb_fill_rect(framebuffer, card, item->read ? theme->button : theme->title_background);
        ude_fb_draw_outline(framebuffer, card, 1, urgency);
        ude_fb_fill_rect(framebuffer, dot, urgency);
        ude_fb_draw_text(framebuffer, card.x + 24, card.y + 8, item->title, theme->text, 1,
                         card);
        ude_fb_draw_text(framebuffer, card.x + 24, card.y + 24, item->body,
                         theme->text_muted, 1, card);
    }
}

static ude_rect clipboard_panel_rect(const ude_framebuffer *framebuffer)
{
    return ude_rect_make(framebuffer->width - 340, UDE_DESKTOP_TOP_PANEL_HEIGHT, 340,
                         framebuffer->height - UDE_DESKTOP_TOP_PANEL_HEIGHT -
                             UDE_DESKTOP_TASKBAR_HEIGHT);
}

static ude_rect clipboard_item_rect(ude_rect panel, int index)
{
    return ude_rect_make(panel.x + 12, panel.y + 40 + index * 26, panel.width - 24, 22);
}

static void draw_clipboard_history(ude_desktop *desktop, ude_framebuffer *framebuffer,
                                   const ude_theme *theme)
{
    ude_rect panel = clipboard_panel_rect(framebuffer);
    ude_rect header = ude_rect_make(panel.x + 1, panel.y + 1, panel.width - 2, 28);
    int count = ude_clipboard_history_count();

    (void)desktop;
    ude_fb_fill_rect(framebuffer, panel, theme->menu_background);
    ude_fb_draw_outline(framebuffer, panel, 1, theme->window_border);
    ude_fb_fill_rect(framebuffer, header, theme->title_background);
    ude_fb_draw_text(framebuffer, header.x + 10, header.y + 8, "Clipboard History",
                     title_ink(theme, theme->title_background), 1, header);

    if (count == 0) {
        ude_fb_draw_text(framebuffer, panel.x + 14, panel.y + 44, "Clipboard is empty",
                         theme->text_muted, 1, panel);
        return;
    }

    for (int i = 0; i < count && i < 14; i++) {
        const char *text = ude_clipboard_history_get(i);
        ude_rect row = clipboard_item_rect(panel, i);
        char label[128];

        snprintf(label, sizeof(label), "%d: %.80s", i + 1, text);
        ude_fb_fill_rect(framebuffer, row, theme->button);
        ude_fb_draw_outline(framebuffer, row, 1, theme->window_border_inactive);
        ude_fb_draw_text(framebuffer, row.x + 6, row.y + 7, label, theme->text, 1, row);
    }
    ude_fb_draw_text(framebuffer, panel.x + 12, panel.y + panel.height - 20,
                     "Click an entry to copy it again", theme->text_muted, 1, panel);
}

static ude_rect search_panel_rect(const ude_framebuffer *framebuffer)
{
    int width = framebuffer->width - 40;
    int height = framebuffer->height - UDE_DESKTOP_TOP_PANEL_HEIGHT -
                 UDE_DESKTOP_TASKBAR_HEIGHT - 24;
    int max_height = 360;

    if (width > 560)
        width = 560;
    if (width < 280)
        width = framebuffer->width;
    if (height > max_height)
        height = max_height;
    if (height < 180)
        height = 180;
    return ude_rect_make((framebuffer->width - width) / 2,
                         UDE_DESKTOP_TOP_PANEL_HEIGHT + 12, width, height);
}

static ude_rect search_result_rect(const ude_framebuffer *framebuffer, int index)
{
    ude_rect panel = search_panel_rect(framebuffer);
    return ude_rect_make(panel.x + 12, panel.y + 70 + index * 30, panel.width - 24, 27);
}

static void draw_search_panel(ude_desktop *desktop, ude_framebuffer *framebuffer,
                              const ude_theme *theme)
{
    ude_rect panel = search_panel_rect(framebuffer);
    ude_rect close_btn = ude_rect_make(panel.x + panel.width - 62, panel.y + 8, 52, 22);
    ude_rect query_box = ude_rect_make(panel.x + 12, panel.y + 36, panel.width - 24, 28);
    char query_disp[72];
    int max_rows = (panel.height - 70 - 24) / 30;
    int row_count = desktop->krunner.count < max_rows ? desktop->krunner.count : max_rows;

    ude_fb_fill_rect(framebuffer,
                     ude_rect_make(panel.x + 3, panel.y + 3, panel.width, panel.height),
                     (ude_color){8, 12, 22});
    ude_fb_fill_rect(framebuffer, panel, theme->menu_background);
    ude_fb_draw_outline(framebuffer, panel, 1, theme->accent);
    ude_fb_fill_rect(framebuffer, ude_rect_make(panel.x + 1, panel.y + 1, panel.width - 2, 2),
                     theme->accent);
    ude_fb_draw_text(framebuffer, panel.x + 16, panel.y + 12,
                     "Global Search (Apps & Files)", theme->text, 1, panel);

    ude_fb_fill_rect(framebuffer, close_btn, theme->button);
    ude_fb_draw_outline(framebuffer, close_btn, 1, theme->window_border_inactive);
    ude_fb_draw_text(framebuffer, close_btn.x + 10, close_btn.y + 6, "Close", theme->text, 1,
                     close_btn);

    ude_fb_fill_rect(framebuffer, query_box, theme->field);
    ude_fb_draw_outline(framebuffer, query_box, 1, theme->accent);
    snprintf(query_disp, sizeof(query_disp), "%s_", desktop->search_query);
    ude_fb_draw_text(framebuffer, query_box.x + 8, query_box.y + 9, query_disp, theme->field_text,
                     1, query_box);

    for (int index = 0; index < row_count; index++) {
        const ude_krunner_result *result = &desktop->krunner.results[index];
        ude_rect row = search_result_rect(framebuffer, index);
        bool selected = index == desktop->krunner.selected;
        bool hovered = point_in_rect(desktop->pointer_x, desktop->pointer_y, row);
        char tag[24];

        ude_fb_fill_rect(framebuffer, row,
                         selected ? theme->menu_hover
                                  : (hovered ? theme->button : theme->menu_background));
        if (selected)
            ude_fb_draw_outline(framebuffer, row, 1, theme->accent);
        snprintf(tag, sizeof(tag), "[%s]", ude_krunner_kind_label(result->kind));
        ude_fb_draw_text(framebuffer, row.x + 8, row.y + 9, tag, theme->accent, 1, row);
        ude_fb_draw_text(framebuffer, row.x + 58, row.y + 9, result->title,
                         selected ? theme->title_text : theme->text, 1, row);
        {
            int title_width = ude_font_text_width(result->title, 1);
            ude_fb_draw_text(framebuffer, row.x + 68 + title_width, row.y + 9, result->subtitle,
                             theme->text_muted, 1, row);
        }
    }

    if (desktop->krunner.count == 0) {
        ude_fb_draw_text(framebuffer, panel.x + 16, panel.y + 78,
                         desktop->search_query[0] == '\0'
                             ? "Type to search applications, actions and files (>=2 chars for files)"
                             : "No matching applications, actions or files",
                         theme->text_muted, 1, panel);
    }
    ude_fb_draw_text(framebuffer, panel.x + 14, panel.y + panel.height - 16,
                     "Enter: run   Up/Down: select   Esc: close   Alt+Space: KRunner",
                     theme->text_muted, 1, panel);
}

static void draw_task_switcher(ude_desktop *desktop, ude_framebuffer *framebuffer,
                               const ude_theme *theme)
{
    ude_rect panel = ude_rect_make(framebuffer->width / 2 - 200, framebuffer->height / 2 - 100,
                                   400, 200);
    int count = desktop->switcher_count;
    int visible_rows = 6;
    int first = 0;

    ude_fb_fill_rect(framebuffer, panel, theme->menu_background);
    ude_fb_draw_outline(framebuffer, panel, 1, theme->window_border);
    ude_fb_draw_text(framebuffer, panel.x + 16, panel.y + 14, "Task Switcher",
                     theme->text, 1, panel);

    if (count == 0) {
        ude_fb_draw_text(framebuffer, panel.x + 16, panel.y + 40,
                         "Press Alt+Tab to cycle windows", theme->text_muted, 1, panel);
        return;
    }

    if (desktop->switcher_index >= visible_rows) {
        first = desktop->switcher_index - visible_rows + 1;
    }
    for (int row = 0; row < count && row < visible_rows; row++) {
        int index = first + row;
        ude_window *window = find_window_by_id(&desktop->window_manager,
                                               desktop->switcher_window_ids[index]);
        ude_rect item = ude_rect_make(panel.x + 12, panel.y + 36 + row * 24,
                                     panel.width - 24, 22);
        bool selected = index == desktop->switcher_index;
        char workspace_tag[16];

        ude_fb_fill_rect(framebuffer, item, selected ? theme->accent : theme->button);
        ude_fb_draw_outline(framebuffer, item, 1,
                            selected ? theme->accent : theme->window_border_inactive);
        ude_fb_draw_text(framebuffer, item.x + 8, item.y + 7,
                         window != NULL ? window->title : "Window",
                         selected ? theme->accent_text : theme->text, 1, item);
        snprintf(workspace_tag, sizeof(workspace_tag), "WS%d",
                 window != NULL ? window->workspace + 1 : 1);
        ude_fb_draw_text(framebuffer, item.x + item.width - 34, item.y + 7, workspace_tag,
                         selected ? theme->accent_text : theme->text_muted, 1, item);
    }
    ude_fb_draw_text(framebuffer, panel.x + 16, panel.y + panel.height - 18,
                     "Tab: cycle   Enter: focus   Esc: close", theme->text_muted, 1, panel);
}

static void add_desktop_icon(ude_desktop *desktop, const char *label, const char *badge_glyph,
                 ude_color badge_color, ude_desktop_action action)
{
    int idx = desktop->icon_count;
    int col = idx / 5;
    int row = idx % 5;
    ude_desktop_icon *icon;

    if (idx >= UDE_DESKTOP_MAX_ICONS) {
        return;
    }
    icon = &desktop->icons[idx];
    memset(icon, 0, sizeof(*icon));
    snprintf(icon->label, sizeof(icon->label), "%s", label);
    icon->bounds = ude_rect_make(18 + col * 84, UDE_DESKTOP_TOP_PANEL_HEIGHT + 16 + row * 78, 72, 68);
    icon->action = action;
    icon->badge_color = badge_color;
    icon->badge_glyph = badge_glyph;
    desktop->icon_count++;
}

void ude_desktop_init(ude_desktop *desktop, ude_framebuffer *framebuffer, const char *working_directory)
{
    ude_rect work_area;

    if (desktop == NULL || framebuffer == NULL) {
        return;
    }

    memset(desktop, 0, sizeof(*desktop));
    desktop->framebuffer = framebuffer;
    desktop->theme = ude_theme_light();
    desktop->dragging_icon_index = -1;
    desktop->dragging_widget_index = -1;
    desktop->panel_visible = true;
    desktop->dock_visible = true;
    snprintf(desktop->desktop_note, sizeof(desktop->desktop_note),
             "Welcome to ReUnix.\nRight-click the desktop for options.");
    ude_editor_set_settings(&desktop->settings);
    desktop->wallpaper_index = ude_settings_get_int(&desktop->settings, "wallpaper", 0);
    if (desktop->wallpaper_index < 0 || desktop->wallpaper_index >= UDE_WALLPAPER_COUNT) {
        desktop->wallpaper_index = 0;
    }
    desktop->last_clicked_icon_index = -1;
    desktop->context_menu_icon_index = -1;
    desktop->open_menu_index = -1;
    desktop->show_desktop_icons = true;
    desktop->clock_24h = true;
    desktop->pointer_speed = 1;
    desktop->scene_dirty = true;
    desktop->dirty_full = true;
    desktop->pointer_x = framebuffer->width / 2;
    desktop->pointer_shape = UDE_CURSOR_ARROW;
    desktop->pointer_y = framebuffer->height / 2;
    snprintf(desktop->working_directory, sizeof(desktop->working_directory), "%s",
             working_directory != NULL ? working_directory : "/");
    snprintf(desktop->active_username, sizeof(desktop->active_username), "root");
    desktop->active_workspace = 0;
    desktop_load_catalog();
    desktop_load_start_menu();
    ude_devices_init(&desktop->devices);
    ude_shortcuts_init(&desktop->shortcuts);
    ude_notifications_init(&desktop->notifications);
    ude_session_init(&desktop->session, "/tmp/reunix_session");
    ude_search_init(&desktop->search_results);
    ude_krunner_init(&desktop->krunner);
    desktop->launcher_category = 0;
    desktop->launcher_query[0] = '\0';
    desktop->launcher_selected = 0;
    ude_widgets_init(&desktop->widgets, framebuffer->width);
    ude_widgets_layout(&desktop->widgets, framebuffer->width, framebuffer->height);

#if defined(UDE_NUKLEAR_AVAILABLE)
    ude_nuklear_init(&desktop->nk, framebuffer, NULL, 0);
#else
    memset(&desktop->nk, 0, sizeof(desktop->nk));
#endif

    snprintf(desktop->users[0].username, sizeof(desktop->users[0].username), "root");
    desktop->users[0].is_admin = true;
    desktop->user_count = 1;
    desktop->auto_lock_minutes = 5;
    desktop->last_activity_ms = ude_platform_ticks_milliseconds();
    format_display_clock(desktop, desktop->clock_text, sizeof(desktop->clock_text));
    desktop->last_clock_update_ms = ude_platform_ticks_milliseconds();

    work_area = ude_rect_make(0, UDE_DESKTOP_TOP_PANEL_HEIGHT, framebuffer->width,
                              framebuffer->height - UDE_DESKTOP_TOP_PANEL_HEIGHT -
                                  UDE_DESKTOP_TASKBAR_HEIGHT);
    ude_wm_init(&desktop->window_manager, work_area, desktop->theme);
    ude_compositor_init(&desktop->compositor, framebuffer, &desktop->window_manager, desktop->theme);
    ude_compositor_set_background(&desktop->compositor, draw_desktop_background, desktop);
    ude_compositor_set_overlay(&desktop->compositor, draw_desktop_overlay, desktop);

    ude_terminal_window_reset();
    ude_fileman_window_reset();
    ude_fileman_window_set_gui_callback(open_file_as_gui, desktop);
    ude_editor_window_reset();
    ude_apps_reset();
    ude_apps_extra_reset();

    add_desktop_icon(desktop, "Apps", "::", (ude_color){0x06, 0xb6, 0xd4},
                     UDE_DESKTOP_ACTION_OPEN_APP_MANAGER);
    add_desktop_icon(desktop, "Terminal", ">_", (ude_color){0x22, 0xc5, 0x5e},
                     UDE_DESKTOP_ACTION_LAUNCH_TERMINAL);
    add_desktop_icon(desktop, "Files", "[]", (ude_color){0x3d, 0xae, 0xe9},
                     UDE_DESKTOP_ACTION_LAUNCH_FILE_MANAGER);
    add_desktop_icon(desktop, "Editor", "Ed", (ude_color){0xf5, 0x9e, 0x0b},
                     UDE_DESKTOP_ACTION_LAUNCH_TEXT_EDITOR);
    add_desktop_icon(desktop, "Paint", "Pt", (ude_color){0xa8, 0x55, 0xf7},
                     UDE_DESKTOP_ACTION_OPEN_PAINT);
    add_desktop_icon(desktop, "Trash", "Tr", (ude_color){0xef, 0x44, 0x44},
                     UDE_DESKTOP_ACTION_OPEN_TRASH);
    add_desktop_icon(desktop, "Settings", "* ", (ude_color){0xf4, 0x3f, 0x5e},
                     UDE_DESKTOP_ACTION_OPEN_SETTINGS);
    add_desktop_icon(desktop, "UNuklear", "Nk", (ude_color){0x14, 0xb8, 0xa6},
                     UDE_DESKTOP_ACTION_OPEN_NUKLEAR);
    add_desktop_icon(desktop, "Games", "Gm", (ude_color){0xa8, 0x55, 0xf7},
                     UDE_DESKTOP_ACTION_OPEN_GAMES);
    add_desktop_icon(desktop, "Snake", "Sn", (ude_color){0x22, 0xc5, 0x5e},
                     UDE_DESKTOP_ACTION_OPEN_SNAKE);
    snprintf(desktop->trash_directory, sizeof(desktop->trash_directory), "/tmp/trash_root");
    ude_trash_set_directory(desktop->trash_directory);
}

void ude_desktop_set_accounts(ude_desktop *desktop, const ude_user_account *accounts, int count)
{
    int copied = 0;
    if (desktop == NULL) {
        return;
    }
    if (accounts != NULL && count > 0) {
        for (int i = 0; i < count && copied < UDE_DESKTOP_MAX_USERS; i++) {
            if (accounts[i].username[0] != '\0') {
                desktop->users[copied++] = accounts[i];
            }
        }
    }
    if (copied == 0) {
        snprintf(desktop->users[0].username, sizeof(desktop->users[0].username), "root");
        desktop->users[0].is_admin = true;
        copied = 1;
    }
    desktop->user_count = copied;
}

void ude_desktop_begin_login(ude_desktop *desktop, bool setup_mode)
{
    if (desktop == NULL) {
        return;
    }

    /* Shut down the Nuklear overlay controller before resetting the desktop.
     * Nuklear is only available in the host build (UDE_NUKLEAR_AVAILABLE). */
#if defined(UDE_NUKLEAR_AVAILABLE)
    ude_nuklear_shutdown(&desktop->nk);
#endif
    desktop->login_active = true;
    desktop->login_setup_mode = setup_mode;
    desktop->login_active_field = 0;
    desktop->login_username[0] = '\0';
    desktop->login_password[0] = '\0';
    desktop->login_error[0] = '\0';
    desktop->open_menu_index = -1;
    desktop->start_menu_open = false;
    desktop->context_menu_open = false;
    desktop->setup_root_password[0] = '\0';
    mark_scene_dirty(desktop);
}

static void desktop_refresh_accounts(ude_desktop *desktop)
{
    ude_account_entry entries[UDE_PLATFORM_MAX_ACCOUNTS];
    int count = ude_platform_list_accounts(entries, UDE_PLATFORM_MAX_ACCOUNTS);

    if (count <= 0) {
        return;
    }
    for (int index = 0; index < count && index < UDE_DESKTOP_MAX_USERS; index++) {
        snprintf(desktop->users[index].username, sizeof(desktop->users[index].username), "%s",
                 entries[index].username);
        desktop->users[index].is_admin = entries[index].is_admin;
    }
    desktop->user_count = count < UDE_DESKTOP_MAX_USERS ? count : UDE_DESKTOP_MAX_USERS;
}

static bool submit_login_form(ude_desktop *desktop)
{
    if (desktop->login_setup_mode) {
        if (desktop->setup_root_password[0] == '\0') {
            snprintf(desktop->login_error, sizeof(desktop->login_error),
                     "Root password cannot be empty");
            return false;
        }
        if (!ude_platform_create_account("root", desktop->setup_root_password, true)) {
            snprintf(desktop->login_error, sizeof(desktop->login_error),
                     "Cannot update the ReUnix account database");
            return false;
        }
        desktop->setup_root_password[0] = '\0';
        snprintf(desktop->active_username, sizeof(desktop->active_username), "%s", "root");

        if (desktop->login_username[0] != '\0' &&
            strcmp(desktop->login_username, "root") != 0) {
            if (desktop->login_password[0] == '\0') {
                snprintf(desktop->login_error, sizeof(desktop->login_error),
                         "Enter a password for %s", desktop->login_username);
                return false;
            }
            if (!ude_platform_create_account(desktop->login_username, desktop->login_password,
                                             false)) {
                snprintf(desktop->login_error, sizeof(desktop->login_error),
                         "Cannot create account %s", desktop->login_username);
                return false;
            }
            snprintf(desktop->active_username, sizeof(desktop->active_username), "%s",
                     desktop->login_username);
        }
        desktop->login_password[0] = '\0';
        desktop_refresh_accounts(desktop);
        desktop->login_active = false;
        desktop->login_error[0] = '\0';
        desktop->last_activity_ms = ude_platform_ticks_milliseconds();
        desktop_prepare_user_session(desktop);
        return true;
    }

    if (desktop->login_username[0] == '\0' || desktop->login_password[0] == '\0') {
        snprintf(desktop->login_error, sizeof(desktop->login_error),
                 "Enter both username and password");
        return false;
    }

    if (ude_platform_authenticate(desktop->login_username, desktop->login_password)) {
        snprintf(desktop->active_username, sizeof(desktop->active_username), "%s",
                 desktop->login_username);
        desktop->login_active = false;
        desktop->login_error[0] = '\0';
        desktop->login_password[0] = '\0';
        desktop->last_activity_ms = ude_platform_ticks_milliseconds();
        desktop_refresh_accounts(desktop);
        desktop_prepare_user_session(desktop);
        fprintf(stderr, "REUNIX_SESSION_LOGIN user=%s\n", desktop->active_username);
        return true;
    }

    desktop->login_password[0] = '\0';
    snprintf(desktop->login_error, sizeof(desktop->login_error),
             "Invalid username or password");
    fprintf(stderr, "REUNIX_SESSION_LOGIN_DENIED user=%s\n", desktop->login_username);
    return false;
}

void ude_desktop_start_session(ude_desktop *desktop, const char *username)
{
    if (desktop == NULL || username == NULL || username[0] == '\0') {
        return;
    }
#if defined(UDE_NUKLEAR_AVAILABLE)
    ude_nuklear_shutdown(&desktop->nk);
#endif
    snprintf(desktop->active_username, sizeof(desktop->active_username), "%s", username);
    desktop->login_active = false;
    desktop->login_setup_mode = false;
    desktop->login_error[0] = '\0';
    desktop->login_password[0] = '\0';
    desktop->lock_active = false;
    desktop->lock_error[0] = '\0';
    desktop->lock_password[0] = '\0';
    desktop->open_menu_index = -1;
    desktop->start_menu_open = false;
    desktop->context_menu_open = false;
    desktop_refresh_accounts(desktop);
    desktop->last_activity_ms = ude_platform_ticks_milliseconds();
    desktop_prepare_user_session(desktop);
    mark_scene_dirty(desktop);
}

static bool handle_login_event(ude_desktop *desktop, const ude_event *event)
{
    int fw = desktop->framebuffer->width;
    int fh = desktop->framebuffer->height;

    if (desktop->login_setup_mode) {
        ude_rect card = ude_rect_make((fw - 460) / 2, (fh - 320) / 2, 460, 320);
        ude_rect root_box = ude_rect_make(card.x + 24, card.y + 70, card.width - 48, 26);
        ude_rect user_box = ude_rect_make(card.x + 24, card.y + 128, card.width - 48, 26);
        ude_rect pass_box = ude_rect_make(card.x + 24, card.y + 186, card.width - 48, 26);
        ude_rect submit_btn = ude_rect_make(card.x + 24, card.y + 236, 170, 32);
        ude_rect back_btn = ude_rect_make(card.x + 206, card.y + 236, 130, 32);

        if (event->type == UDE_EVENT_MOUSE_DOWN &&
            event->data.mouse.button == UDE_MOUSE_BUTTON_LEFT) {
            int x = event->data.mouse.x;
            int y = event->data.mouse.y;

            if (point_in_rect(x, y, root_box)) {
                desktop->login_active_field = 0;
            } else if (point_in_rect(x, y, user_box)) {
                desktop->login_active_field = 1;
            } else if (point_in_rect(x, y, pass_box)) {
                desktop->login_active_field = 2;
            } else if (point_in_rect(x, y, submit_btn)) {
                submit_login_form(desktop);
            } else if (point_in_rect(x, y, back_btn)) {
                desktop->login_setup_mode = false;
                desktop->login_active_field = 0;
                desktop->login_username[0] = '\0';
                desktop->login_password[0] = '\0';
                desktop->login_error[0] = '\0';
            }
            mark_scene_dirty(desktop);
            return true;
        }

        if (event->type == UDE_EVENT_KEY_DOWN) {
            int key = event->data.key.keycode;
            char ch = event->data.key.character;
            char *field = desktop->login_active_field == 0   ? desktop->setup_root_password
                          : desktop->login_active_field == 1 ? desktop->login_username
                                                             : desktop->login_password;
            size_t len = strlen(field);

            if (key == UDE_KEY_TAB || ch == '\t') {
                desktop->login_active_field = (desktop->login_active_field + 1) % 3;
                mark_scene_dirty(desktop);
                return true;
            }
            if (key == UDE_KEY_ENTER || ch == '\r' || ch == '\n') {
                if (desktop->login_active_field == 0) {
                    desktop->login_active_field = 1;
                } else if (desktop->login_active_field == 1 && desktop->login_username[0] != '\0' &&
                           desktop->login_password[0] == '\0') {
                    desktop->login_active_field = 2;
                } else {
                    submit_login_form(desktop);
                }
                mark_scene_dirty(desktop);
                return true;
            }
            if (key == UDE_KEY_BACKSPACE || ch == '\b' || ch == 127) {
                if (len > 0) {
                    field[len - 1] = '\0';
                }
                mark_scene_dirty(desktop);
                return true;
            }
            if ((unsigned char)ch >= 0x20 && (unsigned char)ch < 0x7f && ch != ':' &&
                len + 1 < 31U) {
                field[len] = ch;
                field[len + 1] = '\0';
                desktop->login_error[0] = '\0';
                mark_scene_dirty(desktop);
                return true;
            }
        }
        return true;
    }

    {
        ude_rect card = ude_rect_make((fw - 420) / 2, (fh - 260) / 2, 420, 260);
        ude_rect user_box = ude_rect_make(card.x + 24, card.y + 74, card.width - 48, 28);
        ude_rect pass_box = ude_rect_make(card.x + 24, card.y + 134, card.width - 48, 28);
        ude_rect submit_btn = ude_rect_make(card.x + 24, card.y + 188, 130, 32);
        ude_rect setup_btn = ude_rect_make(card.x + 168, card.y + 188, 170, 32);

        if (event->type == UDE_EVENT_MOUSE_DOWN &&
            event->data.mouse.button == UDE_MOUSE_BUTTON_LEFT) {
            int x = event->data.mouse.x;
            int y = event->data.mouse.y;

            if (point_in_rect(x, y, user_box)) {
                desktop->login_active_field = 0;
            } else if (point_in_rect(x, y, pass_box)) {
                desktop->login_active_field = 1;
            } else if (point_in_rect(x, y, submit_btn)) {
                submit_login_form(desktop);
            } else if (point_in_rect(x, y, setup_btn)) {
                desktop->login_setup_mode = true;
                desktop->login_active_field = 0;
                desktop->login_username[0] = '\0';
                desktop->login_password[0] = '\0';
                desktop->login_error[0] = '\0';
            }
            mark_scene_dirty(desktop);
            return true;
        }

        if (event->type == UDE_EVENT_KEY_DOWN) {
            int key = event->data.key.keycode;
            char ch = event->data.key.character;
            char *field = desktop->login_active_field == 0 ? desktop->login_username
                                                           : desktop->login_password;
            size_t len = strlen(field);

            if (key == UDE_KEY_TAB || ch == '\t') {
                desktop->login_active_field = (desktop->login_active_field == 0) ? 1 : 0;
                mark_scene_dirty(desktop);
                return true;
            }
            if (key == UDE_KEY_ENTER || ch == '\r' || ch == '\n') {
                if (desktop->login_active_field == 0 && desktop->login_password[0] == '\0') {
                    desktop->login_active_field = 1;
                } else {
                    submit_login_form(desktop);
                }
                mark_scene_dirty(desktop);
                return true;
            }
            if (key == UDE_KEY_BACKSPACE || ch == '\b' || ch == 127) {
                if (len > 0) {
                    field[len - 1] = '\0';
                }
                mark_scene_dirty(desktop);
                return true;
            }
            if ((unsigned char)ch >= 0x20 && (unsigned char)ch < 0x7f && ch != ':' &&
                len + 1 < 31U) {
                field[len] = ch;
                field[len + 1] = '\0';
                desktop->login_error[0] = '\0';
                mark_scene_dirty(desktop);
                return true;
            }
        }
        return true;
    }
}

static void draw_nuklear_app_window(ude_window *window, ude_framebuffer *framebuffer,
                                    ude_rect content_area, void *context)
{
    ude_desktop *desktop = (ude_desktop *)context;
    static int nk_demo_slider = 50;
    static char nk_note[48] = "ReUnix Nuklear Studio";
    static char nk_status[64] = "Ready";
    (void)framebuffer;
    if (desktop == NULL) {
        return;
    }
#if defined(UDE_NUKLEAR_AVAILABLE)
    if (ude_nuklear_begin_panel(&desktop->nk, "Nuklear Studio", content_area)) {
        char info_lbl[128];
        size_t prog_val = (size_t)nk_demo_slider;

        ude_nuklear_label(&desktop->nk, "ReUnix Nuklear Studio (C11 / Fixed Pool)");
        snprintf(info_lbl, sizeof(info_lbl), "Status: %s  |  Theme: %s",
                 nk_status, desktop->theme != NULL ? desktop->theme->name : "Midnight");
        ude_nuklear_label(&desktop->nk, info_lbl);
        ude_nuklear_separator(&desktop->nk);

        ude_nuklear_row(&desktop->nk, 24.0f, 3);
        if (ude_nuklear_check(&desktop->nk, "Night Light", &desktop->night_light)) {
            snprintf(nk_status, sizeof(nk_status), "Night Light updated");
            mark_scene_dirty(desktop);
        }
        if (ude_nuklear_check(&desktop->nk, "High Contrast", &desktop->high_contrast)) {
            snprintf(nk_status, sizeof(nk_status), "High Contrast updated");
            mark_scene_dirty(desktop);
        }
        if (ude_nuklear_check(&desktop->nk, "Reduce Motion", &desktop->reduce_motion)) {
            snprintf(nk_status, sizeof(nk_status), "Reduce Motion updated");
            mark_scene_dirty(desktop);
        }

        ude_nuklear_row(&desktop->nk, 26.0f, 2);
        if (ude_nuklear_button(&desktop->nk, "Toggle Theme")) {
            ude_desktop_execute_action(desktop, UDE_DESKTOP_ACTION_TOGGLE_THEME);
            snprintf(nk_status, sizeof(nk_status), "Theme toggled");
        }
        if (ude_nuklear_button(&desktop->nk, "Next Wallpaper")) {
            ude_desktop_set_wallpaper(desktop, (desktop->wallpaper_index + 1) % UDE_WALLPAPER_COUNT);
            snprintf(nk_status, sizeof(nk_status), "Wallpaper #%d", desktop->wallpaper_index + 1);
        }

        ude_nuklear_separator(&desktop->nk);
        ude_nuklear_row(&desktop->nk, 24.0f, 2);
        ude_nuklear_label(&desktop->nk, "Widget Slider & Progress:");
        ude_nuklear_slider_int(&desktop->nk, 0, &nk_demo_slider, 100, 5);
        ude_nuklear_row(&desktop->nk, 20.0f, 1);
        ude_nuklear_progress(&desktop->nk, &prog_val, 100U);
        ude_nuklear_row(&desktop->nk, 26.0f, 1);
        ude_nuklear_input(&desktop->nk, "Note", nk_note, sizeof(nk_note));

        ude_nuklear_separator(&desktop->nk);
        ude_nuklear_row(&desktop->nk, 26.0f, 3);
        if (ude_nuklear_button(&desktop->nk, "Terminal")) {
            ude_desktop_execute_action(desktop, UDE_DESKTOP_ACTION_LAUNCH_TERMINAL);
        }
        if (ude_nuklear_button(&desktop->nk, "Files")) {
            ude_desktop_execute_action(desktop, UDE_DESKTOP_ACTION_LAUNCH_FILE_MANAGER);
        }
        if (ude_nuklear_button(&desktop->nk, "UMonitor")) {
            ude_desktop_execute_action(desktop, UDE_DESKTOP_ACTION_OPEN_SYSMON);
        }
        ude_nuklear_row(&desktop->nk, 26.0f, 3);
        if (ude_nuklear_button(&desktop->nk, "Editor")) {
            ude_desktop_execute_action(desktop, UDE_DESKTOP_ACTION_LAUNCH_TEXT_EDITOR);
        }
        if (ude_nuklear_button(&desktop->nk, "Games")) {
            ude_desktop_execute_action(desktop, UDE_DESKTOP_ACTION_OPEN_GAMES);
        }
        if (ude_nuklear_button(&desktop->nk, "Close")) {
            ude_wm_close_window(&desktop->window_manager, window);
        }
        ude_nuklear_end_panel(&desktop->nk);
    }
    ude_nuklear_render(&desktop->nk, content_area);
#else
    (void)window;
    ude_fb_fill_rect(framebuffer, content_area, desktop->theme->window_background);
    ude_fb_draw_text(framebuffer, content_area.x + 12, content_area.y + 16,
                     "Nuklear Studio (Nuklear unavailable)", desktop->theme->text, 1, content_area);
#endif
}

static bool handle_nuklear_app_event(ude_window *window, const ude_event *event, void *context)
{
    ude_desktop *desktop = (ude_desktop *)context;
    (void)window;
    if (desktop == NULL || event == NULL) {
        return false;
    }
#if defined(UDE_NUKLEAR_AVAILABLE)
    ude_nuklear_push_event(&desktop->nk, event);
    mark_scene_dirty(desktop);
    return true;
#else
    return false;
#endif
}

void ude_desktop_set_theme(ude_desktop *desktop, const ude_theme *theme)
{
    if (desktop == NULL || theme == NULL) {
        return;
    }
    desktop->theme = theme;
    desktop->window_manager.theme = theme;
    desktop->compositor.theme = theme;
    mark_scene_dirty(desktop);
}

const char *ude_desktop_wallpaper_name(int index)
{
    switch (index) {
    case 1:
        return "Slate Horizon";
    case 2:
        return "Ocean Dusk";
    case 3:
        return "Amber Dawn";
    default:
        return "Theme Default";
    }
}

void ude_desktop_set_wallpaper(ude_desktop *desktop, int index)
{
    if (desktop == NULL) {
        return;
    }
    if (index < 0 || index >= UDE_WALLPAPER_COUNT) {
        index = 0;
    }
    desktop->wallpaper_index = index;
    ude_settings_set_int(&desktop->settings, "wallpaper", index);
    mark_scene_dirty(desktop);
}

bool ude_desktop_request_screenshot(ude_desktop *desktop)
{
    if (desktop == NULL) {
        return false;
    }
    desktop->screenshot_requested = true;
    snprintf(desktop->screenshot_status, sizeof(desktop->screenshot_status), "Capturing...");
    mark_scene_dirty(desktop);
    return true;
}

const char *ude_desktop_screenshot_status(const ude_desktop *desktop)
{
    if (desktop == NULL) {
        return "";
    }
    return desktop->screenshot_status;
}

bool ude_desktop_process_screenshot(ude_desktop *desktop)
{
    char path[64];
    char error[UDE_ERROR_CAPACITY] = {0};
    ude_ppm_surface surface;
    bool ok;

    if (desktop == NULL || desktop->framebuffer == NULL) {
        return false;
    }
    desktop->screenshot_requested = false;
    desktop->screenshot_counter++;
    snprintf(path, sizeof(path), "/tmp/ude-shot-%d.ppm", desktop->screenshot_counter); /* NOSONAR: single-user V7 /tmp scratch */
    surface.pixels = desktop->framebuffer->pixels;
    surface.width = desktop->framebuffer->width;
    surface.height = desktop->framebuffer->height;
    surface.pitch = desktop->framebuffer->pitch;
    surface.bytes_per_pixel = desktop->framebuffer->bytes_per_pixel;
    surface.scale = 4;
    ok = ude_platform_write_ppm_scaled(path, &surface, error, sizeof(error));
    if (ok) {
        snprintf(desktop->screenshot_status, sizeof(desktop->screenshot_status),
                 "Saved %s (%dx%d)", path, desktop->framebuffer->width / 4,
                 desktop->framebuffer->height / 4);
    } else {
        snprintf(desktop->screenshot_status, sizeof(desktop->screenshot_status),
                 "Capture failed: %s", error);
    }
    mark_scene_dirty(desktop);
    return ok;
}

static bool desktop_screenshot_request_bridge(void *context)
{
    return ude_desktop_request_screenshot((ude_desktop *)context);
}

static const char *desktop_screenshot_status_bridge(const void *context)
{
    return ude_desktop_screenshot_status((const ude_desktop *)context);
}

static bool ude_desktop_execute_action_impl(ude_desktop *desktop, ude_desktop_action action)
{
    switch ((int)action) {
    case UDE_DESKTOP_ACTION_LAUNCH_TERMINAL:
        return ude_terminal_window_open(&desktop->window_manager, desktop->working_directory);
    case UDE_DESKTOP_ACTION_LAUNCH_FILE_MANAGER:
        return ude_fileman_window_open(&desktop->window_manager, desktop->working_directory,
                                       open_file_from_fileman, desktop);
    case UDE_DESKTOP_ACTION_LAUNCH_TEXT_EDITOR:
        return ude_editor_window_open(&desktop->window_manager, "/tmp/notes.txt");
    case UDE_DESKTOP_ACTION_OPEN_SETTINGS: {
        ude_window *existing = ude_wm_window_by_title(&desktop->window_manager, "Unix - Settings");
        if (existing != NULL) {
            ude_wm_restore_window(&desktop->window_manager, existing);
            ude_wm_focus_window(&desktop->window_manager, existing);
            return true;
        }
        existing = ude_wm_create_window(&desktop->window_manager, "Unix - Settings",
                                        ude_rect_make(210, 100, 560, 380),
                                        UDE_WINDOW_KIND_SETTINGS);
        if (existing == NULL) {
            return false;
        }
        existing->draw = draw_settings_window;
        existing->handle_event = handle_settings_event;
        existing->application_context = desktop;
        return true;
    }
    case UDE_DESKTOP_ACTION_OPEN_SYSTEM_INFO: {
        ude_window *existing =
            ude_wm_window_by_title(&desktop->window_manager, "Unix - Info");
        if (existing != NULL) {
            ude_wm_restore_window(&desktop->window_manager, existing);
            ude_wm_focus_window(&desktop->window_manager, existing);
            return true;
        }
        existing = ude_wm_create_window(&desktop->window_manager, "Unix - Info",
                                        ude_rect_make(240, 140, 420, 200),
                                        UDE_WINDOW_KIND_SYSTEM_INFORMATION);
        if (existing == NULL) {
            return false;
        }
        existing->draw = draw_system_info_window;
        existing->application_context = desktop;
        return true;
    }
    case UDE_DESKTOP_ACTION_OPEN_CLOCK:
        return ude_app_open_calendar(&desktop->window_manager, &desktop->clock_24h);
    case UDE_DESKTOP_ACTION_OPEN_APP_MANAGER:
        return ude_app_open_manager(&desktop->window_manager, app_launch_bridge, desktop);
    case UDE_DESKTOP_ACTION_OPEN_CALCULATOR:
    case 101:
        return ude_app_open_calculator(&desktop->window_manager);
    case UDE_DESKTOP_ACTION_OPEN_SYSMON:
    case 102:
        return ude_app_open_sysmon(&desktop->window_manager, desktop->active_username,
                                   desktop->framebuffer->width, desktop->framebuffer->height);
    case UDE_DESKTOP_ACTION_OPEN_CMD_BROWSER:
    case 103:
        return ude_app_open_cmd_browser(&desktop->window_manager, app_launch_bridge, desktop);
    case UDE_DESKTOP_ACTION_OPEN_TRASH:
        return ude_app_open_trash(&desktop->window_manager, desktop->trash_directory,
                                  desktop->working_directory);
    case UDE_DESKTOP_ACTION_OPEN_PAINT:
        return ude_app_open_paint(&desktop->window_manager, desktop->working_directory);
    case UDE_DESKTOP_ACTION_OPEN_NUKLEAR: {
        for (int idx = 0; idx < UDE_MAX_WINDOWS; idx++) {
            ude_window *win = &desktop->window_manager.windows[idx];
            if (win->in_use && strcmp(win->title, "UNuklear") == 0) {
                ude_wm_restore_window(&desktop->window_manager, win);
                ude_wm_focus_window(&desktop->window_manager, win);
                mark_scene_dirty(desktop);
                return true;
            }
        }
        {
            ude_window *win = ude_wm_create_window(&desktop->window_manager, "UNuklear",
                                                   ude_rect_make(200, 72, 440, 360),
                                                   UDE_WINDOW_KIND_GENERIC);
            if (win == NULL) {
                return false;
            }
            win->draw = draw_nuklear_app_window;
            win->handle_event = handle_nuklear_app_event;
            win->application_context = desktop;
            mark_scene_dirty(desktop);
            return true;
        }
    }
    case UDE_DESKTOP_ACTION_OPEN_GAMES:
        return ude_app_open_games(&desktop->window_manager, app_launch_bridge, desktop);
    case UDE_DESKTOP_ACTION_OPEN_SNAKE:
        return ude_app_open_snake(&desktop->window_manager);
    case UDE_DESKTOP_ACTION_OPEN_ARCHIVE:
        return ude_app_open_archive(&desktop->window_manager, desktop->working_directory);
    case UDE_DESKTOP_ACTION_OPEN_SCREENSHOT:
        return ude_app_open_screenshot(&desktop->window_manager, desktop_screenshot_request_bridge,
                                       desktop_screenshot_status_bridge, desktop);
    case UDE_DESKTOP_ACTION_OPEN_DISKUSAGE:
        return ude_app_open_diskusage(&desktop->window_manager, desktop->working_directory);
    case UDE_DESKTOP_ACTION_OPEN_PACKAGES:
        return ude_app_open_packages(&desktop->window_manager);
    case UDE_DESKTOP_ACTION_OPEN_MENU_EDITOR:
        return ude_app_open_menueditor(&desktop->window_manager);
    case UDE_DESKTOP_ACTION_OPEN_CLOCK_APP:
        return ude_app_open_clock(&desktop->window_manager, &desktop->clock_24h);
    case UDE_DESKTOP_ACTION_OPEN_BROWSER:
        return ude_app_open_browser(&desktop->window_manager, NULL);
    case UDE_DESKTOP_ACTION_OPEN_DOCUMENTS:
        return ude_app_open_document(&desktop->window_manager, "/etc/motd");
    case UDE_DESKTOP_ACTION_SWITCHER_NEXT:
    case UDE_DESKTOP_ACTION_SWITCHER_PREVIOUS: {
        int direction = (action == UDE_DESKTOP_ACTION_SWITCHER_NEXT) ? 1 : -1;

        if (!desktop->switcher_open) {
            desktop->switcher_count = 0;
            for (int idx = 0; idx < UDE_MAX_WINDOWS; idx++) {
                ude_window *win = &desktop->window_manager.windows[idx];
                if (win->in_use &&
                    ude_wm_window_on_current_workspace(&desktop->window_manager, win)) {
                    desktop->switcher_window_ids[desktop->switcher_count++] = win->identifier;
                }
            }
            if (desktop->switcher_count == 0) {
                return true;
            }
            desktop->switcher_open = true;
            desktop->switcher_index = 0;
            {
                ude_window *active = ude_wm_active_window(&desktop->window_manager);
                if (active != NULL) {
                    for (int index = 0; index < desktop->switcher_count; index++) {
                        if (desktop->switcher_window_ids[index] == active->identifier) {
                            desktop->switcher_index =
                                (index + direction + desktop->switcher_count) %
                                desktop->switcher_count;
                            break;
                        }
                    }
                }
            }
        } else {
            desktop->switcher_index = (desktop->switcher_index + direction +
                                       desktop->switcher_count) % desktop->switcher_count;
        }
        {
            ude_window *target =
                find_window_by_id(&desktop->window_manager,
                                  desktop->switcher_window_ids[desktop->switcher_index]);
            if (target != NULL) {
                if (target->state == UDE_WINDOW_STATE_MINIMIZED) {
                    ude_wm_restore_window(&desktop->window_manager, target);
                }
                ude_wm_focus_window(&desktop->window_manager, target);
            }
        }
        mark_scene_dirty(desktop);
        return true;
    }
    case UDE_DESKTOP_ACTION_TOGGLE_THEME:
        if (desktop->theme == ude_theme_dark()) {
            ude_desktop_set_theme(desktop, ude_theme_light());
        } else {
            ude_desktop_set_theme(desktop, ude_theme_dark());
        }
        return true;
    case UDE_DESKTOP_ACTION_TOGGLE_ICONS:
        desktop->show_desktop_icons = !desktop->show_desktop_icons;
        mark_scene_dirty(desktop);
        return true;
    case UDE_DESKTOP_ACTION_SIGN_OUT:
        fprintf(stderr, "REUNIX_SESSION_LOGOUT user=%s\n", desktop->active_username);
        desktop_save_user_prefs(desktop);
        desktop_close_all_windows(desktop);
        desktop->session_ready = false;
        desktop->session.count = 0;
        desktop->session.active_workspace = 0;
        desktop->session.locked = false;
        desktop->session.locked_user[0] = '\0';
        desktop->login_active = false;
        desktop->lock_active = false;
        desktop->logout_requested = true;
        desktop->exit_requested = true;
        mark_scene_dirty(desktop);
        return true;
    case UDE_DESKTOP_ACTION_EXIT:
        desktop->exit_requested = true;
        return true;
    case UDE_DESKTOP_ACTION_OPEN_OVERVIEW:
        desktop->overview_open = !desktop->overview_open;
        if (desktop->overview_open) {
            desktop->start_menu_open = false;
            desktop->context_menu_open = false;
            desktop->open_menu_index = -1;
            desktop->quick_settings_open = false;
            desktop->notification_center_open = false;
            desktop->clipboard_open = false;
            desktop->search_open = false;
            desktop->switcher_open = false;
        }
        mark_scene_dirty(desktop);
        return true;
    case UDE_DESKTOP_ACTION_OPEN_SEARCH:
        desktop->search_open = !desktop->search_open;
        if (desktop->search_open) {
            desktop->search_query[0] = '\0';
            ude_search_init(&desktop->search_results);
            ude_krunner_init(&desktop->krunner);
            desktop->overview_open = false;
            desktop->start_menu_open = false;
            desktop->context_menu_open = false;
            desktop->open_menu_index = -1;
            desktop->quick_settings_open = false;
            desktop->notification_center_open = false;
            desktop->clipboard_open = false;
            desktop->switcher_open = false;
        }
        mark_scene_dirty(desktop);
        return true;
    case UDE_DESKTOP_ACTION_OPEN_NOTIFICATIONS:
        desktop->notification_center_open = !desktop->notification_center_open;
        if (desktop->notification_center_open) {
            desktop->overview_open = false;
            desktop->start_menu_open = false;
            desktop->context_menu_open = false;
            desktop->open_menu_index = -1;
            desktop->quick_settings_open = false;
            desktop->clipboard_open = false;
            desktop->search_open = false;
            desktop->switcher_open = false;
        }
        mark_scene_dirty(desktop);
        return true;
    case UDE_DESKTOP_ACTION_OPEN_QUICK_SETTINGS:
        desktop->quick_settings_open = !desktop->quick_settings_open;
        if (desktop->quick_settings_open) {
            desktop->overview_open = false;
            desktop->start_menu_open = false;
            desktop->context_menu_open = false;
            desktop->open_menu_index = -1;
            desktop->notification_center_open = false;
            desktop->clipboard_open = false;
            desktop->search_open = false;
            desktop->switcher_open = false;
        }
        mark_scene_dirty(desktop);
        return true;
    case UDE_DESKTOP_ACTION_OPEN_CLIPBOARD:
        desktop->clipboard_open = !desktop->clipboard_open;
        if (desktop->clipboard_open) {
            desktop->clipboard_index = 0;
            desktop->overview_open = false;
            desktop->start_menu_open = false;
            desktop->context_menu_open = false;
            desktop->open_menu_index = -1;
            desktop->quick_settings_open = false;
            desktop->notification_center_open = false;
            desktop->search_open = false;
            desktop->switcher_open = false;
        }
        mark_scene_dirty(desktop);
        return true;
    case UDE_DESKTOP_ACTION_LOCK_SESSION:
        if (!desktop->lock_active) {
            desktop->lock_active = true;
            desktop->lock_password[0] = '\0';
            desktop->lock_error[0] = '\0';
            desktop->lock_submit_requested = false;
            desktop->last_activity_ms = ude_platform_ticks_milliseconds();
            ude_session_lock(&desktop->session, desktop->active_username);
            desktop->quick_settings_close_requested = false;
            desktop->overview_open = false;
            desktop->start_menu_open = false;
            desktop->context_menu_open = false;
            desktop->taskbar_menu_open = false;
            desktop->open_menu_index = -1;
            desktop->quick_settings_open = false;
            desktop->notification_center_open = false;
            desktop->clipboard_open = false;
            desktop->search_open = false;
            desktop->switcher_open = false;
            desktop->dragging_widget_index = -1;
            desktop->dragging_icon_index = -1;
            fprintf(stderr, "REUNIX_SESSION_LOCKED user=%s\n", desktop->active_username);
            mark_scene_dirty(desktop);
        }
        return true;
    case UDE_DESKTOP_ACTION_SHOW_DESKTOP:
        desktop->start_menu_open = false;
        desktop->context_menu_open = false;
        desktop->open_menu_index = -1;
        desktop->overview_open = false;
        desktop->quick_settings_open = false;
        desktop->notification_center_open = false;
        desktop->clipboard_open = false;
        desktop->search_open = false;
        desktop->switcher_open = false;
        for (int i = 0; i < UDE_MAX_WINDOWS; i++) {
            if (desktop->window_manager.windows[i].in_use &&
                desktop->window_manager.windows[i].state != UDE_WINDOW_STATE_MINIMIZED) {
                ude_wm_minimize_window(&desktop->window_manager,
                                       &desktop->window_manager.windows[i]);
            }
        }
        mark_scene_dirty(desktop);
        return true;
    case UDE_DESKTOP_ACTION_WORKSPACE_NEXT:
        desktop->active_workspace = (desktop->active_workspace + 1) % UDE_MAX_WORKSPACES;
        ude_wm_switch_workspace(&desktop->window_manager, desktop->active_workspace);
        mark_scene_dirty(desktop);
        return true;
    case UDE_DESKTOP_ACTION_WORKSPACE_PREVIOUS:
        desktop->active_workspace = (desktop->active_workspace + UDE_MAX_WORKSPACES - 1) % UDE_MAX_WORKSPACES;
        ude_wm_switch_workspace(&desktop->window_manager, desktop->active_workspace);
        mark_scene_dirty(desktop);
        return true;
    case UDE_DESKTOP_ACTION_OPEN_DEVICES:
        desktop->overview_open = false;
        desktop->start_menu_open = false;
        desktop->context_menu_open = false;
        desktop->open_menu_index = -1;
        desktop->quick_settings_open = false;
        desktop->notification_center_open = false;
        desktop->clipboard_open = false;
        desktop->search_open = false;
        desktop->switcher_open = false;
        {
            ude_window *existing =
                ude_wm_window_by_title(&desktop->window_manager, "Unix - Devices");
            if (existing != NULL) {
                ude_wm_restore_window(&desktop->window_manager, existing);
                ude_wm_focus_window(&desktop->window_manager, existing);
                return true;
            }
            existing = ude_wm_create_window(&desktop->window_manager, "Unix - Devices",
                                            ude_rect_make(300, 160, 480, 320),
                                            UDE_WINDOW_KIND_DEVICES);
            if (existing != NULL) {
                existing->draw = draw_devices_window;
                existing->handle_event = handle_devices_event;
                existing->application_context = desktop;
                mark_scene_dirty(desktop);
                return true;
            }
        }
        return false;
    case UDE_DESKTOP_ACTION_NONE:
    default:
        return false;
    }
}

bool ude_desktop_execute_action(ude_desktop *desktop, ude_desktop_action action)
{
    uint64_t perf_start = ude_platform_ticks_milliseconds();
    bool perf_result = ude_desktop_execute_action_impl(desktop, action);
    uint64_t perf_elapsed = ude_platform_ticks_milliseconds() - perf_start;
    fprintf(stderr, "REUNIX_ACTION action=%d ok=%d ms=%u\n", (int)action,
            perf_result ? 1 : 0, (unsigned int)perf_elapsed);
    return perf_result;
}

ude_rect ude_desktop_indicator_rect(const ude_desktop *desktop, int index)
{
    if (desktop == NULL || index < 0 || index >= UDE_DESKTOP_INDICATOR_COUNT) {
        return ude_rect_make(0, 0, 0, 0);
    }
    return top_indicator_rect(desktop, index);
}

static bool handle_popup_menus_click(ude_desktop *desktop, int x, int y)
{
    /* Classic MATE top menus: Applications (catalog), Places and System. */
    if (desktop->open_menu_index >= 0 && desktop->open_menu_index < UDE_TOP_MENU_COUNT) {
        int menu_index = desktop->open_menu_index;
        for (int item = 0; item < top_menu_item_count(menu_index); item++) {
            if (point_in_rect(x, y, menu_item_rect(menu_index, item))) {
                ude_desktop_action act;
                if (menu_index == 0) {
                    act = (catalog != NULL) ? (ude_desktop_action)catalog[item].action
                                            : UDE_DESKTOP_ACTION_NONE;
                } else if (menu_index == 1) {
                    act = places_menu_items[item].action;
                } else {
                    act = system_menu_items[item].action;
                }
                desktop->open_menu_index = -1;
                ude_desktop_execute_action(desktop, act);
                mark_scene_dirty(desktop);
                return true;
            }
        }
    }

    if (desktop->start_menu_open && point_in_rect(x, y, start_menu_rect(desktop))) {
        ude_kde_launcher_entry entries[UDE_KDE_LAUNCHER_MAX_ITEMS];
        int entry_count;
        ude_rect menu = start_menu_rect(desktop);

        for (int index = 0; index < ude_kde_category_count(); index++) {
            if (point_in_rect(x, y, launcher_category_rect(desktop, index))) {
                desktop->launcher_category = index;
                desktop->launcher_selected = 0;
                mark_rect_dirty(desktop, menu);
                return true;
            }
        }
        for (int index = 0; index < UDE_KDE_LEAVE_COUNT; index++) {
            if (point_in_rect(x, y, launcher_leave_rect(desktop, index))) {
                desktop->start_menu_open = false;
                ude_desktop_execute_action(desktop, ude_kde_leave_action(index));
                mark_scene_dirty(desktop);
                return true;
            }
        }
        entry_count = desktop_launcher_entries(desktop, entries, UDE_KDE_LAUNCHER_MAX_ITEMS);
        for (int index = 0;
             index < entry_count && index < UDE_KICKOFF_VISIBLE_ITEMS; index++) {
            if (point_in_rect(x, y, launcher_item_rect(desktop, index))) {
                desktop->start_menu_open = false;
                ude_desktop_execute_action(desktop, entries[index].action);
                mark_scene_dirty(desktop);
                return true;
            }
        }
        mark_scene_dirty(desktop);
        return true;
    }

    if (desktop->context_menu_open) {
        ude_rect cbox = context_menu_rect(desktop);
        int icon_idx = desktop->context_menu_icon_index;
        desktop->context_menu_open = false;
        desktop->context_menu_icon_index = -1;
        if (point_in_rect(x, y, cbox)) {
            int count = (icon_idx >= 0 && icon_idx < desktop->icon_count)
                            ? UDE_ICON_CONTEXT_MENU_COUNT
                            : UDE_CONTEXT_MENU_COUNT;
            for (int item = 0; item < count; item++) {
                if (point_in_rect(x, y, context_menu_item_rect(desktop, item))) {
                    if (icon_idx >= 0 && icon_idx < desktop->icon_count) {
                        if (item == 0) {
                            ude_desktop_execute_action(desktop, desktop->icons[icon_idx].action);
                        } else if (item == 1) {
                            desktop->show_desktop_icons = false;
                        } else if (item == 2) {
                            ude_desktop_execute_action(desktop, UDE_DESKTOP_ACTION_TOGGLE_THEME);
                        } else if (item == 3) {
                            ude_desktop_execute_action(desktop, UDE_DESKTOP_ACTION_OPEN_SETTINGS);
                        }
                    } else {
                        ude_desktop_execute_action(desktop, ude_context_menu_items[item].action);
                    }
                    break;
                }
            }
            mark_scene_dirty(desktop);
            return true;
        }
        mark_scene_dirty(desktop);
    }

    if (desktop->taskbar_menu_open) {
        ude_rect tbox = taskbar_menu_rect(desktop);
        ude_window *t_win = find_window_by_id(&desktop->window_manager, desktop->taskbar_menu_window_id);
        desktop->taskbar_menu_open = false;
        if (t_win != NULL && point_in_rect(x, y, tbox)) {
            for (int item = 0; item < UDE_TASKBAR_MENU_COUNT; item++) {
                if (point_in_rect(x, y, taskbar_menu_item_rect(desktop, item))) {
                    if (item == 0) {
                        if (t_win->state == UDE_WINDOW_STATE_MINIMIZED) {
                            ude_wm_restore_window(&desktop->window_manager, t_win);
                            ude_wm_focus_window(&desktop->window_manager, t_win);
                        } else {
                            ude_wm_minimize_window(&desktop->window_manager, t_win);
                        }
                    } else if (item == 1) {
                        if (t_win->state == UDE_WINDOW_STATE_MAXIMIZED) {
                            ude_wm_restore_window(&desktop->window_manager, t_win);
                            ude_wm_focus_window(&desktop->window_manager, t_win);
                        } else {
                            ude_wm_maximize_window(&desktop->window_manager, t_win);
                            ude_wm_focus_window(&desktop->window_manager, t_win);
                        }
                    } else if (item == 2) {
                        ude_wm_close_window(&desktop->window_manager, t_win);
                    }
                    break;
                }
            }
            mark_scene_dirty(desktop);
            return true;
        }
        mark_scene_dirty(desktop);
    }

    if (desktop->panel_visible && y < UDE_DESKTOP_TOP_PANEL_HEIGHT) {
        static const ude_desktop_action indicator_actions[UDE_DESKTOP_INDICATOR_COUNT] = {
            UDE_DESKTOP_ACTION_OPEN_SEARCH,
            UDE_DESKTOP_ACTION_OPEN_QUICK_SETTINGS,
            UDE_DESKTOP_ACTION_OPEN_CLIPBOARD,
        };
        desktop->start_menu_open = false;
        for (int idx = 0; idx < UDE_DESKTOP_INDICATOR_COUNT; idx++) {
            if (point_in_rect(x, y, top_indicator_rect(desktop, idx))) {
                desktop->open_menu_index = -1;
                ude_desktop_execute_action(desktop, indicator_actions[idx]);
                mark_scene_dirty(desktop);
                return true;
            }
        }
        if (point_in_rect(x, y, status_pill_rect(desktop))) {
            desktop->open_menu_index = -1;
            ude_desktop_execute_action(desktop, UDE_DESKTOP_ACTION_OPEN_CLOCK);
            mark_scene_dirty(desktop);
            return true;
        }
        for (int menu_index = 0; menu_index < UDE_TOP_MENU_COUNT; menu_index++) {
            if (point_in_rect(x, y, menu_button_rect(menu_index))) {
                desktop->open_menu_index =
                    (desktop->open_menu_index == menu_index) ? -1 : menu_index;
                mark_scene_dirty(desktop);
                return true;
            }
        }
        desktop->open_menu_index = -1;
        mark_scene_dirty(desktop);
        return true;
    }

    if (desktop->open_menu_index >= 0 || desktop->start_menu_open) {
        desktop->open_menu_index = -1;
        if (!point_in_rect(x, y, start_button_rect(desktop))) {
            desktop->start_menu_open = false;
        }
        mark_scene_dirty(desktop);
    }
    return false;
}

static bool handle_taskbar_click(ude_desktop *desktop, int x, int y)
{
    int bar_y = desktop->framebuffer->height - UDE_DESKTOP_TASKBAR_HEIGHT;

    if (!desktop->dock_visible) {
        return false;
    }
    if (y < bar_y) {
        return false;
    }

    if (point_in_rect(x, y, start_button_rect(desktop))) {
        /* The MATE-style panel's left button shows the desktop and opens the
         * application menu, matching the classic two-panel layout. */
        bool was_open = desktop->start_menu_open;
        ude_desktop_execute_action(desktop, UDE_DESKTOP_ACTION_SHOW_DESKTOP);
        desktop->start_menu_open = !was_open;
        desktop->open_menu_index = -1;
        desktop->context_menu_open = false;
        mark_scene_dirty(desktop);
        return true;
    }

    desktop->start_menu_open = false;

    {
        int win_slot = 0;
        int max_win_x = desktop->framebuffer->width - 136;
        ude_window *active = ude_wm_active_window(&desktop->window_manager);
        for (int idx = 0; idx < UDE_MAX_WINDOWS; idx++) {
            ude_window *win = &desktop->window_manager.windows[idx];
            ude_rect wbtn;
            if (!win->in_use) {
                continue;
            }
            if (!ude_wm_window_on_current_workspace(&desktop->window_manager, win)) {
                continue;
            }
            wbtn = taskbar_window_button_rect(desktop, win_slot++);
            if (wbtn.x + wbtn.width > max_win_x) {
                break;
            }
            if (!point_in_rect(x, y, wbtn)) {
                continue;
            }
            if (win == active && win->state != UDE_WINDOW_STATE_MINIMIZED) {
                start_window_anim(desktop, win->frame, wbtn);
                ude_wm_minimize_window(&desktop->window_manager, win);
            } else {
                ude_wm_restore_window(&desktop->window_manager, win);
                ude_wm_focus_window(&desktop->window_manager, win);
                start_window_anim(desktop, wbtn, win->frame);
            }
            mark_scene_dirty(desktop);
            return true;
        }
    }

    for (int ws = 0; ws < 4; ws++) {
        if (point_in_rect(x, y, workspace_pill_rect(desktop, ws))) {
            desktop->active_workspace = ws;
            ude_wm_switch_workspace(&desktop->window_manager, ws);
            mark_scene_dirty(desktop);
            return true;
        }
    }

    if (point_in_rect(x, y, trash_button_rect(desktop))) {
        ude_desktop_execute_action(desktop, UDE_DESKTOP_ACTION_OPEN_TRASH);
        mark_scene_dirty(desktop);
        return true;
    }

    mark_scene_dirty(desktop);
    return true;
}

static void desktop_process_lock_requests(ude_desktop *desktop)
{
    if (desktop->lock_submit_requested) {
        desktop->lock_submit_requested = false;
        if (ude_platform_authenticate(desktop->active_username, desktop->lock_password)) {
            desktop->lock_active = false;
            desktop->lock_password[0] = '\0';
            desktop->lock_error[0] = '\0';
            desktop->session.locked = false;
            desktop->session.locked_user[0] = '\0';
            desktop->last_activity_ms = ude_platform_ticks_milliseconds();
            fprintf(stderr, "REUNIX_SESSION_UNLOCKED user=%s\n", desktop->active_username);
        } else {
            memset(desktop->lock_password, 0, sizeof(desktop->lock_password));
            snprintf(desktop->lock_error, sizeof(desktop->lock_error),
                     "Incorrect password - session stays locked");
            fprintf(stderr, "REUNIX_SESSION_UNLOCK_DENIED user=%s\n",
                    desktop->active_username);
        }
        mark_scene_dirty(desktop);
    }
}

static bool handle_lock_event(ude_desktop *desktop, const ude_event *event)
{
    if (event->type == UDE_EVENT_MOUSE_MOVE) {
        int x = event->data.mouse.x;
        int y = event->data.mouse.y;

        if (x < 0) {
            x = 0;
        } else if (x >= desktop->framebuffer->width) {
            x = desktop->framebuffer->width - 1;
        }
        if (y < 0) {
            y = 0;
        } else if (y >= desktop->framebuffer->height) {
            y = desktop->framebuffer->height - 1;
        }
        desktop->pointer_x = x;
        desktop->pointer_y = y;
        mark_scene_dirty(desktop);
        return true;
    }
    if (event->type == UDE_EVENT_MOUSE_DOWN &&
        event->data.mouse.button == UDE_MOUSE_BUTTON_LEFT) {
        ude_rect card = lock_card_rect(desktop->framebuffer);

        if (point_in_rect(event->data.mouse.x, event->data.mouse.y, lock_unlock_rect(card))) {
            desktop->lock_submit_requested = true;
            desktop_process_lock_requests(desktop);
        }
        return true;
    }
    if (event->type == UDE_EVENT_KEY_DOWN) {
        int keycode = event->data.key.keycode;
        char character = event->data.key.character;
        size_t length = strlen(desktop->lock_password);

        if (keycode == UDE_KEY_ENTER) {
            desktop->lock_submit_requested = true;
        } else if (keycode == UDE_KEY_BACKSPACE) {
            if (length > 0) {
                desktop->lock_password[length - 1] = '\0';
            }
        } else if (keycode >= 32 && keycode < 127 && character >= 32 && character < 127 &&
                   length + 1 < sizeof(desktop->lock_password)) {
            desktop->lock_password[length] = character;
            desktop->lock_password[length + 1] = '\0';
        }
        if (!desktop->lock_submit_requested) {
            desktop->lock_error[0] = '\0';
        }
        mark_scene_dirty(desktop);
        desktop_process_lock_requests(desktop);
        return true;
    }
    return true;
}

bool ude_desktop_handle_event(ude_desktop *desktop, const ude_event *event)
{
    if (desktop == NULL || event == NULL) {
        return false;
    }

    if (event->type == UDE_EVENT_QUIT) {
        desktop->exit_requested = true;
        return true;
    }

    if (desktop->lock_active) {
        return handle_lock_event(desktop, event);
    }

    if (event->type == UDE_EVENT_KEY_DOWN || event->type == UDE_EVENT_KEY_UP ||
        event->type == UDE_EVENT_MOUSE_MOVE || event->type == UDE_EVENT_MOUSE_DOWN ||
        event->type == UDE_EVENT_MOUSE_UP || event->type == UDE_EVENT_MOUSE_WHEEL) {
        desktop->last_activity_ms = ude_platform_ticks_milliseconds();
    }

    if (event->type == UDE_EVENT_MOUSE_MOVE) {
        desktop->pointer_x = event->data.mouse.x;
        desktop->pointer_y = event->data.mouse.y;
        if (desktop->pointer_x < 0) {
            desktop->pointer_x = 0;
        }
        if (desktop->pointer_y < 0) {
            desktop->pointer_y = 0;
        }
        if (desktop->pointer_x >= desktop->framebuffer->width) {
            desktop->pointer_x = desktop->framebuffer->width - 1;
        }
        if (desktop->pointer_y >= desktop->framebuffer->height) {
            desktop->pointer_y = desktop->framebuffer->height - 1;
        }
        desktop->pointer_shape =
            (int)desktop_pointer_shape_at(desktop, desktop->pointer_x, desktop->pointer_y);

        if (desktop->dragging_widget_index >= 0 &&
            desktop->dragging_widget_index < desktop->widgets.count) {
            ude_widget *widget = &desktop->widgets.widgets[desktop->dragging_widget_index];
            ude_rect old_bounds = widget->bounds;
            ude_rect new_bounds;
            int dx = desktop->pointer_x - desktop->widget_press_x;
            int dy = desktop->pointer_y - desktop->widget_press_y;

            widget->bounds.x = desktop->pointer_x - desktop->widget_drag_offset_x;
            widget->bounds.y = desktop->pointer_y - desktop->widget_drag_offset_y;
            if (widget->bounds.x < 0) {
                widget->bounds.x = 0;
            }
            if (widget->bounds.y < UDE_DESKTOP_TOP_PANEL_HEIGHT) {
                widget->bounds.y = UDE_DESKTOP_TOP_PANEL_HEIGHT;
            }
            if (widget->bounds.x + widget->bounds.width > desktop->framebuffer->width) {
                widget->bounds.x = desktop->framebuffer->width - widget->bounds.width;
            }
            if (widget->bounds.y + widget->bounds.height >
                desktop->framebuffer->height - UDE_DESKTOP_TASKBAR_HEIGHT) {
                widget->bounds.y = desktop->framebuffer->height - UDE_DESKTOP_TASKBAR_HEIGHT -
                                   widget->bounds.height;
            }
            if (dx > 3 || dx < -3 || dy > 3 || dy < -3) {
                desktop->widget_moved = true;
            }
            new_bounds = widget->bounds;
            mark_rect_dirty(desktop,
                            ude_rect_make(old_bounds.x < new_bounds.x ? old_bounds.x : new_bounds.x,
                                          old_bounds.y < new_bounds.y ? old_bounds.y : new_bounds.y,
                                          (old_bounds.x + old_bounds.width >
                                                   new_bounds.x + new_bounds.width
                                               ? old_bounds.x + old_bounds.width
                                               : new_bounds.x + new_bounds.width) -
                                              (old_bounds.x < new_bounds.x ? old_bounds.x
                                                                           : new_bounds.x),
                                          (old_bounds.y + old_bounds.height >
                                                   new_bounds.y + new_bounds.height
                                               ? old_bounds.y + old_bounds.height
                                               : new_bounds.y + new_bounds.height) -
                                              (old_bounds.y < new_bounds.y ? old_bounds.y
                                                                           : new_bounds.y)));
            return true;
        }
        if (desktop->dragging_icon_index >= 0) {
            ude_desktop_icon *icon = &desktop->icons[desktop->dragging_icon_index];
            ude_rect old_b = icon->bounds;
            ude_rect new_b;
            int x0;
            int y0;
            int x1;
            int y1;
            icon->bounds.x = desktop->pointer_x - desktop->icon_drag_offset_x;
            icon->bounds.y = desktop->pointer_y - desktop->icon_drag_offset_y;
            new_b = icon->bounds;
            x0 = (old_b.x < new_b.x ? old_b.x : new_b.x) - 4;
            y0 = (old_b.y < new_b.y ? old_b.y : new_b.y) - 4;
            x1 = ((old_b.x + old_b.width) > (new_b.x + new_b.width)
                      ? (old_b.x + old_b.width)
                      : (new_b.x + new_b.width)) + 4;
            y1 = ((old_b.y + old_b.height) > (new_b.y + new_b.height)
                      ? (old_b.y + old_b.height)
                      : (new_b.y + new_b.height)) + 4;
            mark_rect_dirty(desktop, ude_rect_make(x0, y0, x1 - x0, y1 - y0));
            return true;
        }
        if (desktop->window_manager.drag_mode != UDE_WM_DRAG_NONE) {
            ude_window *drag_win = ude_wm_active_window(&desktop->window_manager);
            ude_rect old_f = drag_win != NULL ? drag_win->frame : ude_rect_make(0, 0, 0, 0);
            int prev_snap = desktop->drag_snap_preview;
            ude_wm_pointer_move(&desktop->window_manager, desktop->pointer_x, desktop->pointer_y);
            if (desktop->window_manager.drag_mode == UDE_WM_DRAG_MOVE) {
                if (desktop->pointer_x <= 12) {
                    desktop->drag_snap_preview = 1;
                } else if (desktop->pointer_x >= desktop->framebuffer->width - 12) {
                    desktop->drag_snap_preview = 2;
                } else if (desktop->pointer_y <= UDE_DESKTOP_TOP_PANEL_HEIGHT + 6) {
                    desktop->drag_snap_preview = 3;
                } else {
                    desktop->drag_snap_preview = 0;
                }
            } else {
                desktop->drag_snap_preview = 0;
            }
            if (desktop->drag_snap_preview != prev_snap || desktop->drag_snap_preview != 0 ||
                drag_win == NULL) {
                mark_scene_dirty(desktop);
            } else {
                ude_rect new_f = drag_win->frame;
                int x0 = (old_f.x < new_f.x ? old_f.x : new_f.x) - 4;
                int y0 = (old_f.y < new_f.y ? old_f.y : new_f.y) - 4;
                int x1 = ((old_f.x + old_f.width) > (new_f.x + new_f.width)
                              ? (old_f.x + old_f.width)
                              : (new_f.x + new_f.width)) + 4;
                int y1 = ((old_f.y + old_f.height) > (new_f.y + new_f.height)
                              ? (old_f.y + old_f.height)
                              : (new_f.y + new_f.height)) + 4;
                mark_rect_dirty(desktop, ude_rect_make(x0, y0, x1 - x0, y1 - y0));
            }
            return true;
        }
        if (desktop->open_menu_index >= 0 && desktop->open_menu_index < UDE_TOP_MENU_COUNT) {
            ude_rect r = menu_dropdown_rect(desktop->open_menu_index);
            if (point_in_rect(desktop->pointer_x, desktop->pointer_y, r)) {
                mark_rect_dirty(desktop, r);
            }
            return true;
        }
        if (desktop->start_menu_open) {
            ude_rect r = start_menu_rect(desktop);
            if (point_in_rect(desktop->pointer_x, desktop->pointer_y, r)) {
                mark_rect_dirty(desktop, r);
            }
            return true;
        }
        if (desktop->context_menu_open) {
            ude_rect r = context_menu_rect(desktop);
            if (point_in_rect(desktop->pointer_x, desktop->pointer_y, r)) {
                mark_rect_dirty(desktop, r);
            }
            return true;
        }
        if (desktop->taskbar_menu_open) {
            ude_rect r = taskbar_menu_rect(desktop);
            if (point_in_rect(desktop->pointer_x, desktop->pointer_y, r)) {
                mark_rect_dirty(desktop, r);
            }
            return true;
        }
        if (!desktop->login_active) {
            if (desktop->search_open || desktop->quick_settings_open || desktop->lock_active) {
#if defined(UDE_NUKLEAR_AVAILABLE)
                ude_nuklear_push_event(&desktop->nk, event);
#endif
                if (desktop->search_open) {
                    mark_rect_dirty(desktop, search_panel_rect(desktop->framebuffer));
                } else {
                    mark_scene_dirty(desktop);
                }
                return true;
            }
            ude_window *active = ude_wm_active_window(&desktop->window_manager);
            if (active != NULL && active->state != UDE_WINDOW_STATE_MINIMIZED &&
                active->handle_event != NULL &&
                ude_rect_contains(ude_wm_window_content_area(active), desktop->pointer_x,
                                  desktop->pointer_y)) {
                ude_event move_ev = ude_event_make_mouse(UDE_EVENT_MOUSE_MOVE, desktop->pointer_x,
                                                         desktop->pointer_y,
                                                         desktop->pointer_pressed
                                                             ? UDE_MOUSE_BUTTON_LEFT
                                                             : 0U);
                if (active->handle_event(active, &move_ev, active->application_context)) {
                    mark_rect_dirty(desktop, ude_wm_window_content_area(active));
                }
            }
        }
        return true;
    }

    if (desktop->login_active) {
        return handle_login_event(desktop, event);
    }

    if (event->type == UDE_EVENT_MOUSE_WHEEL) {
        ude_wm_hit hit = ude_wm_hit_test(&desktop->window_manager, event->data.mouse.x,
                                         event->data.mouse.y);
        ude_window *target = hit.window != NULL ? hit.window
                                                : ude_wm_active_window(&desktop->window_manager);
        if (target != NULL && target->state != UDE_WINDOW_STATE_MINIMIZED &&
            target->handle_event != NULL &&
            target->handle_event(target, event, target->application_context)) {
            if (target == ude_wm_active_window(&desktop->window_manager) &&
                !desktop->start_menu_open && !desktop->context_menu_open &&
                desktop->open_menu_index < 0) {
                mark_rect_dirty(desktop, ude_wm_window_content_area(target));
            } else {
                mark_scene_dirty(desktop);
            }
            return true;
        }
        return false;
    }

    if (event->type == UDE_EVENT_MOUSE_DOWN &&
        event->data.mouse.button == UDE_MOUSE_BUTTON_RIGHT) {
        int x = event->data.mouse.x;
        int y = event->data.mouse.y;
        ude_wm_hit hit = ude_wm_hit_test(&desktop->window_manager, x, y);

        desktop->pointer_x = x;
        desktop->pointer_y = y;
        desktop->open_menu_index = -1;
        desktop->start_menu_open = false;
        desktop->taskbar_menu_open = false;

        if (y >= desktop->framebuffer->height - UDE_DESKTOP_TASKBAR_HEIGHT) {
            int win_slot = 0;
            for (int idx = 0; idx < UDE_MAX_WINDOWS; idx++) {
                ude_window *win = &desktop->window_manager.windows[idx];
                if (!win->in_use) {
                    continue;
                }
                if (point_in_rect(x, y, taskbar_window_button_rect(desktop, win_slot++))) {
                    desktop->taskbar_menu_open = true;
                    desktop->taskbar_menu_window_id = win->identifier;
                    desktop->taskbar_menu_x = x;
                    desktop->taskbar_menu_y = y;
                    desktop->context_menu_open = false;
                    mark_scene_dirty(desktop);
                    return true;
                }
            }
            mark_scene_dirty(desktop);
            return true;
        }

        if (hit.window != NULL) {
            ude_wm_focus_window(&desktop->window_manager, hit.window);
            if (hit.region == UDE_WM_HIT_CONTENT) {
                if (hit.window->handle_event != NULL &&
                    hit.window->handle_event(hit.window, event, hit.window->application_context)) {
                    desktop->context_menu_open = false;
                    mark_scene_dirty(desktop);
                    return true;
                }
            } else {
                desktop->taskbar_menu_open = true;
                desktop->taskbar_menu_window_id = hit.window->identifier;
                desktop->taskbar_menu_x = x;
                desktop->taskbar_menu_y = y;
                desktop->context_menu_open = false;
                mark_scene_dirty(desktop);
                return true;
            }
        }

        if (y >= UDE_DESKTOP_TOP_PANEL_HEIGHT &&
            y < desktop->framebuffer->height - UDE_DESKTOP_TASKBAR_HEIGHT) {
            desktop->context_menu_icon_index = -1;
            if (desktop->show_desktop_icons) {
                for (int i = desktop->icon_count - 1; i >= 0; i--) {
                    if (point_in_rect(x, y, desktop->icons[i].bounds)) {
                        for (int j = 0; j < desktop->icon_count; j++) {
                            desktop->icons[j].selected = (j == i);
                        }
                        desktop->context_menu_icon_index = i;
                        break;
                    }
                }
            }
            desktop->start_menu_open = false;
            desktop->open_menu_index = -1;
            desktop->context_menu_open = true;
            desktop->context_menu_x = x;
            desktop->context_menu_y = y;
            mark_scene_dirty(desktop);
            return true;
        }
        return true;
    }

    if (event->type == UDE_EVENT_MOUSE_DOWN && event->data.mouse.button == UDE_MOUSE_BUTTON_LEFT) {
        int x = event->data.mouse.x;
        int y = event->data.mouse.y;

        desktop->pointer_x = x;
        desktop->pointer_y = y;
        desktop->pointer_pressed = true;
        desktop->notes_editing = false;

        if (desktop->switcher_open) {
            desktop->switcher_open = false;
            mark_scene_dirty(desktop);
            return true;
        }

        {
            ude_notification popup;
            if (ude_notifications_popup(&desktop->notifications,
                                        ude_platform_ticks_milliseconds(), &popup) &&
                point_in_rect(x, y, notification_popup_rect(desktop->framebuffer))) {
                desktop->notifications.popup_identifier = -1;
                ude_notifications_mark_all_read(&desktop->notifications);
                desktop->notification_center_open = true;
                mark_scene_dirty(desktop);
                return true;
            }
        }

        if (desktop->overview_open) {
            ude_rect panel = ude_rect_make(0, UDE_DESKTOP_TOP_PANEL_HEIGHT,
                                          desktop->framebuffer->width,
                                          desktop->framebuffer->height -
                                              UDE_DESKTOP_TOP_PANEL_HEIGHT -
                                              UDE_DESKTOP_TASKBAR_HEIGHT);
            int thumb_index = 0;

            for (int idx = 0; idx < UDE_MAX_WINDOWS; idx++) {
                ude_window *win = &desktop->window_manager.windows[idx];
                ude_rect thumb;

                if (!win->in_use || win->state == UDE_WINDOW_STATE_MINIMIZED) {
                    continue;
                }
                thumb = ude_rect_make(panel.x + 16 + thumb_index * 160, panel.y + 50, 150,
                                      100);
                thumb_index++;
                if (point_in_rect(x, y, thumb)) {
                    ude_wm_focus_window(&desktop->window_manager, win);
                    desktop->overview_open = false;
                    mark_scene_dirty(desktop);
                    return true;
                }
            }
            if (!point_in_rect(x, y, panel)) {
                desktop->overview_open = false;
                mark_scene_dirty(desktop);
            }
            return true;
        }

        if (desktop->search_open) {
            ude_rect sp = search_panel_rect(desktop->framebuffer);
            ude_rect close_btn = ude_rect_make(sp.x + sp.width - 62, sp.y + 8, 52, 22);
            int max_rows = (sp.height - 70 - 24) / 30;
            int row_count = desktop->krunner.count < max_rows ? desktop->krunner.count : max_rows;

            if (!point_in_rect(x, y, sp) || point_in_rect(x, y, close_btn)) {
                desktop->search_open = false;
                mark_scene_dirty(desktop);
                return true;
            }
            for (int index = 0; index < row_count; index++) {
                if (point_in_rect(x, y, search_result_rect(desktop->framebuffer, index))) {
                    ude_krunner_result result = desktop->krunner.results[index];
                    desktop_krunner_run(desktop, &result);
                    mark_scene_dirty(desktop);
                    return true;
                }
            }
            mark_rect_dirty(desktop, sp);
            return true;
        }

        if (desktop->quick_settings_open) {
            ude_rect panel = quick_settings_panel_rect(desktop->framebuffer);

            if (!point_in_rect(x, y, panel)) {
                desktop->quick_settings_open = false;
                mark_scene_dirty(desktop);
                return true;
            }
            for (int index = 0; index < 7; index++) {
                if (!point_in_rect(x, y, quick_settings_row_rect(panel, index))) {
                    continue;
                }
                switch (index) {
                case 0:
                    ude_desktop_set_theme(desktop,
                                          desktop->theme == ude_theme_by_name("High Contrast")
                                              ? ude_theme_dark()
                                              : ude_theme_by_name("High Contrast"));
                    desktop->high_contrast =
                        desktop->theme == ude_theme_by_name("High Contrast");
                    desktop_save_user_prefs(desktop);
                    break;
                case 1:
                    desktop->reduce_motion = !desktop->reduce_motion;
                    break;
                case 2:
                    desktop->night_light = !desktop->night_light;
                    mark_scene_dirty(desktop);
                    break;
                case 3:
                    ude_desktop_set_theme(desktop, ude_theme_cycle(desktop->theme, 1));
                    desktop_save_user_prefs(desktop);
                    break;
                case 4:
                    desktop->quick_settings_open = false;
                    desktop->settings_page = UDE_SETTINGS_PAGE_WIDGETS;
                    ude_desktop_execute_action(desktop, UDE_DESKTOP_ACTION_OPEN_SETTINGS);
                    mark_scene_dirty(desktop);
                    break;
                case 5:
                    desktop->quick_settings_open = false;
                    ude_desktop_execute_action(desktop, UDE_DESKTOP_ACTION_OPEN_SETTINGS);
                    mark_scene_dirty(desktop);
                    break;
                default:
                    desktop->quick_settings_open = false;
                    mark_scene_dirty(desktop);
                    break;
                }
                return true;
            }
            return true;
        }

        if (desktop->notification_center_open) {
            ude_rect panel = notification_panel_rect(desktop->framebuffer);

            if (!point_in_rect(x, y, panel)) {
                desktop->notification_center_open = false;
                mark_scene_dirty(desktop);
                return true;
            }
            for (int index = 0; index < 3; index++) {
                if (!point_in_rect(x, y, notification_control_rect(panel, index))) {
                    continue;
                }
                if (index == 0) {
                    ude_notifications_mark_all_read(&desktop->notifications);
                } else if (index == 1) {
                    ude_notifications_clear(&desktop->notifications);
                } else {
                    desktop->notifications.do_not_disturb =
                        !desktop->notifications.do_not_disturb;
                }
                mark_rect_dirty(desktop, panel);
                return true;
            }
            for (int row = 0; row < desktop->notifications.count && row < 8; row++) {
                if (point_in_rect(x, y, notification_item_rect(panel, row))) {
                    int item = desktop->notifications.count - 1 - row;
                    int identifier = desktop->notifications.items[item].identifier;
                    ude_notifications_dismiss(&desktop->notifications, identifier);
                    mark_rect_dirty(desktop, panel);
                    return true;
                }
            }
            return true;
        }

        if (desktop->clipboard_open) {
            ude_rect panel = clipboard_panel_rect(desktop->framebuffer);

            if (!point_in_rect(x, y, panel)) {
                desktop->clipboard_open = false;
                mark_scene_dirty(desktop);
                return true;
            }
            for (int index = 0; index < ude_clipboard_history_count() && index < 14; index++) {
                if (point_in_rect(x, y, clipboard_item_rect(panel, index))) {
                    (void)ude_clipboard_history_activate(index);
                    desktop->clipboard_open = false;
                    mark_scene_dirty(desktop);
                    return true;
                }
            }
            return true;
        }

        if (handle_popup_menus_click(desktop, x, y)) {
            return true;
        }
        if (handle_taskbar_click(desktop, x, y)) {
            return true;
        }

        {
            ude_wm_hit hit = ude_wm_hit_test(&desktop->window_manager, x, y);
            if (hit.window != NULL) {
                ude_rect old_f = hit.window->frame;
                int hit_reg = hit.region;
                if (hit_reg == UDE_WM_HIT_CLOSE_BUTTON) {
                    start_window_anim(desktop, old_f,
                                      ude_rect_make(old_f.x + old_f.width / 2 - 16,
                                                    old_f.y + old_f.height / 2 - 12, 32, 24));
                } else if (hit_reg == UDE_WM_HIT_MINIMIZE_BUTTON) {
                    start_window_anim(desktop, old_f,
                                      ude_rect_make(old_f.x + old_f.width / 2 - 48,
                                                    desktop->framebuffer->height - UDE_DESKTOP_TASKBAR_HEIGHT,
                                                    96, 24));
                }
                if (!ude_wm_pointer_press(&desktop->window_manager, x, y,
                                          event->data.mouse.button) &&
                    hit_reg == UDE_WM_HIT_CONTENT && hit.window->handle_event != NULL) {
                    hit.window->handle_event(hit.window, event, hit.window->application_context);
                } else if (hit_reg == UDE_WM_HIT_MAXIMIZE_BUTTON && hit.window->in_use) {
                    start_window_anim(desktop, old_f, hit.window->frame);
                }
                mark_scene_dirty(desktop);
                return true;
            }
        }

        {
            const ude_widget *widget = ude_widgets_at_point(&desktop->widgets, x, y);
            if (widget != NULL && !desktop->start_menu_open && !desktop->context_menu_open &&
                desktop->open_menu_index < 0 && !desktop->quick_settings_open &&
                !desktop->notification_center_open && !desktop->clipboard_open &&
                !desktop->overview_open && !desktop->lock_active) {
                int widget_index = (int)(widget - desktop->widgets.widgets);
                desktop->dragging_widget_index = widget_index;
                desktop->widget_drag_offset_x = x - widget->bounds.x;
                desktop->widget_drag_offset_y = y - widget->bounds.y;
                desktop->widget_press_x = x;
                desktop->widget_press_y = y;
                desktop->widget_moved = false;
                for (int idx = 0; idx < desktop->icon_count; idx++) {
                    desktop->icons[idx].selected = false;
                }
                mark_scene_dirty(desktop);
                return true;
            }
        }

        for (int idx = 0; idx < desktop->icon_count; idx++) {
            desktop->icons[idx].selected = false;
        }
        if (desktop->show_desktop_icons) {
            for (int idx = desktop->icon_count - 1; idx >= 0; idx--) {
                if (point_in_rect(x, y, desktop->icons[idx].bounds)) {
                    uint64_t now = ude_platform_ticks_milliseconds();
                    desktop->icons[idx].selected = true;
                    desktop->dragging_icon_index = idx;
                    desktop->icon_drag_offset_x = x - desktop->icons[idx].bounds.x;
                    desktop->icon_drag_offset_y = y - desktop->icons[idx].bounds.y;

                    if (desktop->last_clicked_icon_index == idx &&
                        (now - desktop->last_icon_click_ms) <= UDE_DOUBLE_CLICK_MS) {
                        ude_desktop_execute_action(desktop, desktop->icons[idx].action);
                        desktop->last_clicked_icon_index = -1;
                        desktop->dragging_icon_index = -1;
                    } else {
                        desktop->last_clicked_icon_index = idx;
                        desktop->last_icon_click_ms = now;
                    }
                    mark_scene_dirty(desktop);
                    return true;
                }
            }
        }
        mark_scene_dirty(desktop);
        return true;
    }

    if (event->type == UDE_EVENT_MOUSE_UP) {
        if (desktop->dragging_widget_index >= 0 &&
            desktop->dragging_widget_index < desktop->widgets.count) {
            int widget_index = desktop->dragging_widget_index;
            bool moved = desktop->widget_moved;

            desktop->dragging_widget_index = -1;
            desktop->widget_moved = false;
            desktop->pointer_pressed = false;
            if (!moved) {
                (void)activate_desktop_widget(desktop,
                                             desktop->widgets.widgets[widget_index].kind);
            } else {
                mark_scene_dirty(desktop);
            }
            return true;
        }
        bool was_dragging = desktop->dragging_icon_index >= 0 ||
                            desktop->window_manager.drag_mode != UDE_WM_DRAG_NONE;
        int snap_mode = desktop->drag_snap_preview;
        bool was_move = desktop->window_manager.drag_mode == UDE_WM_DRAG_MOVE;
        desktop->pointer_pressed = false;
        desktop->dragging_icon_index = -1;
        desktop->drag_snap_preview = 0;
        ude_wm_pointer_release(&desktop->window_manager);
        if (was_move && snap_mode != 0) {
            ude_window *active = ude_wm_active_window(&desktop->window_manager);
            if (active != NULL) {
                if (snap_mode == 1) {
                    ude_wm_snap_window(&desktop->window_manager, active, UDE_WM_SNAP_LEFT);
                } else if (snap_mode == 2) {
                    ude_wm_snap_window(&desktop->window_manager, active, UDE_WM_SNAP_RIGHT);
                } else if (snap_mode == 3) {
                    ude_wm_maximize_window(&desktop->window_manager, active);
                }
            }
            mark_scene_dirty(desktop);
        }
        if (desktop->search_open || desktop->quick_settings_open || desktop->lock_active) {
#if defined(UDE_NUKLEAR_AVAILABLE)
            ude_nuklear_push_event(&desktop->nk, event);
#endif
            mark_scene_dirty(desktop);
            return true;
        }
        {
            ude_window *active = ude_wm_active_window(&desktop->window_manager);
            if (active != NULL && active->state != UDE_WINDOW_STATE_MINIMIZED &&
                active->handle_event != NULL &&
                ude_rect_contains(ude_wm_window_content_area(active), event->data.mouse.x,
                                  event->data.mouse.y)) {
                active->handle_event(active, event, active->application_context);
                mark_rect_dirty(desktop, ude_wm_window_content_area(active));
            }
        }
        if (was_dragging) {
            mark_scene_dirty(desktop);
        }
        return true;
    }

    if (event->type == UDE_EVENT_KEY_DOWN || event->type == UDE_EVENT_KEY_UP) {
        if (event->type == UDE_EVENT_KEY_DOWN &&
            event->data.key.keycode == UDE_KEY_ESCAPE) {
            if (desktop->overview_open) {
                desktop->overview_open = false;
                mark_scene_dirty(desktop);
                return true;
            }
            if (desktop->quick_settings_open) {
                desktop->quick_settings_open = false;
                mark_scene_dirty(desktop);
                return true;
            }
            if (desktop->notification_center_open) {
                desktop->notification_center_open = false;
                mark_scene_dirty(desktop);
                return true;
            }
            if (desktop->clipboard_open) {
                desktop->clipboard_open = false;
                mark_scene_dirty(desktop);
                return true;
            }
            if (desktop->start_menu_open || desktop->context_menu_open ||
                desktop->open_menu_index >= 0 || desktop->taskbar_menu_open) {
                desktop->start_menu_open = false;
                desktop->context_menu_open = false;
                desktop->open_menu_index = -1;
                desktop->taskbar_menu_open = false;
                mark_scene_dirty(desktop);
                return true;
            }
        }
        if (desktop->switcher_open && event->type == UDE_EVENT_KEY_DOWN) {
            int keycode = event->data.key.keycode;
            uint32_t modifiers = event->data.key.modifiers;

            if (keycode == UDE_KEY_ESCAPE || keycode == UDE_KEY_ENTER) {
                desktop->switcher_open = false;
            } else if (keycode == UDE_KEY_TAB && desktop->switcher_count > 0) {
                int direction = (modifiers & UDE_MODIFIER_SHIFT) != 0 ? -1 : 1;
                ude_window *target;

                desktop->switcher_index = (desktop->switcher_index + direction +
                                           desktop->switcher_count) % desktop->switcher_count;
                target = find_window_by_id(&desktop->window_manager,
                                           desktop->switcher_window_ids[desktop->switcher_index]);
                if (target != NULL) {
                    if (target->state == UDE_WINDOW_STATE_MINIMIZED) {
                        ude_wm_restore_window(&desktop->window_manager, target);
                    }
                    ude_wm_focus_window(&desktop->window_manager, target);
                }
            }
            mark_scene_dirty(desktop);
            return true;
        }
        if (desktop->search_open && event->type == UDE_EVENT_KEY_DOWN) {
            int kc = event->data.key.keycode;
            char ch = event->data.key.character;
            if (kc == UDE_KEY_ESCAPE) {
                desktop->search_open = false;
                mark_scene_dirty(desktop);
                return true;
            }
            if (kc == UDE_KEY_ENTER) {
                ude_krunner_result result;
                const ude_krunner_result *selected = ude_krunner_selected(&desktop->krunner);
                if (selected != NULL) {
                    result = *selected;
                    desktop_krunner_run(desktop, &result);
                    mark_scene_dirty(desktop);
                }
                return true;
            }
            if (kc == UDE_KEY_UP || kc == UDE_KEY_DOWN) {
                if (ude_krunner_move_selection(&desktop->krunner,
                                               kc == UDE_KEY_DOWN ? 1 : -1))
                    mark_rect_dirty(desktop, search_panel_rect(desktop->framebuffer));
                return true;
            }
            if (kc == UDE_KEY_BACKSPACE) {
                size_t len = strlen(desktop->search_query);
                if (len > 0)
                    desktop->search_query[len - 1] = '\0';
                desktop_krunner_refresh(desktop);
                mark_rect_dirty(desktop, search_panel_rect(desktop->framebuffer));
                return true;
            }
            if (ch >= 32 && ch < 127) {
                size_t len = strlen(desktop->search_query);
                if (len + 1 < sizeof(desktop->search_query)) {
                    desktop->search_query[len] = ch;
                    desktop->search_query[len + 1] = '\0';
                }
                desktop_krunner_refresh(desktop);
                mark_rect_dirty(desktop, search_panel_rect(desktop->framebuffer));
                return true;
            }
        }
        if (desktop->start_menu_open && event->type == UDE_EVENT_KEY_DOWN) {
            int kc = event->data.key.keycode;
            char ch = event->data.key.character;

            if (kc == UDE_KEY_BACKSPACE) {
                size_t len = strlen(desktop->launcher_query);
                if (len > 0)
                    desktop->launcher_query[len - 1] = '\0';
                desktop->launcher_selected = 0;
                mark_rect_dirty(desktop, start_menu_rect(desktop));
                return true;
            }
            if (kc == UDE_KEY_ENTER) {
                ude_kde_launcher_entry entries[UDE_KDE_LAUNCHER_MAX_ITEMS];
                int count;

                desktop_launcher_clamp_selection(desktop);
                count = desktop_launcher_entries(desktop, entries, UDE_KDE_LAUNCHER_MAX_ITEMS);
                if (count > 0) {
                    desktop->start_menu_open = false;
                    ude_desktop_execute_action(desktop, entries[desktop->launcher_selected].action);
                    mark_scene_dirty(desktop);
                }
                return true;
            }
            if (kc == UDE_KEY_DOWN || kc == UDE_KEY_UP) {
                ude_kde_launcher_entry entries[UDE_KDE_LAUNCHER_MAX_ITEMS];
                int count = desktop_launcher_entries(desktop, entries, UDE_KDE_LAUNCHER_MAX_ITEMS);

                if (count > 0) {
                    desktop->launcher_selected += (kc == UDE_KEY_DOWN) ? 1 : -1;
                    if (desktop->launcher_selected < 0)
                        desktop->launcher_selected = count - 1;
                    if (desktop->launcher_selected >= count)
                        desktop->launcher_selected = 0;
                    mark_rect_dirty(desktop, start_menu_rect(desktop));
                }
                return true;
            }
            if (ch >= 32 && ch < 127) {
                size_t len = strlen(desktop->launcher_query);
                if (len + 1 < sizeof(desktop->launcher_query)) {
                    desktop->launcher_query[len] = ch;
                    desktop->launcher_query[len + 1] = '\0';
                }
                desktop->launcher_selected = 0;
                mark_rect_dirty(desktop, start_menu_rect(desktop));
                return true;
            }
        }
        if (desktop->notes_editing && event->type == UDE_EVENT_KEY_DOWN) {
            int keycode = event->data.key.keycode;
            char character = event->data.key.character;
            size_t length = strlen(desktop->desktop_note);

            if (keycode == UDE_KEY_ESCAPE) {
                desktop->notes_editing = false;
            } else if (keycode == UDE_KEY_BACKSPACE) {
                if (length > 0) {
                    desktop->desktop_note[length - 1] = '\0';
                }
            } else if (keycode == UDE_KEY_ENTER) {
                if (length + 2 < sizeof(desktop->desktop_note)) {
                    desktop->desktop_note[length] = '\n';
                    desktop->desktop_note[length + 1] = '\0';
                }
            } else if (character >= 32 && character < 127) {
                if (length + 2 < sizeof(desktop->desktop_note)) {
                    desktop->desktop_note[length] = character;
                    desktop->desktop_note[length + 1] = '\0';
                }
            }
            mark_scene_dirty(desktop);
            return true;
        }
        /* Global keyboard shortcuts apply even while a window is focused. */
        if (event->type == UDE_EVENT_KEY_DOWN && !desktop->login_active &&
            !desktop->lock_active) {
            ude_desktop_action shortcut_action;
            if (ude_shortcuts_match(&desktop->shortcuts, event, &shortcut_action)) {
                ude_desktop_execute_action(desktop, shortcut_action);
                mark_scene_dirty(desktop);
                return true;
            }
        }
        ude_window *active = ude_wm_active_window(&desktop->window_manager);
        if (active != NULL && active->handle_event != NULL) {
            bool handled = active->handle_event(active, event, active->application_context);
            if (handled) {
                if (!desktop->login_active && !desktop->start_menu_open &&
                    !desktop->context_menu_open && desktop->open_menu_index < 0 &&
                    active->state != UDE_WINDOW_STATE_MINIMIZED && active->draw != NULL) {
                    mark_rect_dirty(desktop, ude_wm_window_content_area(active));
                } else {
                    mark_scene_dirty(desktop);
                }
            }
            return handled;
        }

    }

    /*
     * After processing events, process lock screen button actions.
     */
    desktop_process_lock_requests(desktop);
    if (desktop->quick_settings_close_requested) {
        desktop->quick_settings_close_requested = false;
        desktop->quick_settings_open = false;
        mark_scene_dirty(desktop);
    }

    return false;
}

void ude_desktop_tick(ude_desktop *desktop)
{
    ude_desktop_tick_at(desktop, ude_platform_ticks_milliseconds());
}

void ude_desktop_tick_at(ude_desktop *desktop, uint64_t now)
{
    if (!desktop->lock_active && !desktop->login_active &&
        desktop->auto_lock_minutes > 0) {
        uint64_t timeout_ms = (uint64_t)desktop->auto_lock_minutes * 60000ULL;

        if (now >= desktop->last_activity_ms &&
            now - desktop->last_activity_ms >= timeout_ms) {
            fprintf(stderr, "REUNIX_SESSION_AUTOLOCK user=%s minutes=%d\n",
                    desktop->active_username, desktop->auto_lock_minutes);
            ude_desktop_execute_action(desktop, UDE_DESKTOP_ACTION_LOCK_SESSION);
        }
    }
    if (umonitor_tick_window(now)) {
        ude_window *mon = ude_wm_window_by_title(&desktop->window_manager,
                                                "UMonitor - System Monitor");
        if (mon != NULL && mon == ude_wm_active_window(&desktop->window_manager) &&
            mon->state != UDE_WINDOW_STATE_MINIMIZED && !desktop->login_active) {
            mark_rect_dirty(desktop, ude_wm_window_content_area(mon));
        } else {
            mark_scene_dirty(desktop);
        }
    }
    if (ude_terminal_window_pump_all() > 0) {
        ude_window *active = ude_wm_active_window(&desktop->window_manager);
        if (active != NULL && active->kind == UDE_WINDOW_KIND_TERMINAL &&
            active->state != UDE_WINDOW_STATE_MINIMIZED && !desktop->login_active &&
            !desktop->start_menu_open && !desktop->context_menu_open &&
            desktop->open_menu_index < 0) {
            mark_rect_dirty(desktop, ude_wm_window_content_area(active));
        } else {
            mark_scene_dirty(desktop);
        }
    }
    for (int index = 0; index < UDE_MAX_WINDOWS; index++) {
        ude_window *window = &desktop->window_manager.windows[index];

        if (!window->in_use || window->tick == NULL ||
            window->state == UDE_WINDOW_STATE_MINIMIZED || window->workspace_hidden) {
            continue;
        }
        if (!window->tick(window, now, window->application_context)) {
            continue;
        }
        if (window == ude_wm_active_window(&desktop->window_manager) && !desktop->login_active &&
            !desktop->start_menu_open && !desktop->context_menu_open &&
            desktop->open_menu_index < 0) {
            mark_rect_dirty(desktop, ude_wm_window_content_area(window));
        } else {
            mark_scene_dirty(desktop);
        }
    }
    if (now - desktop->last_clock_update_ms >= 1000U) {
        char next_clock[16];
        format_display_clock(desktop, next_clock, sizeof(next_clock));
        desktop->last_clock_update_ms = now;
        if (strcmp(next_clock, desktop->clock_text) != 0) {
            snprintf(desktop->clock_text, sizeof(desktop->clock_text), "%s", next_clock);
            if (!desktop->login_active && desktop->open_menu_index < 0) {
                mark_rect_dirty(desktop, ude_rect_make(0, 0, desktop->framebuffer->width,
                                                       UDE_DESKTOP_TOP_PANEL_HEIGHT));
            } else {
                mark_scene_dirty(desktop);
            }
            if (ude_widgets_is_enabled(&desktop->widgets, UDE_WIDGET_CLOCK)) {
                const ude_widget *clock_widget =
                    ude_widgets_find(&desktop->widgets, UDE_WIDGET_CLOCK);
                if (clock_widget != NULL) {
                    mark_rect_dirty(desktop, clock_widget->bounds);
                }
            }
        }
    }
    if (desktop->notifications.popup_identifier >= 0) {
        int previous_popup = desktop->notifications.popup_identifier;
        ude_notifications_tick(&desktop->notifications, now);
        if (desktop->notifications.popup_identifier != previous_popup) {
            mark_scene_dirty(desktop);
        }
    }
}

void ude_desktop_render(ude_desktop *desktop)
{
    desktop->frame_partial = desktop->has_dirty_rect && !desktop->dirty_full;
    if (desktop->frame_partial) {
        desktop->frame_dirty_rect = desktop->dirty_rect;
    }
    if (desktop->frame_partial && !desktop->login_active &&
        !desktop->start_menu_open && !desktop->context_menu_open &&
        desktop->open_menu_index < 0) {
        ude_window *active = ude_wm_active_window(&desktop->window_manager);
        if (desktop->dirty_rect.y + desktop->dirty_rect.height <= UDE_DESKTOP_TOP_PANEL_HEIGHT) {
            draw_top_panel(desktop, desktop->framebuffer);
            return;
        }
        if (active != NULL && active->state != UDE_WINDOW_STATE_MINIMIZED &&
            active->draw != NULL) {
            ude_rect content = ude_wm_window_content_area(active);
            if (desktop->dirty_rect.x >= content.x && desktop->dirty_rect.y >= content.y &&
                desktop->dirty_rect.x + desktop->dirty_rect.width <= content.x + content.width &&
                desktop->dirty_rect.y + desktop->dirty_rect.height <=
                    content.y + content.height) {
                active->draw(active, desktop->framebuffer, content, active->application_context);
                return;
            }
        }
    }
    if (desktop->frame_partial) {
        ude_compositor_set_clip(&desktop->compositor, desktop->frame_dirty_rect);
    } else {
        ude_compositor_set_clip(&desktop->compositor, ude_rect_make(0, 0, 0, 0));
    }
    ude_compositor_render(&desktop->compositor);

    if (desktop->night_light) {
        ude_fb_blend_rect(desktop->framebuffer,
                          ude_rect_make(0, 0, desktop->framebuffer->width,
                                        desktop->framebuffer->height),
                          (ude_color){255, 170, 80}, 34U);
    }
}
