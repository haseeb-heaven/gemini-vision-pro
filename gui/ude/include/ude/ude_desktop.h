/* ReUnix project code; not part of original AT&T Bell Labs Unix V7. */

#ifndef UDE_DESKTOP_H
#define UDE_DESKTOP_H

#include <stdbool.h>
#include <stdint.h>

#include "ude/ude_actions.h"
#include "ude/ude_clipboard.h"
#include "ude/ude_compositor.h"
#include "ude/ude_cursor.h"
#include "ude/ude_devices.h"
#include "ude/ude_event.h"
#include "ude/ude_fb.h"
#include "ude/ude_icons.h"
#include "ude/ude_kde.h"
#include "ude/ude_monitor.h"
#include "ude/ude_notification.h"
#include "ude/ude_search.h"
#include "ude/ude_session.h"
#include "ude/ude_settings.h"
#include "ude/ude_nuklear.h"
#include "ude/ude_shortcut.h"
#include "ude/ude_theme.h"
#include "ude/ude_widgets.h"
#include "ude/ude_wm.h"

#define UDE_DESKTOP_MAX_ICONS 16
#define UDE_DESKTOP_MAX_USERS 4
#define UDE_DESKTOP_ICON_LABEL_CAPACITY 32
#define UDE_DESKTOP_TOP_PANEL_HEIGHT 28
#define UDE_DESKTOP_TASKBAR_HEIGHT 34

typedef struct ude_user_account {
    char username[32];
    bool is_admin;
} ude_user_account;

typedef struct ude_desktop_icon {
    char label[UDE_DESKTOP_ICON_LABEL_CAPACITY];
    ude_rect bounds;
    ude_desktop_action action;
    ude_color badge_color;
    const char *badge_glyph;
    bool selected;
} ude_desktop_icon;

typedef struct ude_desktop {
    ude_framebuffer *framebuffer;
    ude_nuklear nk;
    ude_window_manager window_manager;
    ude_compositor compositor;
    const ude_theme *theme;
    ude_desktop_icon icons[UDE_DESKTOP_MAX_ICONS];
    int icon_count;
    int dragging_icon_index;
    int icon_drag_offset_x;
    int icon_drag_offset_y;
    int last_clicked_icon_index;
    uint64_t last_icon_click_ms;
    int dragging_widget_index;
    int widget_drag_offset_x;
    int widget_drag_offset_y;
    int widget_press_x;
    int widget_press_y;
    bool widget_moved;
    bool notes_editing;
    char desktop_note[192];
    int open_menu_index;
    bool start_menu_open;
    int launcher_category;
    char launcher_query[64];
    int launcher_selected;
    bool context_menu_open;
    int context_menu_x;
    int context_menu_y;
    int context_menu_icon_index;
    bool taskbar_menu_open;
    int taskbar_menu_x;
    int taskbar_menu_y;
    int taskbar_menu_window_id;
    int drag_snap_preview;
    bool show_desktop_icons;
    bool clock_24h;
    int pointer_speed;
    bool skip_software_cursor;
    bool scene_dirty;
    bool dirty_full;
    bool has_dirty_rect;
    ude_rect dirty_rect;
    bool frame_partial;
    ude_rect frame_dirty_rect;
    bool session_ready;
    char trash_directory[256];
    int pointer_x;
    int pointer_y;
    int pointer_shape;
    bool pointer_pressed;
    bool exit_requested;
    bool screenshot_requested;
    int screenshot_counter;
    char screenshot_status[256];
    char working_directory[256];
    char clock_text[16];
    uint64_t last_clock_update_ms;
    bool login_active;
    bool login_setup_mode;
    int login_active_field;
    char login_username[32];
    char login_password[32];
    char setup_root_password[32];
    ude_user_account users[UDE_DESKTOP_MAX_USERS];
    int user_count;
    char active_username[32];
    char login_error[64];
    int auto_lock_minutes;
    uint64_t last_activity_ms;
    bool logout_requested;

    ude_settings settings;
    ude_notification_center notifications;
    ude_shortcut_table shortcuts;
    ude_session session;
    ude_recent_files recent;
    ude_device_registry devices;
    ude_display_layout displays;
    ude_widget_registry widgets;
    const ude_icon_theme *icon_theme;
    bool overview_open;
    bool quick_settings_open;
    bool quick_settings_close_requested;
    bool notification_center_open;
    bool clipboard_open;
    bool search_open;
    bool switcher_open;
    int switcher_index;
    int switcher_window_ids[UDE_MAX_WINDOWS];
    int switcher_count;
    bool lock_active;
    char lock_password[32];
    char lock_error[48];
    bool lock_submit_requested;
    char search_query[64];
    ude_search_state search_results;
    ude_krunner_state krunner;
    int clipboard_index;
    bool panel_visible;
    bool dock_visible;
    bool high_contrast;
    bool reduce_motion;
    bool night_light;
    int text_scale;
    int active_monitor;
    int active_workspace;
    bool session_restored;
    int settings_page;
    int wallpaper_index;
    bool anim_active;
    ude_rect anim_from;
    ude_rect anim_to;
    ude_rect anim_prev;
    int anim_frame;
    int anim_total_frames;
} ude_desktop;

void ude_desktop_init(ude_desktop *desktop, ude_framebuffer *framebuffer,
                      const char *working_directory);
void ude_desktop_set_accounts(ude_desktop *desktop, const ude_user_account *accounts, int count);
void ude_desktop_begin_login(ude_desktop *desktop, bool setup_mode);
void ude_desktop_start_session(ude_desktop *desktop, const char *username);
void ude_desktop_set_theme(ude_desktop *desktop, const ude_theme *theme);
void ude_desktop_set_wallpaper(ude_desktop *desktop, int index);
const char *ude_desktop_wallpaper_name(int index);
bool ude_desktop_handle_event(ude_desktop *desktop, const ude_event *event);
void ude_desktop_tick(ude_desktop *desktop);
void ude_desktop_tick_at(ude_desktop *desktop, uint64_t now_ms);
void ude_desktop_render(ude_desktop *desktop);
bool ude_desktop_execute_action(ude_desktop *desktop, ude_desktop_action action);
bool ude_desktop_request_screenshot(ude_desktop *desktop);
const char *ude_desktop_screenshot_status(const ude_desktop *desktop);
bool ude_desktop_process_screenshot(ude_desktop *desktop);

/* Panel indicator indices for ude_desktop_indicator_rect(). */
#define UDE_DESKTOP_INDICATOR_SEARCH 0
#define UDE_DESKTOP_INDICATOR_QUICK_SETTINGS 1
#define UDE_DESKTOP_INDICATOR_CLIPBOARD 2
#define UDE_DESKTOP_INDICATOR_COUNT 3

/* Screen rectangle of a top panel status indicator (search, quick settings, clipboard). */
ude_rect ude_desktop_indicator_rect(const ude_desktop *desktop, int index);

#endif
