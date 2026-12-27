/* ReUnix project code; not part of original Research Unix V7. */

#include <stdio.h>
#include <string.h>

#include "test_harness.h"
#include "ude/UApps.h"
#include "ude/UEditor.h"
#include "ude/UFiles.h"
#include "ude/UTerminal.h"
#include "ude/ude_catalog.h"
#include "ude/ude_desktop.h"
#include "ude/ude_fb.h"
#include "ude/ude_kde.h"
#include "ude/ude_shortcut.h"
#include "ude/ude_theme.h"

#ifndef UDE_TEST_OUTPUT_DIR
#define UDE_TEST_OUTPUT_DIR "."
#endif

static void kde_click(ude_desktop *desktop, int x, int y)
{
    ude_event event = ude_event_make_mouse(UDE_EVENT_MOUSE_DOWN, x, y, UDE_MOUSE_BUTTON_LEFT);

    UDE_CHECK(ude_desktop_handle_event(desktop, &event));
    event = ude_event_make_mouse(UDE_EVENT_MOUSE_UP, x, y, UDE_MOUSE_BUTTON_LEFT);
    ude_desktop_handle_event(desktop, &event);
}

static void kde_type_text(ude_desktop *desktop, const char *text)
{
    for (const char *cursor = text; *cursor != '\0'; cursor++) {
        ude_event event = ude_event_make_key(UDE_EVENT_KEY_DOWN, *cursor, *cursor, 0);

        UDE_CHECK(ude_desktop_handle_event(desktop, &event));
    }
}

static ude_rect kde_kickoff_rect(const ude_framebuffer *framebuffer)
{
    return ude_rect_make(8, framebuffer->height - UDE_DESKTOP_TASKBAR_HEIGHT - 392, 460, 392);
}

static void test_breeze_theme(void)
{
    const ude_theme *dark = ude_theme_breeze_dark();
    const ude_theme *light = ude_theme_breeze_light();
    ude_color accent = ude_theme_breeze_accent();
    ude_framebuffer framebuffer;
    ude_desktop desktop;

    UDE_CHECK(dark != NULL && light != NULL);
    UDE_CHECK(strcmp(dark->name, "Breeze Dark") == 0);
    UDE_CHECK(strcmp(light->name, "Breeze") == 0);
    UDE_CHECK(ude_theme_is_dark(dark));
    UDE_CHECK(!ude_theme_is_dark(light));
    UDE_CHECK_EQUAL_INT(61, accent.red);
    UDE_CHECK_EQUAL_INT(174, accent.green);
    UDE_CHECK_EQUAL_INT(233, accent.blue);
    UDE_CHECK_EQUAL_INT(61, dark->accent.red);
    UDE_CHECK_EQUAL_INT(174, dark->accent.green);
    UDE_CHECK_EQUAL_INT(233, dark->accent.blue);
    UDE_CHECK_EQUAL_INT(61, light->accent.red);
    UDE_CHECK_EQUAL_INT(174, light->accent.green);
    UDE_CHECK_EQUAL_INT(233, light->accent.blue);
    UDE_CHECK(dark->corner_radius > 0);
    UDE_CHECK(light->corner_radius > 0);
    UDE_CHECK(dark->title_height > 0 && dark->panel_height > 0);

    /* Historical UDE defaults stay intact for existing callers. */
    UDE_CHECK(strcmp(ude_theme_dark()->name, "Midnight") == 0);
    UDE_CHECK(strcmp(ude_theme_light()->name, "Paper") == 0);

    UDE_CHECK(ude_fb_create(&framebuffer, 640, 480, UDE_PIXEL_FORMAT_RGB888));
    ude_desktop_init(&desktop, &framebuffer, ".");

    /* The MATE-style desktop defaults to the light Paper palette. */
    UDE_CHECK(desktop.theme == ude_theme_light());
    UDE_CHECK(desktop.window_manager.theme == ude_theme_light());
    UDE_CHECK(desktop.compositor.theme == ude_theme_light());

    ude_apps_reset();
    ude_editor_window_reset();
    ude_terminal_window_reset();
    ude_fileman_window_reset();
    ude_fb_destroy(&framebuffer);
}

static void test_kickoff_launcher(void)
{
    ude_kde_launcher_entry entries[UDE_KDE_LAUNCHER_MAX_ITEMS];
    int count;

    UDE_CHECK_EQUAL_INT(7, ude_kde_category_count());
    UDE_CHECK(strcmp(ude_kde_category_at(0)->label, "Favorites") == 0);
    UDE_CHECK(strcmp(ude_kde_category_at(1)->label, "Applications") == 0);
    UDE_CHECK(ude_kde_category_at(7) == NULL);

    /* Favorites category only exposes pinned catalog entries. */
    count = ude_kde_launcher_build(0, "", entries, UDE_KDE_LAUNCHER_MAX_ITEMS);
    UDE_CHECK_EQUAL_INT(4, count);
    for (int index = 0; index < count; index++)
        UDE_CHECK(entries[index].favourite);
    UDE_CHECK(strcmp(entries[0].name, "Terminal") == 0);
    UDE_CHECK(strcmp(entries[1].name, "Files") == 0);
    UDE_CHECK(strcmp(entries[2].name, "Editor") == 0);
    UDE_CHECK(strcmp(entries[3].name, "Settings") == 0);

    /* Applications lists the whole catalog. */
    count = ude_kde_launcher_build(1, "", entries, UDE_KDE_LAUNCHER_MAX_ITEMS);
    UDE_CHECK_EQUAL_INT(ude_catalog_count(), count);

    /* Category filter matches normalized catalog categories. */
    count = ude_kde_launcher_build(2, "", entries, UDE_KDE_LAUNCHER_MAX_ITEMS);
    UDE_CHECK(count > 0);
    for (int index = 0; index < count; index++)
        UDE_CHECK(strcmp(entries[index].category, "System") == 0);
    count = ude_kde_launcher_build(3, "", entries, UDE_KDE_LAUNCHER_MAX_ITEMS);
    UDE_CHECK(count > 0);
    {
        bool has_calculator = false;
        bool has_utilities = false;
        for (int index = 0; index < count; index++) {
            if (strcmp(entries[index].name, "Calculator") == 0)
                has_calculator = true;
            if (strcmp(entries[index].name, "Utilities") == 0)
                has_utilities = true;
            UDE_CHECK(strcmp(entries[index].category, "Utilities") == 0);
        }
        UDE_CHECK(has_calculator);
        UDE_CHECK(has_utilities);
    }
    UDE_CHECK_EQUAL_INT(ude_kde_launcher_category_for("AT&T Unix"),
                        ude_kde_launcher_category_for("Utilities"));
    UDE_CHECK_EQUAL_INT(3, ude_kde_launcher_category_for("Utilities"));

    /* Search filter is case-insensitive and keeps catalog order. */
    count = ude_kde_launcher_build(1, "TERM", entries, UDE_KDE_LAUNCHER_MAX_ITEMS);
    UDE_CHECK_EQUAL_INT(1, count);
    UDE_CHECK(strcmp(entries[0].name, "Terminal") == 0);
    UDE_CHECK_EQUAL_INT(UDE_DESKTOP_ACTION_LAUNCH_TERMINAL, entries[0].action);
    UDE_CHECK_EQUAL_INT(0, ude_kde_launcher_build(1, "no-such-app", entries,
                                                  UDE_KDE_LAUNCHER_MAX_ITEMS));
    UDE_CHECK_EQUAL_INT(1, ude_kde_launcher_build(2, "term", entries,
                                                  UDE_KDE_LAUNCHER_MAX_ITEMS));

    /* Unknown category falls back to Favorites. */
    UDE_CHECK_EQUAL_INT(4, ude_kde_launcher_build(-5, "", entries,
                                                  UDE_KDE_LAUNCHER_MAX_ITEMS));

    /* Leave buttons map to session actions. */
    UDE_CHECK_EQUAL_INT(3, UDE_KDE_LEAVE_COUNT);
    UDE_CHECK(strcmp(ude_kde_leave_label(0), "Lock") == 0);
    UDE_CHECK(strcmp(ude_kde_leave_label(1), "Log Out") == 0);
    UDE_CHECK(strcmp(ude_kde_leave_label(2), "Shut Down") == 0);
    UDE_CHECK_EQUAL_INT(UDE_DESKTOP_ACTION_LOCK_SESSION, ude_kde_leave_action(0));
    UDE_CHECK_EQUAL_INT(UDE_DESKTOP_ACTION_SIGN_OUT, ude_kde_leave_action(1));
    UDE_CHECK_EQUAL_INT(UDE_DESKTOP_ACTION_EXIT, ude_kde_leave_action(2));
}

static void test_krunner(void)
{
    ude_krunner_state state;
    ude_search_state files;
    const ude_krunner_result *selected;
    int count;

    ude_krunner_init(&state);
    UDE_CHECK_EQUAL_INT(0, state.count);
    UDE_CHECK(ude_krunner_selected(&state) == NULL);
    UDE_CHECK_EQUAL_INT(0, ude_krunner_query(&state, "", NULL));
    UDE_CHECK_EQUAL_INT(0, ude_krunner_query(&state, "zzzz-no-match", NULL));

    count = ude_krunner_query(&state, "term", NULL);
    UDE_CHECK(count >= 1);
    UDE_CHECK_EQUAL_INT(UDE_KRUNNER_APP, state.results[0].kind);
    UDE_CHECK(strcmp(state.results[0].title, "Terminal") == 0);
    UDE_CHECK_EQUAL_INT(UDE_DESKTOP_ACTION_LAUNCH_TERMINAL, state.results[0].action);

    UDE_CHECK(ude_krunner_query(&state, "calc", NULL) >= 1);
    UDE_CHECK(strcmp(state.results[0].title, "Calculator") == 0);
    UDE_CHECK_EQUAL_INT(UDE_DESKTOP_ACTION_OPEN_CALCULATOR, state.results[0].action);

    UDE_CHECK(ude_krunner_query(&state, "lock", NULL) >= 1);
    UDE_CHECK_EQUAL_INT(UDE_KRUNNER_ACTION, state.results[0].kind);
    UDE_CHECK(strcmp(state.results[0].title, "Lock Session") == 0);
    UDE_CHECK_EQUAL_INT(UDE_DESKTOP_ACTION_LOCK_SESSION, state.results[0].action);

    UDE_CHECK(ude_krunner_query(&state, "show desk", NULL) >= 1);
    UDE_CHECK(strcmp(state.results[0].title, "Show Desktop") == 0);
    UDE_CHECK_EQUAL_INT(UDE_DESKTOP_ACTION_SHOW_DESKTOP, state.results[0].action);

    /* Exact application matches rank above substring action matches. */
    count = ude_krunner_query(&state, "Settings", NULL);
    UDE_CHECK(count >= 2);
    UDE_CHECK(strcmp(state.results[0].title, "Settings") == 0);
    {
        bool found_settings_action = false;
        for (int index = 0; index < count; index++) {
            if (state.results[index].kind == UDE_KRUNNER_ACTION &&
                state.results[index].action == UDE_DESKTOP_ACTION_OPEN_SETTINGS)
                found_settings_action = true;
        }
        UDE_CHECK(found_settings_action);
    }

    /* File results are appended after apps and actions, ranked by basename. */
    ude_search_init(&files);
    snprintf(files.results[0].path, sizeof(files.results[0].path), "/tmp/alpha-notes.txt");
    snprintf(files.results[1].path, sizeof(files.results[1].path), "/tmp/term-report.doc");
    files.count = 2;
    count = ude_krunner_query(&state, "term", &files);
    UDE_CHECK(count >= 2);
    {
        bool found_file = false;
        for (int index = 0; index < count; index++) {
            if (state.results[index].kind == UDE_KRUNNER_FILE) {
                found_file = true;
                UDE_CHECK(strcmp(state.results[index].path, "/tmp/term-report.doc") == 0);
            }
        }
        UDE_CHECK(found_file);
    }

    /* Selection movement wraps deterministically. */
    UDE_CHECK(ude_krunner_query(&state, "s", NULL) >= 2);
    selected = ude_krunner_selected(&state);
    UDE_CHECK(selected == &state.results[0]);
    UDE_CHECK(ude_krunner_move_selection(&state, 1));
    UDE_CHECK_EQUAL_INT(1, state.selected);
    UDE_CHECK(ude_krunner_selected(&state) == &state.results[1]);
    UDE_CHECK(ude_krunner_move_selection(&state, -1));
    UDE_CHECK_EQUAL_INT(0, state.selected);
    UDE_CHECK(ude_krunner_move_selection(&state, -1));
    UDE_CHECK_EQUAL_INT(state.count - 1, state.selected);

    UDE_CHECK(strcmp(ude_krunner_kind_label(UDE_KRUNNER_APP), "App") == 0);
    UDE_CHECK(strcmp(ude_krunner_kind_label(UDE_KRUNNER_ACTION), "Action") == 0);
    UDE_CHECK(strcmp(ude_krunner_kind_label(UDE_KRUNNER_FILE), "File") == 0);
}

static void test_task_manager(void)
{
    ude_window_manager manager;
    ude_kde_task_entry tasks[UDE_KDE_TASK_MAX];
    ude_window *terminal;
    ude_window *files;
    int count;

    ude_wm_init(&manager, ude_rect_make(0, 28, 1024, 700), ude_theme_breeze_dark());
    terminal = ude_wm_create_window(&manager, "Unix - Terminal", ude_rect_make(20, 40, 300, 200),
                                    UDE_WINDOW_KIND_TERMINAL);
    files = ude_wm_create_window(&manager, "Unix - Files", ude_rect_make(80, 90, 320, 220),
                                 UDE_WINDOW_KIND_FILE_MANAGER);
    UDE_CHECK(terminal != NULL && files != NULL);

    count = ude_kde_task_list(&manager, tasks, UDE_KDE_TASK_MAX);
    UDE_CHECK_EQUAL_INT(2, count);
    UDE_CHECK_EQUAL_INT(terminal->identifier, tasks[0].window_id);
    UDE_CHECK_EQUAL_INT(files->identifier, tasks[1].window_id);
    UDE_CHECK(strcmp(tasks[0].title, "Unix - Terminal") == 0);
    UDE_CHECK(tasks[1].active && !tasks[1].minimized);
    UDE_CHECK(!tasks[0].active);

    UDE_CHECK(ude_kde_task_minimize(&manager, terminal->identifier));
    UDE_CHECK_EQUAL_INT(UDE_WINDOW_STATE_MINIMIZED, terminal->state);
    UDE_CHECK(ude_kde_task_list(&manager, tasks, UDE_KDE_TASK_MAX) == 2);
    UDE_CHECK(tasks[0].minimized);

    UDE_CHECK(ude_kde_task_activate(&manager, terminal->identifier));
    UDE_CHECK(terminal->state != UDE_WINDOW_STATE_MINIMIZED);
    UDE_CHECK(ude_wm_active_window(&manager) == terminal);

    UDE_CHECK(ude_kde_task_close(&manager, files->identifier));
    UDE_CHECK(!files->in_use);
    UDE_CHECK_EQUAL_INT(1, ude_kde_task_list(&manager, tasks, UDE_KDE_TASK_MAX));
    UDE_CHECK(!ude_kde_task_close(&manager, 9999));
    UDE_CHECK(!ude_kde_task_activate(&manager, 9999));
    UDE_CHECK(!ude_kde_task_minimize(&manager, 9999));
}

static void test_desktop_kde_integration(void)
{
    ude_framebuffer framebuffer;
    ude_desktop desktop;
    ude_rect kickoff;
    ude_event event;
    ude_desktop_action action = UDE_DESKTOP_ACTION_NONE;
    ude_kde_task_entry tasks[UDE_KDE_TASK_MAX];
    int task_count;

    UDE_CHECK(ude_fb_create(&framebuffer, 1024, 768, UDE_PIXEL_FORMAT_RGB888));
    ude_desktop_init(&desktop, &framebuffer, ".");
    kickoff = kde_kickoff_rect(&framebuffer);

    /* Alt+Space is the KDE KRunner-style global search shortcut. */
    event = ude_event_make_key(UDE_EVENT_KEY_DOWN, ' ', ' ', UDE_MODIFIER_ALT);
    UDE_CHECK(ude_shortcuts_match(&desktop.shortcuts, &event, &action));
    UDE_CHECK_EQUAL_INT(UDE_DESKTOP_ACTION_OPEN_SEARCH, action);
    UDE_CHECK(ude_desktop_handle_event(&desktop, &event));
    UDE_CHECK(desktop.search_open);

    kde_type_text(&desktop, "term");
    UDE_CHECK(strcmp(desktop.search_query, "term") == 0);
    UDE_CHECK(desktop.krunner.count >= 1);
    UDE_CHECK(strcmp(desktop.krunner.results[0].title, "Terminal") == 0);
    ude_desktop_render(&desktop);
    UDE_CHECK(ude_fb_write_ppm(&framebuffer, UDE_TEST_OUTPUT_DIR "/ude_kde_krunner.ppm"));
    event = ude_event_make_key(UDE_EVENT_KEY_DOWN, UDE_KEY_ENTER, '\n', 0);
    UDE_CHECK(ude_desktop_handle_event(&desktop, &event));
    UDE_CHECK(!desktop.search_open);
    UDE_CHECK(ude_wm_window_by_title(&desktop.window_manager, "Unix - Terminal") != NULL);

    /* Task manager buttons reflect open windows and toggle minimise/restore. */
    task_count = ude_kde_task_list(&desktop.window_manager, tasks, UDE_KDE_TASK_MAX);
    UDE_CHECK_EQUAL_INT(1, task_count);
    {
        ude_window *terminal = ude_wm_window_by_title(&desktop.window_manager,
                                                      "Unix - Terminal");
        int button_x = 60 + 60;
        int button_y = framebuffer.height - UDE_DESKTOP_TASKBAR_HEIGHT + 18;

        UDE_CHECK(terminal != NULL);
        kde_click(&desktop, button_x, button_y);
        UDE_CHECK_EQUAL_INT(UDE_WINDOW_STATE_MINIMIZED, terminal->state);
        kde_click(&desktop, button_x, button_y);
        UDE_CHECK(terminal->state != UDE_WINDOW_STATE_MINIMIZED);
        UDE_CHECK(ude_wm_active_window(&desktop.window_manager) == terminal);
    }

    /* Kickoff launcher: Favorites by default, category switching, typing, Enter. */
    kde_click(&desktop, 26, framebuffer.height - UDE_DESKTOP_TASKBAR_HEIGHT + 14);
    UDE_CHECK(desktop.start_menu_open);
    UDE_CHECK_EQUAL_INT(0, desktop.launcher_category);
    {
        int category_x = kickoff.x + 6 + 40;
        int category_y = kickoff.y + 38 + 2 * 30 + 13;

        kde_click(&desktop, category_x, category_y);
        UDE_CHECK_EQUAL_INT(2, desktop.launcher_category);
    }
    kde_type_text(&desktop, "calc");
    UDE_CHECK(strcmp(desktop.launcher_query, "calc") == 0);
    ude_desktop_render(&desktop);
    UDE_CHECK(ude_fb_write_ppm(&framebuffer, UDE_TEST_OUTPUT_DIR "/ude_kde_kickoff.ppm"));
    event = ude_event_make_key(UDE_EVENT_KEY_DOWN, UDE_KEY_ENTER, '\n', 0);
    UDE_CHECK(ude_desktop_handle_event(&desktop, &event));
    UDE_CHECK(!desktop.start_menu_open);

    /* Kickoff Leave button locks the session. */
    kde_click(&desktop, 26, framebuffer.height - UDE_DESKTOP_TASKBAR_HEIGHT + 14);
    UDE_CHECK(desktop.start_menu_open);
    {
        int leave_x = kickoff.x + 6 + 40;
        int leave_y = kickoff.y + kickoff.height - 34 + 14;

        kde_click(&desktop, leave_x, leave_y);
        UDE_CHECK(!desktop.start_menu_open);
        UDE_CHECK(desktop.lock_active);
    }
    ude_test_reset_accounts();
    UDE_CHECK(ude_test_add_account("root", "root", 1));
    event = ude_event_make_key(UDE_EVENT_KEY_DOWN, UDE_KEY_ESCAPE, ' ', 0);
    UDE_CHECK(ude_desktop_handle_event(&desktop, &event));
    UDE_CHECK(desktop.lock_active);
    kde_type_text(&desktop, "wrong");
    event = ude_event_make_key(UDE_EVENT_KEY_DOWN, UDE_KEY_ENTER, '\r', 0);
    UDE_CHECK(ude_desktop_handle_event(&desktop, &event));
    UDE_CHECK(desktop.lock_active);
    kde_type_text(&desktop, "root");
    event = ude_event_make_key(UDE_EVENT_KEY_DOWN, UDE_KEY_ENTER, '\r', 0);
    UDE_CHECK(ude_desktop_handle_event(&desktop, &event));
    UDE_CHECK(!desktop.lock_active);

    ude_desktop_render(&desktop);
    UDE_CHECK(ude_fb_write_ppm(&framebuffer, UDE_TEST_OUTPUT_DIR "/ude_kde_desktop.ppm"));

    ude_apps_reset();
    ude_editor_window_reset();
    ude_terminal_window_reset();
    ude_fileman_window_reset();
    ude_fb_destroy(&framebuffer);
}

void ude_test_kde_style(void)
{
    test_breeze_theme();
    test_kickoff_launcher();
    test_krunner();
    test_task_manager();
    test_desktop_kde_integration();
}
