/* ReUnix project code; not part of original Research Unix V7. */

#include <string.h>

#include "test_harness.h"
#include "ude/UGames.h"
#include "ude/ude_desktop.h"
#include "ude/ude_fileman.h"
#include "ude/ude_fb.h"
#include "ude/ude_notification.h"
#include "ude/ude_nuklear.h"
#include "ude/ude_shortcut.h"
#if defined(UDE_NUKLEAR_AVAILABLE)
#include "nuklear.h"
#endif

static int g_games_cli_called = 0;
static char g_games_cli_arg[64] = {0};

static bool test_games_cli_cb(void *context, int action_id, const char *argument)
{
    (void)context;
    (void)action_id;
    g_games_cli_called++;
    if (argument != NULL) {
        snprintf(g_games_cli_arg, sizeof(g_games_cli_arg), "%s", argument);
    }
    return true;
}

void ude_test_shell_features(void)
{
    static ude_framebuffer fb;
    static ude_desktop desktop;
    ude_notification_center nc;
    ude_notification popup;
    ude_shortcut_table shortcuts;
    ude_desktop_action action = UDE_DESKTOP_ACTION_NONE;
    ude_event ev;
    int id1;
    int id2;
    bool checked = false;

    /* #33: Notification service & notification center */
    ude_notifications_init(&nc);
    UDE_CHECK_EQUAL_INT(0, nc.count);
    UDE_CHECK_EQUAL_INT(0, ude_notifications_unread(&nc));

    id1 = ude_notifications_push(&nc, "Build", "Image ready", "reunix", 1, 1000);
    id2 = ude_notifications_push(&nc, "Alert", "Low disk", "storage", 2, 2000);
    UDE_CHECK(id1 > 0 && id2 > id1);
    UDE_CHECK_EQUAL_INT(2, nc.count);
    UDE_CHECK_EQUAL_INT(2, ude_notifications_unread(&nc));
    UDE_CHECK(ude_notifications_popup(&nc, 2500, &popup));
    UDE_CHECK_EQUAL_INT(id2, popup.identifier);

    ude_notifications_mark_all_read(&nc);
    UDE_CHECK_EQUAL_INT(0, ude_notifications_unread(&nc));
    UDE_CHECK(ude_notifications_dismiss(&nc, id1));
    UDE_CHECK_EQUAL_INT(1, nc.count);
    ude_notifications_clear(&nc);
    UDE_CHECK_EQUAL_INT(0, nc.count);

    /* #35: Global keyboard shortcuts */
    ude_shortcuts_init(&shortcuts);
    UDE_CHECK(shortcuts.count > 0);
    UDE_CHECK(ude_shortcuts_bind(&shortcuts, 'k', 'k',
                                 UDE_MODIFIER_CONTROL | UDE_MODIFIER_ALT,
                                 UDE_DESKTOP_ACTION_OPEN_QUICK_SETTINGS));
    ev = ude_event_make_key(UDE_EVENT_KEY_DOWN, 'k', 'k',
                            UDE_MODIFIER_CONTROL | UDE_MODIFIER_ALT);
    UDE_CHECK(ude_shortcuts_match(&shortcuts, &ev, &action));
    UDE_CHECK_EQUAL_INT(UDE_DESKTOP_ACTION_OPEN_QUICK_SETTINGS, action);
    UDE_CHECK(ude_shortcuts_action_name(action) != NULL);

    /* #31, #32, #34: Panel/dock configuration, system tray & Nuklear overlays */
    UDE_CHECK(ude_fb_create(&fb, 640, 480, UDE_PIXEL_FORMAT_RGB888));
    ude_desktop_init(&desktop, &fb, "/tmp");
    desktop.panel_visible = true;
    desktop.dock_visible = true;
    UDE_CHECK(desktop.panel_visible);
    UDE_CHECK(desktop.dock_visible);
    desktop.panel_visible = false;
    UDE_CHECK(!desktop.panel_visible);
    desktop.panel_visible = true;
    desktop.quick_settings_open = true;
    desktop.notification_center_open = true;
    ude_desktop_render(&desktop);

    desktop.quick_settings_open = false;
    desktop.notification_center_open = false;

    /* UNuklear app + taskbar right-click context menu (Minimize / Maximize / Close) */
    UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_OPEN_NUKLEAR));
    ude_desktop_render(&desktop);
    {
        ude_window *nk_win = ude_wm_active_window(&desktop.window_manager);
        int tb_x = 100;
        int tb_y = fb.height - 16;
        int menu_x = 110;
        int menu_top = fb.height - 34 - 80 - 4;
        ude_event rclick = ude_event_make_mouse(UDE_EVENT_MOUSE_DOWN, tb_x, tb_y,
                                                UDE_MOUSE_BUTTON_RIGHT);
        ude_event lclick;

        UDE_CHECK(nk_win != NULL);
        UDE_CHECK(strcmp(nk_win->title, "UNuklear") == 0);

        UDE_CHECK(ude_desktop_handle_event(&desktop, &rclick));
        UDE_CHECK(desktop.taskbar_menu_open);
        ude_desktop_render(&desktop);

        /* Item 0: Minimize */
        lclick = ude_event_make_mouse(UDE_EVENT_MOUSE_DOWN, menu_x, menu_top + 12,
                                      UDE_MOUSE_BUTTON_LEFT);
        UDE_CHECK(ude_desktop_handle_event(&desktop, &lclick));
        UDE_CHECK(!desktop.taskbar_menu_open);
        UDE_CHECK_EQUAL_INT(UDE_WINDOW_STATE_MINIMIZED, nk_win->state);

        /* Right-click again -> Item 1: Maximize */
        UDE_CHECK(ude_desktop_handle_event(&desktop, &rclick));
        UDE_CHECK(desktop.taskbar_menu_open);
        lclick = ude_event_make_mouse(UDE_EVENT_MOUSE_DOWN, menu_x, menu_top + 36,
                                      UDE_MOUSE_BUTTON_LEFT);
        UDE_CHECK(ude_desktop_handle_event(&desktop, &lclick));
        UDE_CHECK_EQUAL_INT(UDE_WINDOW_STATE_MAXIMIZED, nk_win->state);

        /* Right-click again -> Item 2: Close */
        UDE_CHECK(ude_desktop_handle_event(&desktop, &rclick));
        UDE_CHECK(desktop.taskbar_menu_open);
        lclick = ude_event_make_mouse(UDE_EVENT_MOUSE_DOWN, menu_x, menu_top + 60,
                                      UDE_MOUSE_BUTTON_LEFT);
        UDE_CHECK(ude_desktop_handle_event(&desktop, &lclick));
        UDE_CHECK(!nk_win->in_use);
    }

    /* Search overlay: open, type query, render with Nuklear, Enter launches match */
    UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_OPEN_SEARCH));
    UDE_CHECK(desktop.search_open);
    {
        ude_event k_t = ude_event_make_key(UDE_EVENT_KEY_DOWN, 'T', 'T', 0);
        ude_event k_e = ude_event_make_key(UDE_EVENT_KEY_DOWN, 'e', 'e', 0);
        ude_event k_enter = ude_event_make_key(UDE_EVENT_KEY_DOWN, UDE_KEY_ENTER, '\n', 0);
        UDE_CHECK(ude_desktop_handle_event(&desktop, &k_t));
        UDE_CHECK(ude_desktop_handle_event(&desktop, &k_e));
        ude_desktop_render(&desktop);
        UDE_CHECK(ude_desktop_handle_event(&desktop, &k_enter));
        UDE_CHECK(!desktop.search_open);
    }

    /* Utilities app: open and render native C output */
    UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_OPEN_CMD_BROWSER));
    ude_desktop_render(&desktop);

    /* Paint: maximize + Save/Open dialog round-trip */
    UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_OPEN_PAINT));
    {
        ude_window *pwin = ude_wm_window_by_title(&desktop.window_manager, "Unix - Paint");
        ude_rect area;
        ude_event click;
        const char *save_path = "/tmp/reunix_test_paint.ppm";
        UDE_CHECK(pwin != NULL);
        UDE_CHECK(ude_wm_maximize_window(&desktop.window_manager, pwin));
        ude_desktop_render(&desktop);
        area = ude_wm_window_content_area(pwin);

        /* Click Save button (area.x + 330, area.y + 12) */
        click = ude_event_make_mouse(UDE_EVENT_MOUSE_DOWN, area.x + 330, area.y + 12,
                                     UDE_MOUSE_BUTTON_LEFT);
        UDE_CHECK(pwin->handle_event(pwin, &click, pwin->application_context));
        /* Clear default path with Backspace x 24, type save_path, press Enter */
        for (int b = 0; b < 32; b++) {
            ude_event bs = ude_event_make_key(UDE_EVENT_KEY_DOWN, UDE_KEY_BACKSPACE, '\b', 0);
            pwin->handle_event(pwin, &bs, pwin->application_context);
        }
        for (const char *p = save_path; *p != '\0'; p++) {
            ude_event ch = ude_event_make_key(UDE_EVENT_KEY_DOWN, *p, *p, 0);
            pwin->handle_event(pwin, &ch, pwin->application_context);
        }
        {
            ude_event ent = ude_event_make_key(UDE_EVENT_KEY_DOWN, UDE_KEY_ENTER, '\n', 0);
            UDE_CHECK(pwin->handle_event(pwin, &ent, pwin->application_context));
        }

        /* Click Open button (area.x + 280, area.y + 12), press Enter to reload */
        click = ude_event_make_mouse(UDE_EVENT_MOUSE_DOWN, area.x + 280, area.y + 12,
                                     UDE_MOUSE_BUTTON_LEFT);
        UDE_CHECK(pwin->handle_event(pwin, &click, pwin->application_context));
        {
            ude_event ent = ude_event_make_key(UDE_EVENT_KEY_DOWN, UDE_KEY_ENTER, '\n', 0);
            UDE_CHECK(pwin->handle_event(pwin, &ent, pwin->application_context));
        }
        ude_desktop_render(&desktop);
    }

    /* All 8 Research Unix V7 games in GUI + Games Hub */
    {
        static const char *const games[8] = {
            "arithmetic", "backgammon", "chess", "fish",
            "fortune", "hangman", "quiz", "wump"
        };
        UDE_CHECK(ude_game_is_supported("/usr/games/chess"));
        UDE_CHECK(!ude_game_is_supported("/bin/ls"));
        UDE_CHECK(ude_desktop_execute_action(&desktop, UDE_DESKTOP_ACTION_OPEN_GAMES));
        ude_desktop_render(&desktop);
        for (int gi = 0; gi < 8; gi++) {
            UDE_CHECK(ude_game_open_gui(&desktop.window_manager, games[gi]));
            ude_desktop_render(&desktop);
        }
    }

    /* Titlebar right-click menu + live edge-snap drag preview */
    {
        ude_window *gwin = ude_wm_active_window(&desktop.window_manager);
        ude_event ev_r;
        ude_event ev_d;
        ude_event ev_m;
        ude_event ev_u;

        UDE_CHECK(gwin != NULL);
        ev_r = ude_event_make_mouse(UDE_EVENT_MOUSE_DOWN, gwin->frame.x + 20, gwin->frame.y + 8,
                                    UDE_MOUSE_BUTTON_RIGHT);
        UDE_CHECK(ude_desktop_handle_event(&desktop, &ev_r));
        UDE_CHECK(desktop.taskbar_menu_open);
        desktop.taskbar_menu_open = false;

        ev_d = ude_event_make_mouse(UDE_EVENT_MOUSE_DOWN, gwin->frame.x + 30, gwin->frame.y + 8,
                                    UDE_MOUSE_BUTTON_LEFT);
        ev_m = ude_event_make_mouse(UDE_EVENT_MOUSE_MOVE, 6, gwin->frame.y + 8,
                                    UDE_MOUSE_BUTTON_LEFT);
        ev_u = ude_event_make_mouse(UDE_EVENT_MOUSE_UP, 6, gwin->frame.y + 8,
                                    UDE_MOUSE_BUTTON_LEFT);
        UDE_CHECK(ude_desktop_handle_event(&desktop, &ev_d));
        UDE_CHECK(ude_desktop_handle_event(&desktop, &ev_m));
        UDE_CHECK_EQUAL_INT(1, desktop.drag_snap_preview);
        ude_desktop_render(&desktop);
        UDE_CHECK(ude_desktop_handle_event(&desktop, &ev_u));
        UDE_CHECK_EQUAL_INT(0, desktop.drag_snap_preview);
        UDE_CHECK(gwin->frame.x == desktop.window_manager.work_area.x);
    }

    /* Direct Nuklear overlay controller smoke test */
    {
        ude_nuklear nk;
        ude_rect panel_region = ude_rect_make(20, 20, 220, 180);

        memset(&nk, 0, sizeof(nk));
#if defined(UDE_NUKLEAR_AVAILABLE)
        UDE_CHECK(ude_nuklear_init(&nk, &fb, NULL, 0));
        {
            ude_event rdown = ude_event_make_mouse(UDE_EVENT_MOUSE_DOWN, 40, 40,
                                                   UDE_MOUSE_BUTTON_RIGHT);
            ude_event rup = ude_event_make_mouse(UDE_EVENT_MOUSE_UP, 40, 40,
                                                 UDE_MOUSE_BUTTON_RIGHT);
            ude_event mdown = ude_event_make_mouse(UDE_EVENT_MOUSE_DOWN, 50, 50,
                                                   UDE_MOUSE_BUTTON_MIDDLE);
            ude_event esc = ude_event_make_key(UDE_EVENT_KEY_DOWN, UDE_KEY_ESCAPE, 27, 0);
            ude_nuklear_push_event(&nk, &rdown);
            ude_nuklear_push_event(&nk, &rup);
            ude_nuklear_push_event(&nk, &mdown);
            ude_nuklear_push_event(&nk, &esc);
        }
        if (ude_nuklear_begin_panel(&nk, "Quick Settings", panel_region)) {
            struct nk_command_buffer *canvas = nk_window_get_canvas(nk.ctx);
            ude_nuklear_label(&nk, "ReUnix Shell");
            ude_nuklear_separator(&nk);
            ude_nuklear_check(&nk, "Night Light", &checked);
            (void)ude_nuklear_button(&nk, "Close");
            if (canvas != NULL) {
                float pts[6] = {30.0f, 120.0f, 70.0f, 120.0f, 50.0f, 150.0f};
                nk_stroke_line(canvas, 25.0f, 110.0f, 180.0f, 160.0f, 1.0f, nk_rgb(61, 174, 233));
                nk_fill_circle(canvas, nk_rect(30, 130, 24, 24), nk_rgb(61, 174, 233));
                nk_stroke_circle(canvas, nk_rect(60, 130, 24, 24), 1.0f, nk_rgb(239, 240, 241));
                nk_fill_triangle(canvas, 95.0f, 130.0f, 115.0f, 130.0f, 105.0f, 155.0f,
                                 nk_rgb(34, 197, 94));
                nk_fill_polygon(canvas, pts, 3, nk_rgb(245, 158, 11));
                nk_fill_rect_multi_color(canvas, nk_rect(120, 130, 40, 24),
                                         nk_rgb(61, 174, 233), nk_rgb(34, 197, 94),
                                         nk_rgb(168, 85, 247), nk_rgb(239, 68, 68));
            }
            ude_nuklear_end_panel(&nk);
        }
        ude_nuklear_render(&nk, panel_region);
        ude_nuklear_shutdown(&nk);
#endif
    }

#if defined(UDE_NUKLEAR_AVAILABLE)
    ude_nuklear_shutdown(&desktop.nk);
#endif
    ude_fb_destroy(&fb);

    /* Desktop icon right-click context menu test */
    {
        static ude_framebuffer icon_fb;
        static ude_desktop icon_desktop;
        int ix;
        int iy;
        int before_windows;
        int after_windows = 0;

        UDE_CHECK(ude_fb_create(&icon_fb, 1024, 768, UDE_PIXEL_FORMAT_RGB888));
        ude_desktop_init(&icon_desktop, &icon_fb, "/tmp");
        icon_desktop.login_active = false;
        icon_desktop.session_ready = true;
        UDE_CHECK(icon_desktop.icon_count > 0);
        ix = icon_desktop.icons[0].bounds.x + 12;
        iy = icon_desktop.icons[0].bounds.y + 12;

        before_windows = 0;
        for (int i = 0; i < UDE_MAX_WINDOWS; i++) {
            if (icon_desktop.window_manager.windows[i].in_use) {
                before_windows++;
            }
        }

        /* Right-click on icon 0 opens icon context menu */
        {
            ude_event rclick = ude_event_make_mouse(UDE_EVENT_MOUSE_DOWN, ix, iy,
                                                    UDE_MOUSE_BUTTON_RIGHT);
            UDE_CHECK(ude_desktop_handle_event(&icon_desktop, &rclick));
            UDE_CHECK(icon_desktop.context_menu_open);
            UDE_CHECK(icon_desktop.context_menu_icon_index == 0);
            UDE_CHECK(icon_desktop.icons[0].selected);
        }

        /* Left-click item 0 ("Open <label>") launches that icon's app */
        {
            ude_event lclick = ude_event_make_mouse(UDE_EVENT_MOUSE_DOWN, ix + 16, iy + 12,
                                                    UDE_MOUSE_BUTTON_LEFT);
            UDE_CHECK(ude_desktop_handle_event(&icon_desktop, &lclick));
            UDE_CHECK(!icon_desktop.context_menu_open);
            UDE_CHECK(icon_desktop.context_menu_icon_index == -1);
            for (int i = 0; i < UDE_MAX_WINDOWS; i++) {
                if (icon_desktop.window_manager.windows[i].in_use) {
                    after_windows++;
                }
            }
            UDE_CHECK(after_windows > before_windows);
        }

        /* Right-click empty desktop area opens generic desktop context menu */
        {
            ude_event empty_rclick = ude_event_make_mouse(UDE_EVENT_MOUSE_DOWN, 900, 500,
                                                          UDE_MOUSE_BUTTON_RIGHT);
            UDE_CHECK(ude_desktop_handle_event(&icon_desktop, &empty_rclick));
            UDE_CHECK(icon_desktop.context_menu_open);
            UDE_CHECK(icon_desktop.context_menu_icon_index == -1);
        }

        /* Global Search: open via the top panel search indicator, type "term", press Enter -> launches Terminal */
        {
            ude_rect search_indicator =
                ude_desktop_indicator_rect(&icon_desktop, UDE_DESKTOP_INDICATOR_SEARCH);
            ude_event click_search =
                ude_event_make_mouse(UDE_EVENT_MOUSE_DOWN,
                                     search_indicator.x + search_indicator.width / 2,
                                     search_indicator.y + search_indicator.height / 2,
                                     UDE_MOUSE_BUTTON_LEFT);
            const char *q = "term";
            int before_term = 0;
            int after_term = 0;
            for (int i = 0; i < UDE_MAX_WINDOWS; i++) {
                if (icon_desktop.window_manager.windows[i].in_use) {
                    before_term++;
                }
            }
            UDE_CHECK(ude_desktop_handle_event(&icon_desktop, &click_search));
            UDE_CHECK(icon_desktop.search_open);
            for (int k = 0; q[k] != '\0'; k++) {
                ude_event key = ude_event_make_key(UDE_EVENT_KEY_DOWN, 0, q[k], 0);
                UDE_CHECK(ude_desktop_handle_event(&icon_desktop, &key));
            }
            UDE_CHECK(strcmp("term", icon_desktop.search_query) == 0);
            {
                ude_event enter = ude_event_make_key(UDE_EVENT_KEY_DOWN, UDE_KEY_ENTER, '\n', 0);
                UDE_CHECK(ude_desktop_handle_event(&icon_desktop, &enter));
            }
            UDE_CHECK(!icon_desktop.search_open);
            for (int i = 0; i < UDE_MAX_WINDOWS; i++) {
                if (icon_desktop.window_manager.windows[i].in_use) {
                    after_term++;
                }
            }
            UDE_CHECK(after_term > before_term);
        }

        /* Search scan cap test */
        {
            ude_search_state s;
            ude_search_init(&s);
            (void)ude_search_run(&s, "/tmp", "nonexistent_xyz", 2, 6);
            UDE_CHECK(s.scanned <= 256);
        }

        /* Games hub Run CLI callback test */
        {
            ude_window *games_win;
            ude_rect area;
            g_games_cli_called = 0;
            g_games_cli_arg[0] = '\0';
            UDE_CHECK(ude_app_open_games(&icon_desktop.window_manager, test_games_cli_cb, NULL));
            games_win = ude_wm_window_by_title(&icon_desktop.window_manager, "Unix - Games");
            UDE_CHECK(games_win != NULL);
            area = ude_wm_window_content_area(games_win);
            {
                ude_event cli_click = ude_event_make_mouse(UDE_EVENT_MOUSE_DOWN,
                                                           area.x + area.width - 50,
                                                           area.y + 38 + 10,
                                                           UDE_MOUSE_BUTTON_LEFT);
                UDE_CHECK(games_win->handle_event(games_win, &cli_click,
                                                  games_win->application_context));
                UDE_CHECK_EQUAL_INT(1, g_games_cli_called);
                UDE_CHECK(strcmp("/usr/games/arithmetic", g_games_cli_arg) == 0);
            }
        }

        /* File Manager Compress (RZA1) & Extract round-trip test */
        {
            static ude_file_manager fm;
            char err[UDE_ERROR_CAPACITY] = {0};
            char read_back[64] = {0};
            size_t rlen = 0;
            const char *payload = "AAAAABBBBBCCCCCDDDDD_REUNIX_RZA_TEST";
            ude_platform_create_directory("/tmp/reunix_rza_test", err, sizeof(err));
            UDE_CHECK(ude_platform_write_file("/tmp/reunix_rza_test/sample.txt", payload,
                                              strlen(payload), err, sizeof(err)));
            UDE_CHECK(ude_fileman_initialize(&fm, "/tmp/reunix_rza_test"));
            {
                int idx = -1;
                for (int i = 0; i < fm.entry_count; i++) {
                    if (strcmp(fm.entries[i].name, "sample.txt") == 0) { idx = i; break; }
                }
                UDE_CHECK(idx >= 0);
                UDE_CHECK(ude_fileman_set_selection(&fm, idx));
            }
            UDE_CHECK(ude_fileman_compress_selected(&fm));
            UDE_CHECK(ude_platform_remove_file("/tmp/reunix_rza_test/sample.txt", err, sizeof(err)));
            UDE_CHECK(ude_fileman_refresh(&fm));
            {
                int idx = -1;
                for (int i = 0; i < fm.entry_count; i++) {
                    if (strcmp(fm.entries[i].name, "sample.txt.rza") == 0) { idx = i; break; }
                }
                UDE_CHECK(idx >= 0);
                UDE_CHECK(ude_fileman_set_selection(&fm, idx));
            }
            UDE_CHECK(ude_fileman_extract_selected(&fm));
            UDE_CHECK(ude_platform_read_file("/tmp/reunix_rza_test/sample.txt", read_back,
                                             sizeof(read_back) - 1, &rlen, err, sizeof(err)));
            read_back[rlen] = '\0';
            UDE_CHECK(strcmp(payload, read_back) == 0);
            (void)ude_platform_remove_file("/tmp/reunix_rza_test/sample.txt", err, sizeof(err));
            (void)ude_platform_remove_file("/tmp/reunix_rza_test/sample.txt.rza", err, sizeof(err));
            (void)ude_platform_remove_directory("/tmp/reunix_rza_test", err, sizeof(err));
        }

        /* Nuklear Studio open + render + window animation tick test */
        {
            ude_window *nk_win;
            UDE_CHECK(ude_desktop_execute_action(&icon_desktop, UDE_DESKTOP_ACTION_OPEN_NUKLEAR));
            nk_win = ude_wm_window_by_title(&icon_desktop.window_manager, "UNuklear");
            UDE_CHECK(nk_win != NULL);
            ude_desktop_render(&icon_desktop);

            /* Trigger minimize via titlebar minimize button; it applies immediately */
            {
                ude_rect min_btn = ude_wm_minimize_button_area(nk_win);
                ude_event min_ev = ude_event_make_mouse(UDE_EVENT_MOUSE_DOWN,
                                                        min_btn.x + 2, min_btn.y + 2,
                                                        UDE_MOUSE_BUTTON_LEFT);
                UDE_CHECK(ude_desktop_handle_event(&icon_desktop, &min_ev));
                UDE_CHECK(!icon_desktop.anim_active);
                UDE_CHECK(nk_win->state == UDE_WINDOW_STATE_MINIMIZED);
            }
        }

#if defined(UDE_NUKLEAR_AVAILABLE)
        ude_nuklear_shutdown(&icon_desktop.nk);
#endif
        ude_fb_destroy(&icon_fb);
    }
}
