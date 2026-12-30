/* ReUnix project code; not part of original Research Unix V7. */
/*
 * Guest probe for the GSettings keyfile backend on AT&T SVR4.2 (UnixWare 1.0):
 * verifies the MATE defaults staged in /etc/glib-2.0/settings/defaults resolve
 * through GKeyfileSettingsBackend, including the panel layout, and that
 * g_settings_set/sync/reopen restores cleanly without a dconf daemon.
 */
#include <stdio.h>
#include <string.h>
#include <glib.h>
#include <gio/gio.h>
#define G_SETTINGS_ENABLE_BACKEND
#include <gio/gsettingsbackend.h>

static int failures;

static void
check(int ok, const char *what)
{
    if (!ok) {
        printf("REUNIX_KEYFILE_FAIL %s\n", what);
        failures++;
    }
}

int
main(void)
{
    GSettingsBackend *backend;
    GSettings *iface;
    GSettings *bg;
    GSettings *marco;
    GSettings *panel;
    GSettings *toplevel;
    GSettings *window_list;
    GSettings *clock_obj;
    GSettings *menu_bar;
    char *gtk_theme;
    char *icon_theme;
    char *font_name;
    char *background;
    char *marco_theme;
    char *orientation;
    char *window_list_iid;
    char *clock_iid;
    char *menu_bar_type;
    char *orig_font;
    char *written_font;
    char **toplevel_ids;
    char *keyfile;
    gboolean file_ok;
    int panel_size;

    setvbuf(stdout, NULL, _IONBF, 0);
    backend = g_settings_backend_get_default();
    printf("REUNIX_KEYFILE_BACKEND env=%s type=%s\n",
           g_getenv("GSETTINGS_BACKEND") ? g_getenv("GSETTINGS_BACKEND") : "(unset)",
           G_OBJECT_TYPE_NAME(backend));
    check(g_strcmp0(g_getenv("GSETTINGS_BACKEND"), "keyfile") == 0, "backend-env");
    check(g_strcmp0(G_OBJECT_TYPE_NAME(backend), "GKeyfileSettingsBackend") == 0,
          "backend-keyfile");

    iface = g_settings_new("org.mate.interface");
    bg = g_settings_new("org.mate.background");
    marco = g_settings_new("org.mate.Marco.general");
    gtk_theme = g_settings_get_string(iface, "gtk-theme");
    icon_theme = g_settings_get_string(iface, "icon-theme");
    font_name = g_settings_get_string(iface, "font-name");
    background = g_settings_get_string(bg, "picture-filename");
    marco_theme = g_settings_get_string(marco, "theme");
    printf("REUNIX_KEYFILE_DEFAULTS gtk-theme=%s icon-theme=%s font=%s "
           "background=%s marco-theme=%s\n",
           gtk_theme, icon_theme, font_name, background, marco_theme);
    check(strcmp(gtk_theme, "Menta") == 0, "gtk-theme");
    check(strcmp(icon_theme, "menta") == 0, "icon-theme");
    check(strcmp(font_name, "DejaVu Sans 10") == 0, "font-name");
    check(strcmp(background, "/usr/share/backgrounds/reunix/Flow.png") == 0,
          "background");
    check(strcmp(marco_theme, "Menta") == 0, "marco-theme");

    panel = g_settings_new("org.mate.panel");
    toplevel_ids = g_settings_get_strv(panel, "toplevel-id-list");
    toplevel = g_settings_new_with_path("org.mate.panel.toplevel",
                                        "/org/mate/panel/toplevels/top/");
    window_list = g_settings_new_with_path("org.mate.panel.object",
                                           "/org/mate/panel/objects/window-list/");
    clock_obj = g_settings_new_with_path("org.mate.panel.object",
                                         "/org/mate/panel/objects/clock/");
    menu_bar = g_settings_new_with_path("org.mate.panel.object",
                                        "/org/mate/panel/objects/menu-bar/");
    orientation = g_settings_get_string(toplevel, "orientation");
    panel_size = g_settings_get_int(toplevel, "size");
    window_list_iid = g_settings_get_string(window_list, "applet-iid");
    clock_iid = g_settings_get_string(clock_obj, "applet-iid");
    menu_bar_type = g_settings_get_string(menu_bar, "object-type");
    printf("REUNIX_KEYFILE_PANEL toplevel=%s orientation=%s size=%d "
           "window-list=%s clock=%s menu-bar=%s\n",
           toplevel_ids[0] ? toplevel_ids[0] : "(none)", orientation,
           panel_size, window_list_iid, clock_iid, menu_bar_type);
    check(toplevel_ids[0] != NULL && strcmp(toplevel_ids[0], "top") == 0,
          "panel-toplevel");
    check(strcmp(orientation, "bottom") == 0, "panel-orientation");
    check(panel_size == 32, "panel-size");
    check(strcmp(window_list_iid, "WnckletFactory::WindowListApplet") == 0,
          "panel-window-list");
    check(strcmp(clock_iid, "ClockAppletFactory::ClockApplet") == 0,
          "panel-clock");
    check(strcmp(menu_bar_type, "menu-bar") == 0, "panel-menu-bar");

    orig_font = g_settings_get_string(iface, "font-name");
    g_settings_set_string(iface, "font-name", "DejaVu Sans 11");
    g_settings_sync();
    {
        GSettings *iface2 = g_settings_new("org.mate.interface");
        keyfile = g_build_filename(g_get_user_config_dir(),
                                   "glib-2.0", "settings", "keyfile", NULL);
        file_ok = g_file_test(keyfile, G_FILE_TEST_IS_REGULAR);
        written_font = g_settings_get_string(iface2, "font-name");
        printf("REUNIX_KEYFILE_SET keyfile=%s exists=%d value=%s\n",
               keyfile, file_ok ? 1 : 0, written_font);
        check(file_ok, "keyfile-written");
        check(strcmp(written_font, "DejaVu Sans 11") == 0, "set-roundtrip");
        g_object_unref(iface2);
    }
    g_settings_set_string(iface, "font-name", orig_font);
    g_settings_sync();
    {
        char *restored = g_settings_get_string(iface, "font-name");
        printf("REUNIX_KEYFILE_SET_RESTORE value=%s\n", restored);
        check(strcmp(restored, orig_font) == 0, "set-restore");
        g_free(restored);
    }
    printf("REUNIX_KEYFILE_SET_OK\n");

    g_free(keyfile);
    g_free(orig_font);
    g_free(written_font);
    g_free(font_name);
    g_free(gtk_theme);
    g_free(icon_theme);
    g_free(background);
    g_free(marco_theme);
    g_free(orientation);
    g_free(window_list_iid);
    g_free(clock_iid);
    g_free(menu_bar_type);
    g_strfreev(toplevel_ids);
    g_object_unref(panel);
    g_object_unref(toplevel);
    g_object_unref(window_list);
    g_object_unref(clock_obj);
    g_object_unref(menu_bar);
    g_object_unref(iface);
    g_object_unref(bg);
    g_object_unref(marco);

    printf("REUNIX_KEYFILE_RC=%d\n", failures == 0 ? 0 : 1);
    printf(failures == 0 ? "REUNIX_KEYFILE_OK\n" : "REUNIX_KEYFILE_FAILED\n");
    return failures == 0 ? 0 : 1;
}
