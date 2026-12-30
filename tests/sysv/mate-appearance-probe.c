/* ReUnix project code; not part of original Research Unix V7. */
/*
 * Guest probe for the ReUnix Modern (AT&T SVR4.2) desktop appearance set:
 * proves GSettings resolves the Menta GTK theme, menta icon theme and
 * wallpaper through the default GLib backend, that g_settings_set/get
 * round-trips through the keyfile backend, and that GTK 3 receives the
 * Menta theme and menta icon theme from the XSETTINGS bridge fed by
 * GSettings (issue #573).
 */
#include <stdio.h>
#include <string.h>
#include <glib.h>
#include <gio/gio.h>
#define G_SETTINGS_ENABLE_BACKEND
#include <gio/gsettingsbackend.h>
#include <gtk/gtk.h>

static int failures;

static void
check(int ok, const char *what)
{
    if (!ok) {
        printf("REUNIX_APPEARANCE_FAIL %s\n", what);
        failures++;
    }
}

static char *
resolve_theme_icon(const char *theme, const char *icon_name)
{
    char *index_path = g_strdup_printf("/usr/share/icons/%s/index.theme", theme);
    GKeyFile *kf = g_key_file_new();
    GError *error = NULL;
    char **dirs = NULL;
    char *found = NULL;
    int pass;

    g_key_file_set_list_separator(kf, ',');
    if (!g_key_file_load_from_file(kf, index_path, G_KEY_FILE_NONE, &error)) {
        printf("REUNIX_APPEARANCE_ICON_INDEX theme=%s path=%s error=%s\n",
               theme, index_path, error ? error->message : "unknown");
        if (error != NULL)
            g_clear_error(&error);
        g_key_file_free(kf);
        g_free(index_path);
        return NULL;
    }
    dirs = g_key_file_get_string_list(kf, "Icon Theme", "Directories", NULL, NULL);
    for (pass = 0; pass < 2 && found == NULL; pass++) {
        int i;

        for (i = 0; dirs != NULL && dirs[i] != NULL && found == NULL; i++) {
            char *candidate;
            gboolean prefer = g_str_has_prefix(dirs[i], "24x24/");

            if ((pass == 0) != prefer)
                continue;
            candidate = g_strdup_printf("/usr/share/icons/%s/%s/%s.png",
                                        theme, dirs[i], icon_name);
            if (g_file_test(candidate, G_FILE_TEST_IS_REGULAR))
                found = candidate;
            else
                g_free(candidate);
        }
    }
    g_strfreev(dirs);
    g_key_file_free(kf);
    g_free(index_path);
    return found;
}

int
main(int argc, char **argv)
{
    GSettings *iface;
    GSettings *bg;
    GSettings *menubar;
    GSettings *marco;
    char *gtk_theme;
    char *icon_theme;
    char *bg_file;
    char *menu_icon;
    char *marco_theme;
    gboolean menus_icons;
    gboolean show_icon;
    GtkSettings *settings;
    char *icon_path;
    const char *data_dir;
    char *css_path;
    GError *error = NULL;
    GtkCssProvider *provider;
    GSettingsBackend *backend;
    char *orig_font;
    char *written_font;
    char *gtk_settings_theme;
    char *gtk_settings_icon;
    GtkIconTheme *icon_theme_obj;
    GdkPixbuf *pixbuf;
    int ok;

    setvbuf(stdout, NULL, _IONBF, 0);
    backend = g_settings_backend_get_default();
    printf("REUNIX_APPEARANCE_BACKEND env=%s type=%s\n",
           g_getenv("GSETTINGS_BACKEND") ? g_getenv("GSETTINGS_BACKEND") : "(unset)",
           G_OBJECT_TYPE_NAME(backend));
    check(g_strcmp0(G_OBJECT_TYPE_NAME(backend), "GKeyfileSettingsBackend") == 0,
          "backend-keyfile-type");
    g_object_unref(backend);

    iface = g_settings_new("org.mate.interface");
    bg = g_settings_new("org.mate.background");
    menubar = g_settings_new("org.mate.panel.menubar");
    marco = g_settings_new("org.mate.Marco.general");

    gtk_theme = g_settings_get_string(iface, "gtk-theme");
    icon_theme = g_settings_get_string(iface, "icon-theme");
    menus_icons = g_settings_get_boolean(iface, "menus-have-icons");
    bg_file = g_settings_get_string(bg, "picture-filename");
    show_icon = g_settings_get_boolean(menubar, "show-icon");
    menu_icon = g_settings_get_string(menubar, "icon-name");
    marco_theme = g_settings_get_string(marco, "theme");

    printf("REUNIX_APPEARANCE_GSETTINGS gtk-theme=%s icon-theme=%s "
           "background=%s menubar-icon=%s marco-theme=%s "
           "menus-have-icons=%d show-icon=%d\n",
           gtk_theme, icon_theme, bg_file, menu_icon, marco_theme,
           menus_icons ? 1 : 0, show_icon ? 1 : 0);
    check(strcmp(gtk_theme, "Menta") == 0, "gtk-theme");
    check(strcmp(icon_theme, "menta") == 0, "icon-theme");
    check(menus_icons, "menus-have-icons");
    check(strcmp(bg_file, "/usr/share/backgrounds/reunix/Flow.png") == 0, "background-key");
    check(g_file_test(bg_file, G_FILE_TEST_IS_REGULAR), "background-file");
    check(show_icon, "show-icon");
    check(strcmp(menu_icon, "start-here") == 0, "icon-name");
    check(strcmp(marco_theme, "Menta") == 0, "marco-theme");

    orig_font = g_settings_get_string(iface, "font-name");
    g_settings_set_string(iface, "font-name", "DejaVu Sans 11");
    g_settings_sync();
    written_font = NULL;
    {
        GSettings *iface2 = g_settings_new("org.mate.interface");
        char *keyfile = g_build_filename(g_get_user_config_dir(),
                                         "glib-2.0", "settings", "keyfile", NULL);
        gboolean file_ok = g_file_test(keyfile, G_FILE_TEST_IS_REGULAR);

        written_font = g_settings_get_string(iface2, "font-name");
        printf("REUNIX_APPEARANCE_SET keyfile=%s exists=%d value=%s\n",
               keyfile, file_ok ? 1 : 0, written_font);
        check(file_ok, "keyfile-written");
        check(strcmp(written_font, "DejaVu Sans 11") == 0, "set-roundtrip");
        g_free(keyfile);
        g_object_unref(iface2);
    }
    g_settings_set_string(iface, "font-name", orig_font);
    g_settings_sync();
    {
        GSettings *iface3 = g_settings_new("org.mate.interface");
        char *restored = g_settings_get_string(iface3, "font-name");

        check(strcmp(restored, orig_font) == 0, "set-restore");
        printf("REUNIX_APPEARANCE_SET_RESTORE value=%s\n", restored);
        g_free(restored);
        g_object_unref(iface3);
    }
    g_free(orig_font);
    g_free(written_font);
    printf("REUNIX_APPEARANCE_SET_OK\n");

    if (failures == 0)
        printf("REUNIX_APPEARANCE_GSETTINGS_OK\n");

    gtk_init(&argc, &argv);
    settings = gtk_settings_get_default();
    g_object_get(settings,
                 "gtk-theme-name", &gtk_settings_theme,
                 "gtk-icon-theme-name", &gtk_settings_icon,
                 NULL);
    printf("REUNIX_APPEARANCE_GTK_THEME theme=%s icon-theme=%s\n",
           gtk_settings_theme ? gtk_settings_theme : "(null)",
           gtk_settings_icon ? gtk_settings_icon : "(null)");
    check(strcmp(gtk_settings_theme, gtk_theme) == 0, "gtk-theme-applied");
    check(strcmp(gtk_settings_icon, icon_theme) == 0, "gtk-icon-theme-applied");
    g_free(gtk_settings_theme);
    g_free(gtk_settings_icon);

    icon_theme_obj = gtk_icon_theme_get_default();
    pixbuf = gtk_icon_theme_load_icon(icon_theme_obj, menu_icon, 24, 0, &error);
    ok = pixbuf != NULL;
    printf("REUNIX_APPEARANCE_GTK_ICON name=%s loaded=%d%s%s\n",
           menu_icon, ok ? 1 : 0, ok ? "" : " error=",
           ok ? "" : (error ? error->message : "unknown"));
    check(ok, "gtk-icon-load");
    if (pixbuf != NULL)
        g_object_unref(pixbuf);
    if (error != NULL)
        g_clear_error(&error);
    check(gtk_icon_theme_has_icon(icon_theme_obj, menu_icon), "gtk-icon-has");

    icon_path = resolve_theme_icon(icon_theme, menu_icon);
    ok = icon_path != NULL &&
         g_file_test(icon_path, G_FILE_TEST_IS_REGULAR) &&
         strstr(icon_path, "/usr/share/icons/") != NULL;
    printf("REUNIX_APPEARANCE_ICON name=%s file=%s exists=%d\n",
           menu_icon, icon_path ? icon_path : "(none)", ok ? 1 : 0);
    check(ok, "icon-lookup");
    check(g_file_test(icon_path ? icon_path : "", G_FILE_TEST_IS_REGULAR),
          "icon-file");
    g_free(icon_path);

    data_dir = g_get_system_data_dirs()[0];
    if (data_dir == NULL)
        data_dir = "/usr/share";
    css_path = g_strdup_printf("%s/themes/%s/gtk-3.0/gtk.css", data_dir, gtk_theme);
    provider = gtk_css_provider_new();
    gtk_css_provider_load_from_path(provider, css_path, &error);
    ok = (error == NULL);
    printf("REUNIX_APPEARANCE_THEME name=%s css=%s loaded=%d%s%s\n",
           gtk_theme, css_path, ok ? 1 : 0,
           ok ? "" : " error=", ok ? "" : error->message);
    check(ok, "theme-css");
    if (error != NULL)
        g_clear_error(&error);
    g_object_unref(provider);
    g_free(css_path);

    printf("REUNIX_APPEARANCE_RC=%d\n", failures == 0 ? 0 : 1);
    printf(failures == 0 ? "REUNIX_APPEARANCE_OK\n" : "REUNIX_APPEARANCE_FAILED\n");
    return failures == 0 ? 0 : 1;
}
