/* ReUnix project code; not part of original Research Unix V7. */
/*
 * Guest probe for the ReUnix Modern (AT&T SVR4.2) desktop appearance set:
 * proves the GSettings/dconf defaults resolve to the installed icon theme,
 * GTK 3 theme and wallpaper, that GTK resolves the panel menu icon to an
 * installed file, and that the Menta GTK 3 CSS loads cleanly (issue #573).
 */
#include <stdio.h>
#include <string.h>
#include <glib.h>
#include <gio/gio.h>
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
    int ok;

    setvbuf(stdout, NULL, _IONBF, 0);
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
    if (failures == 0)
        printf("REUNIX_APPEARANCE_GSETTINGS_OK\n");

    gtk_init(&argc, &argv);
    settings = gtk_settings_get_default();
    g_object_set(settings,
                 "gtk-theme-name", gtk_theme,
                 "gtk-icon-theme-name", icon_theme,
                 NULL);

    icon_path = resolve_theme_icon(icon_theme, menu_icon);
    ok = icon_path != NULL &&
         g_file_test(icon_path, G_FILE_TEST_IS_REGULAR) &&
         strstr(icon_path, "/usr/share/icons/") != NULL;
    printf("REUNIX_APPEARANCE_ICON name=%s file=%s exists=%d\n",
           menu_icon, icon_path ? icon_path : "(none)", ok ? 1 : 0);
    check(ok, "icon-lookup");
    check(g_file_test(icon_path ? icon_path : "", G_FILE_TEST_IS_REGULAR),
          "icon-file");
    {
        const GdkPixbufFormat *fmt = icon_path != NULL ?
            gdk_pixbuf_get_file_info(icon_path, NULL, NULL) : NULL;
        printf("REUNIX_APPEARANCE_PIXBUF png_loader=%d\n", fmt != NULL ? 1 : 0);
    }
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
