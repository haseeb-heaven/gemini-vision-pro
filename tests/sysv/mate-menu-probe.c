/* ReUnix project code; not part of original AT&T Unix.
 * Guest probe for the MATE Applications menu: loads mate-applications.menu
 * through libmate-menu, walks the tree and verifies every desktop entry has
 * an icon that the staged MATE icon theme can resolve. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <matemenu-tree.h>
#include <gtk/gtk.h>

static int total_entries = 0;
static int missing_icons = 0;
static int category_errors = 0;
static GtkIconTheme *icon_theme = NULL;
static const char *current_dir = "";

static const char *icon_name_from_gicon(GIcon *icon)
{
    if (icon == NULL)
        return NULL;
    if (G_IS_THEMED_ICON(icon)) {
        const gchar *const *names = g_themed_icon_get_names(G_THEMED_ICON(icon));
        if (names && names[0])
            return names[0];
    }
    return NULL;
}

static void check_icon(const char *kind, const char *id, const char *icon_name)
{
    gboolean ok = FALSE;
    if (icon_name != NULL && icon_theme != NULL)
        ok = gtk_icon_theme_has_icon(icon_theme, icon_name);
    printf("REUNIX_MENU_ICON %s %s %s %s\n", kind, id,
           icon_name ? icon_name : "(none)", ok ? "OK" : "MISSING");
    if (!ok)
        missing_icons++;
}

static void walk(MateMenuTreeDirectory *dir, int depth)
{
    MateMenuTreeIter *iter = matemenu_tree_directory_iter(dir);
    MateMenuTreeItemType type;
    const char *saved = current_dir;

    current_dir = matemenu_tree_directory_get_name(dir);
    while ((type = matemenu_tree_iter_next(iter)) != MATEMENU_TREE_ITEM_INVALID) {
        if (type == MATEMENU_TREE_ITEM_DIRECTORY) {
            MateMenuTreeDirectory *sub = matemenu_tree_iter_get_directory(iter);
            const char *name = matemenu_tree_directory_get_name(sub);
            GIcon *dic = matemenu_tree_directory_get_icon(sub);
            const char *icon_name = icon_name_from_gicon(dic);
            printf("REUNIX_MENU_DIR %s %s\n", name ? name : "(null)",
                   icon_name ? icon_name : "(none)");
            check_icon("dir", name ? name : "(null)", icon_name);
            walk(sub, depth + 1);
        } else if (type == MATEMENU_TREE_ITEM_ENTRY) {
            MateMenuTreeEntry *e = matemenu_tree_iter_get_entry(iter);
            const char *id = matemenu_tree_entry_get_desktop_file_id(e);
            GDesktopAppInfo *info = matemenu_tree_entry_get_app_info(e);
            const char *name = info ? g_app_info_get_name(G_APP_INFO(info)) : NULL;
            const char *icon_name = info ? icon_name_from_gicon(g_app_info_get_icon(G_APP_INFO(info))) : NULL;
            printf("REUNIX_MENU_ENTRY %s %s %s\n", current_dir,
                   id ? id : "?", name ? name : "?");
            check_icon("entry", id ? id : "?", icon_name);
            if (strncmp(id ? id : "", "U", 1) == 0 || strncmp(id ? id : "", "ORIGINAL-", 9) == 0) {
                gboolean accessory = g_strcmp0(current_dir, "Accessories") == 0;
                gboolean system = g_strcmp0(current_dir, "System Tools") == 0;
                if (!accessory && !system)
                    category_errors++;
            }
            total_entries++;
            if (info)
                g_object_unref(info);
        }
    }
    current_dir = saved;
    matemenu_tree_iter_unref(iter);
}

int main(void)
{
    GError *error = NULL;
    MateMenuTree *tree = matemenu_tree_new("mate-applications.menu", MATEMENU_TREE_FLAGS_SORT_DISPLAY_NAME);
    if (!matemenu_tree_load_sync(tree, &error)) {
        printf("REUNIX_MENU_ERROR %s\n", error ? error->message : "unknown");
        return 1;
    }
    icon_theme = gtk_icon_theme_new();
    gtk_icon_theme_set_custom_theme(icon_theme, "mate");

    printf("REUNIX_MENU_FILE %s\n", matemenu_tree_get_canonical_menu_path(tree));
    MateMenuTreeDirectory *root = matemenu_tree_get_root_directory(tree);
    printf("REUNIX_MENU_ROOT %s\n", matemenu_tree_directory_get_name(root));
    walk(root, 0);
    printf("REUNIX_MENU_TOTAL %d\n", total_entries);
    printf("REUNIX_MENU_MISSING_ICONS %d\n", missing_icons);
    printf("REUNIX_MENU_CATEGORY_ERRORS %d\n", category_errors);
    if (total_entries != 10 || missing_icons != 0 || category_errors != 0)
        return 2;
    printf("REUNIX_MENU_OK\n");
    return 0;
}
