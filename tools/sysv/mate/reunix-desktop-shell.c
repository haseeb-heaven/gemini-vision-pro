/* ReUnix project code; not part of original Research Unix V7.
 * Lightweight MATE-styled desktop shell for AT&T System V R4.2 / UnixWare.
 * Provides desktop background with icons and a bottom panel (menus,
 * launchers, window list, workspace switcher, clock). Plain C11 + GTK 3.
 */
#include <gtk/gtk.h>
#include <gdk/gdkx.h>
#include <gdk-pixbuf/gdk-pixbuf.h>
#include <pango/pangocairo.h>
#include <cairo-xlib.h>
#include <X11/Xlib.h>
#include <X11/Xatom.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>

static Display *xdpy;
static Window xroot;

static GtkWidget *panel;
static GtkWidget *task_box;
static GtkWidget *ws_box;
static GtkWidget *clock_label;
static Window shell_panel_xid;
static GdkRectangle icon_rects[3];


static long ws_count_cache = -1;
static long ws_current_cache = -1;

static GdkPixbuf *load_raw(const char *path, int w, int h, int alpha)
{
    FILE *f;
    int bpp;
    gsize len;
    guchar *buf;

    f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "load_raw: cannot open %s\n", path);
        return NULL;
    }
    bpp = alpha ? 4 : 3;
    len = (gsize)w * (gsize)h * (gsize)bpp;
    buf = g_malloc(len);
    if (fread(buf, 1, len, f) != len) {
        fprintf(stderr, "load_raw: short read %s\n", path);
        fclose(f);
        g_free(buf);
        return NULL;
    }
    fclose(f);
    return gdk_pixbuf_new_from_data(buf, GDK_COLORSPACE_RGB, alpha, 8,
                                    w, h, w * bpp,
                                    (GdkPixbufDestroyNotify)g_free, NULL);
}

static Atom A(const char *name)
{
    return XInternAtom(xdpy, name, False);
}

static void send_client_message(Window target, const char *type,
                                long l0, long l1, long l2)
{
    XEvent ev;

    memset(&ev, 0, sizeof(ev));
    ev.xclient.type = ClientMessage;
    ev.xclient.window = target;
    ev.xclient.message_type = A(type);
    ev.xclient.format = 32;
    ev.xclient.data.l[0] = l0;
    ev.xclient.data.l[1] = l1;
    ev.xclient.data.l[2] = l2;
    XSendEvent(xdpy, target, False,
               SubstructureRedirectMask | SubstructureNotifyMask, &ev);
    XFlush(xdpy);
}

static void launch_command(const char *cmd)
{
    char *argv[4];

    argv[0] = "/bin/sh";
    argv[1] = "-c";
    argv[2] = (char *)cmd;
    argv[3] = NULL;
    g_spawn_async(NULL, argv, NULL,
                  G_SPAWN_DO_NOT_REAP_CHILD | G_SPAWN_SEARCH_PATH,
                  NULL, NULL, NULL, NULL);
}

typedef struct {
    char *name;
    char *exec;
} AppEntry;

static GList *apps;

static void load_apps(void)
{
    GDir *d;
    const char *fn;

    d = g_dir_open("/usr/share/applications", 0, NULL);
    if (!d)
        return;

    while ((fn = g_dir_read_name(d)) != NULL) {
        char *path;
        GKeyFile *kf;
        char *name, *exec;
        char *hidden;
        char *p;

        if (!g_str_has_suffix(fn, ".desktop"))
            continue;
        path = g_build_filename("/usr/share/applications", fn, NULL);
        kf = g_key_file_new();
        if (g_key_file_load_from_file(kf, path, G_KEY_FILE_NONE, NULL)) {
            name = g_key_file_get_string(kf, "Desktop Entry", "Name", NULL);
            exec = g_key_file_get_string(kf, "Desktop Entry", "Exec", NULL);
            hidden = g_key_file_get_string(kf, "Desktop Entry", "NoDisplay", NULL);
            if (name && exec &&
                !(hidden && g_ascii_strcasecmp(hidden, "true") == 0)) {
                AppEntry *e;

                p = strstr(exec, " %");
                if (p)
                    *p = '\0';
                e = g_new0(AppEntry, 1);
                e->name = name;
                e->exec = exec;
                apps = g_list_append(apps, e);
            } else {
                g_free(name);
                g_free(exec);
            }
            g_free(hidden);
        }
        g_key_file_free(kf);
        g_free(path);
    }
    g_dir_close(d);
}

static void on_app_activate(GtkMenuItem *mi, gpointer data)
{
    (void)mi;
    launch_command((const char *)data);
}

static GtkWidget *add_menu_item(GtkWidget *menu, const char *label,
                                const char *cmd)
{
    GtkWidget *mi;

    mi = gtk_menu_item_new_with_label(label);
    if (cmd)
        g_signal_connect_data(mi, "activate",
                              G_CALLBACK(on_app_activate), g_strdup(cmd),
                              (GClosureNotify)(void (*)(void))g_free, 0);
    gtk_menu_shell_append(GTK_MENU_SHELL(menu), mi);
    return mi;
}

static void on_about_activate(GtkMenuItem *mi, gpointer data)
{
    GtkWidget *dlg;

    (void)mi;
    (void)data;
    dlg = gtk_about_dialog_new();
    gtk_about_dialog_set_program_name(GTK_ABOUT_DIALOG(dlg), "ReUnix");
    gtk_about_dialog_set_version(GTK_ABOUT_DIALOG(dlg), "System V R4.2 / UnixWare 1.0");
    gtk_about_dialog_set_comments(GTK_ABOUT_DIALOG(dlg),
        "MATE desktop over AT&T System V, 32-bit x86, plain C.");
    gtk_window_set_position(GTK_WINDOW(dlg), GTK_WIN_POS_CENTER);
    gtk_dialog_run(GTK_DIALOG(dlg));
    gtk_widget_destroy(dlg);
}

static char *get_window_title(Window w)
{
    Atom a;
    Atom type;
    int fmt;
    unsigned long n, after;
    unsigned char *data = NULL;
    char *s;

    a = A("_NET_WM_NAME");
    if (XGetWindowProperty(xdpy, w, a, 0, 256, False, AnyPropertyType,
                           &type, &fmt, &n, &after, &data) == Success && data) {
        s = g_strdup((char *)data);
        XFree(data);
        return s;
    }
    s = NULL;
    if (XFetchName(xdpy, w, &s) && s) {
        char *r = g_strdup(s);
        XFree(s);
        return r;
    }
    return g_strdup("(untitled)");
}

static gboolean window_is_normal(Window w)
{
    XWindowAttributes attrs;
    Atom prop, actual;
    int fmt;
    unsigned long n, after;
    unsigned char *data = NULL;
    gboolean ok = TRUE;

    if (!XGetWindowAttributes(xdpy, w, &attrs))
        return FALSE;
    if (attrs.map_state != IsViewable)
        return FALSE;
    if (attrs.override_redirect)
        return FALSE;

    prop = A("_NET_WM_WINDOW_TYPE");
    if (XGetWindowProperty(xdpy, w, prop, 0, 16, False, XA_ATOM,
                           &actual, &fmt, &n, &after, &data) == Success && data) {
        Atom *types = (Atom *)data;
        unsigned long i;

        for (i = 0; i < n; i++) {
            if (types[i] == A("_NET_WM_WINDOW_TYPE_DESKTOP") ||
                types[i] == A("_NET_WM_WINDOW_TYPE_DOCK") ||
                types[i] == A("_NET_WM_WINDOW_TYPE_TOOLBAR") ||
                types[i] == A("_NET_WM_WINDOW_TYPE_MENU") ||
                types[i] == A("_NET_WM_WINDOW_TYPE_SPLASH")) {
                ok = FALSE;
                break;
            }
        }
        XFree(data);
    }
    return ok;
}

static void on_task_click(GtkButton *b, gpointer data)
{
    Window w;

    (void)data;
    w = (Window)GPOINTER_TO_SIZE(g_object_get_data(G_OBJECT(b), "win"));
    if (!w)
        return;
    send_client_message(w, "_NET_ACTIVE_WINDOW", 1, CurrentTime, 0);
    XRaiseWindow(xdpy, w);
    XFlush(xdpy);
}

static gboolean refresh_tasks(gpointer data)
{
    GList *children, *l;
    Atom actual;
    int fmt;
    unsigned long n, after;
    unsigned char *buf = NULL;
    Window *wins;
    unsigned long i;

    (void)data;
    children = gtk_container_get_children(GTK_CONTAINER(task_box));
    for (l = children; l; l = l->next)
        gtk_widget_destroy(GTK_WIDGET(l->data));
    g_list_free(children);

    if (XGetWindowProperty(xdpy, xroot, A("_NET_CLIENT_LIST"), 0, 256, False,
                           XA_WINDOW, &actual, &fmt, &n, &after,
                           &buf) == Success && buf) {
        wins = (Window *)buf;
        for (i = 0; i < n; i++) {
            char *title;
            GtkWidget *b;

            if (wins[i] == shell_panel_xid)
                continue;
            if (!window_is_normal(wins[i]))
                continue;
            title = get_window_title(wins[i]);
            if (strcmp(title, "ReUnix Panel") == 0) {
                g_free(title);
                continue;
            }
            b = gtk_button_new_with_label(title[0] ? title : "(untitled)");
            g_object_set_data(G_OBJECT(b), "win",
                              GSIZE_TO_POINTER((gsize)wins[i]));
            g_signal_connect(b, "clicked", G_CALLBACK(on_task_click), NULL);
            gtk_widget_set_tooltip_text(b, title);
            gtk_box_pack_start(GTK_BOX(task_box), b, FALSE, FALSE, 0);
            g_free(title);
        }
        XFree(buf);
    }
    gtk_widget_show_all(task_box);
    return TRUE;
}

static void on_ws_click(GtkButton *b, gpointer data)
{
    long idx;

    (void)data;
    idx = (long)GPOINTER_TO_SIZE(g_object_get_data(G_OBJECT(b), "ws"));
    send_client_message(xroot, "_NET_CURRENT_DESKTOP", idx, 0, 0);
}

static long get_cardinal(Window w, const char *prop, long def)
{
    Atom actual;
    int fmt;
    unsigned long n, after;
    unsigned char *buf = NULL;
    long v = def;

    if (XGetWindowProperty(xdpy, w, A(prop), 0, 1, False, XA_CARDINAL,
                           &actual, &fmt, &n, &after, &buf) == Success &&
        buf && n > 0)
        v = *(long *)buf;
    if (buf)
        XFree(buf);
    return v;
}

static gboolean refresh_workspaces(gpointer data)
{
    long count, cur, i;
    GList *children, *l;

    (void)data;
    count = get_cardinal(xroot, "_NET_NUMBER_OF_DESKTOPS", 0);
    if (count <= 0)
        count = 4;
    cur = get_cardinal(xroot, "_NET_CURRENT_DESKTOP", 0);
    if (count == ws_count_cache && cur == ws_current_cache)
        return TRUE;
    ws_count_cache = count;
    ws_current_cache = cur;

    children = gtk_container_get_children(GTK_CONTAINER(ws_box));
    for (l = children; l; l = l->next)
        gtk_widget_destroy(GTK_WIDGET(l->data));
    g_list_free(children);

    for (i = 0; i < count; i++) {
        char lbl[16];
        GtkWidget *b;

        g_snprintf(lbl, sizeof(lbl), "%ld", i + 1);
        b = gtk_button_new_with_label(lbl);
        g_object_set_data(G_OBJECT(b), "ws", GSIZE_TO_POINTER((gsize)i));
        if (i == cur)
            gtk_style_context_add_class(gtk_widget_get_style_context(b),
                                        "ws-current");
        g_signal_connect(b, "clicked", G_CALLBACK(on_ws_click), NULL);
        gtk_box_pack_start(GTK_BOX(ws_box), b, FALSE, FALSE, 0);
    }
    gtk_widget_show_all(ws_box);
    return TRUE;
}

static gboolean tick_clock(gpointer data)
{
    char buf[32];
    time_t t;
    struct tm *tm;

    (void)data;
    t = time(NULL);
    tm = localtime(&t);
    if (tm) {
        strftime(buf, sizeof(buf), "%H:%M", tm);
        gtk_label_set_text(GTK_LABEL(clock_label), buf);
    }
    return TRUE;
}

static void on_desktop_draw(GtkWidget *w, cairo_t *cr, gpointer data)
{
    GdkPixbuf *pb, *scaled;
    int width, height;

    (void)data;
    width = gtk_widget_get_allocated_width(w);
    height = gtk_widget_get_allocated_height(w);
    pb = load_raw("/usr/share/backgrounds/reunix/wall.rgb", 800, 600, 0);
    if (pb) {
        scaled = gdk_pixbuf_scale_simple(pb, width, height, GDK_INTERP_BILINEAR);
        g_object_unref(pb);
        if (scaled) {
            gdk_cairo_set_source_pixbuf(cr, scaled, 0, 0);
            cairo_paint(cr);
            g_object_unref(scaled);
        }
    } else {
        cairo_set_source_rgb(cr, 0.09, 0.11, 0.16);
        cairo_paint(cr);
    }
}

static void on_desktop_realize(GtkWidget *w, gpointer data)
{
    GdkWindow *gw;

    (void)data;
    gw = gtk_widget_get_window(w);
    if (gw) {
        gdk_window_set_override_redirect(gw, TRUE);
        XLowerWindow(xdpy, GDK_WINDOW_XID(gw));
        XFlush(xdpy);
    }
}

static gboolean lower_desktop(gpointer data)
{
    GdkWindow *gw;

    (void)data;
    if (panel) {
        gw = gtk_widget_get_window(panel);
        (void)gw;
    }
    return FALSE;
}

static GtkWidget *make_desktop_icon(const char *raw48, const char *label,
                                    const char *cmd)
{
    GtkWidget *b, *box, *img, *lab;
    GdkPixbuf *pb;

    b = gtk_button_new();
    box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 4);
    pb = load_raw(raw48, 48, 48, 1);
    img = gtk_image_new_from_pixbuf(pb);
    if (pb)
        g_object_unref(pb);
    lab = gtk_label_new(label);
    gtk_box_pack_start(GTK_BOX(box), img, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(box), lab, FALSE, FALSE, 0);
    gtk_container_add(GTK_CONTAINER(b), box);
    g_signal_connect_data(b, "clicked", G_CALLBACK(on_app_activate),
                          g_strdup(cmd),
                          (GClosureNotify)(void (*)(void))g_free, 0);
    return b;
}

static GtkWidget *make_launcher_block(const char *icon_raw,
                                      const char *tooltip, const char *cmd)
{
    GtkWidget *b, *img;
    GdkPixbuf *pb;

    b = gtk_button_new();
    pb = load_raw(icon_raw, 24, 24, 1);
    img = gtk_image_new_from_pixbuf(pb);
    if (pb)
        g_object_unref(pb);
    gtk_container_add(GTK_CONTAINER(b), img);
    gtk_widget_set_tooltip_text(b, tooltip);
    g_signal_connect_data(b, "clicked", G_CALLBACK(on_app_activate),
                          g_strdup(cmd),
                          (GClosureNotify)(void (*)(void))g_free, 0);
    return b;
}

static void apply_panel_strut(GtkWidget *w)
{
    GdkWindow *gw;
    Window xid;
    long strut[12];
    int sh;

    gw = gtk_widget_get_window(w);
    if (!gw)
        return;
    xid = GDK_WINDOW_XID(gw);
    sh = gdk_screen_height();
    memset(strut, 0, sizeof(strut));
    strut[3] = 32;
    strut[10] = 0;
    strut[11] = gdk_screen_width() - 1;
    XChangeProperty(xdpy, xid, A("_NET_WM_STRUT_PARTIAL"), XA_CARDINAL, 32,
                    PropModeReplace, (unsigned char *)strut, 12);
    XChangeProperty(xdpy, xid, A("_NET_WM_STRUT"), XA_CARDINAL, 32,
                    PropModeReplace, (unsigned char *)strut, 4);
    XFlush(xdpy);
    (void)sh;
}

static void on_panel_realize(GtkWidget *w, gpointer data)
{
    (void)data;
    GdkWindow *gw = gtk_widget_get_window(w);

    if (gw)
        shell_panel_xid = GDK_WINDOW_XID(gw);
    apply_panel_strut(w);
    gtk_window_move(GTK_WINDOW(w), 0, gdk_screen_height() - 32);
}

static void on_menu_button_clicked(GtkButton *b, gpointer data)
{
    GtkWidget *menu = GTK_WIDGET(data);

    gtk_menu_popup_at_widget(GTK_MENU(menu), GTK_WIDGET(b),
                             GDK_GRAVITY_NORTH_WEST, GDK_GRAVITY_SOUTH_WEST, NULL);
}

static GtkWidget *make_menu_button(const char *label, GtkWidget *menu)
{
    GtkWidget *b;

    gtk_widget_show_all(menu);
    b = gtk_button_new_with_label(label);
    g_signal_connect(b, "clicked", G_CALLBACK(on_menu_button_clicked), menu);
    return b;
}

int main(int argc, char **argv)
{
    GdkScreen *screen;
    GtkCssProvider *css;
    GtkWidget *dwin, *cover, *area, *ibox;
    GtkWidget *pbox, *apps_menu, *places_menu, *sys_menu;
    GtkWidget *mb;
    int sw, sh;
    GList *l;

    setvbuf(stderr, NULL, _IONBF, 0);
    fprintf(stderr, "shell: start\n");
    gtk_init(&argc, &argv);
    fprintf(stderr, "shell: gtk_init ok\n");
    xdpy = GDK_DISPLAY_XDISPLAY(gdk_display_get_default());
    xroot = DefaultRootWindow(xdpy);
    screen = gdk_screen_get_default();
    sw = gdk_screen_get_width(screen);
    sh = gdk_screen_get_height(screen);

    css = gtk_css_provider_new();
    gtk_css_provider_load_from_data(css,
        "#panel { background-color: #23232f; border-top: 1px solid #3d3d52; }\n"
        "#panel button { background: transparent; border: none; box-shadow: none;"
        " padding: 2px 6px; min-height: 0; min-width: 0; }\n"
        "#panel button:hover { background-color: rgba(255,255,255,0.14); }\n"
        "#panel label { color: #e8e8f0; font-size: 10pt; }\n"
        "#panel button.ws-current { background-color: #2f7bd8; }\n"
        "#panel button.ws-current label { color: #ffffff; }\n"
        "#desktop-root button { background: transparent; border: none;"
        " box-shadow: none; padding: 4px; }\n"
        "#desktop-root button:hover { background-color: rgba(255,255,255,0.12); }\n"
        "#desktop-root label { color: #ffffff; font-size: 10pt;"
        " text-shadow: 0 1px 2px rgba(0,0,0,0.95); }\n",
        -1, NULL);
    gtk_style_context_add_provider_for_screen(screen,
        GTK_STYLE_PROVIDER(css), GTK_STYLE_PROVIDER_PRIORITY_APPLICATION);

    load_apps();

    apps_menu = gtk_menu_new();
    for (l = apps; l; l = l->next) {
        AppEntry *e = l->data;

        add_menu_item(apps_menu, e->name, e->exec);
    }

    places_menu = gtk_menu_new();
    add_menu_item(places_menu, "Home Folder",
        "/usr/local/mate/bin/caja --no-desktop --browser /usr/local/mate/home");
    add_menu_item(places_menu, "File System",
        "/usr/local/mate/bin/caja --no-desktop --browser /");
    add_menu_item(places_menu, "Work Folder",
        "/usr/local/mate/bin/caja --no-desktop --browser /work");

    sys_menu = gtk_menu_new();
    add_menu_item(sys_menu, "File Manager",
        "/usr/local/mate/bin/caja --no-desktop --browser /usr/local/mate/home");
    add_menu_item(sys_menu, "Terminal", "/usr/X/bin/xterm");
    add_menu_item(sys_menu, "Text Editor (vi)",
        "/usr/X/bin/xterm -e /usr/bin/vi");
    {
        GtkWidget *sep = gtk_separator_menu_item_new();
        GtkWidget *ab;

        gtk_menu_shell_append(GTK_MENU_SHELL(sys_menu), sep);
        ab = gtk_menu_item_new_with_label("About ReUnix");
        g_signal_connect(ab, "activate", G_CALLBACK(on_about_activate), NULL);
        gtk_menu_shell_append(GTK_MENU_SHELL(sys_menu), ab);
    }

    dwin = gtk_window_new(GTK_WINDOW_TOPLEVEL);
    gtk_window_set_title(GTK_WINDOW(dwin), "ReUnix Desktop");
    gtk_window_set_decorated(GTK_WINDOW(dwin), FALSE);
    gtk_window_set_skip_taskbar_hint(GTK_WINDOW(dwin), TRUE);
    gtk_window_set_skip_pager_hint(GTK_WINDOW(dwin), TRUE);
    gtk_window_set_default_size(GTK_WINDOW(dwin), sw, sh);
    gtk_window_move(GTK_WINDOW(dwin), 0, 0);
    g_signal_connect(dwin, "realize", G_CALLBACK(on_desktop_realize), NULL);
    cover = gtk_overlay_new();
    area = gtk_drawing_area_new();
    gtk_widget_set_size_request(area, sw, sh);
    g_signal_connect(area, "draw", G_CALLBACK(on_desktop_draw), NULL);
    gtk_container_add(GTK_CONTAINER(cover), area);
    ibox = gtk_box_new(GTK_ORIENTATION_VERTICAL, 10);
    gtk_widget_set_halign(ibox, GTK_ALIGN_START);
    gtk_widget_set_valign(ibox, GTK_ALIGN_START);
    gtk_widget_set_margin_start(ibox, 14);
    gtk_widget_set_margin_top(ibox, 14);
    gtk_box_pack_start(GTK_BOX(ibox),
        make_desktop_icon("/usr/share/reunix/icons/home48.raw", "Home",
            "/usr/local/mate/bin/caja --no-desktop --browser /usr/local/mate/home"),
        FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(ibox),
        make_desktop_icon("/usr/share/reunix/icons/files48.raw", "File System",
            "/usr/local/mate/bin/caja --no-desktop --browser /"),
        FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(ibox),
        make_desktop_icon("/usr/share/reunix/icons/folder48.raw", "Work",
            "/usr/local/mate/bin/caja --no-desktop --browser /work"),
        FALSE, FALSE, 0);
    gtk_overlay_add_overlay(GTK_OVERLAY(cover), ibox);
    gtk_container_add(GTK_CONTAINER(dwin), cover);

    panel = gtk_window_new(GTK_WINDOW_TOPLEVEL);
    gtk_window_set_title(GTK_WINDOW(panel), "ReUnix Panel");
    gtk_window_set_type_hint(GTK_WINDOW(panel), GDK_WINDOW_TYPE_HINT_DOCK);
    gtk_window_set_decorated(GTK_WINDOW(panel), FALSE);
    gtk_window_set_keep_above(GTK_WINDOW(panel), TRUE);
    gtk_window_set_skip_taskbar_hint(GTK_WINDOW(panel), TRUE);
    gtk_window_set_skip_pager_hint(GTK_WINDOW(panel), TRUE);
    gtk_window_set_resizable(GTK_WINDOW(panel), FALSE);
    gtk_widget_set_size_request(panel, sw, 32);
    gtk_window_set_default_size(GTK_WINDOW(panel), sw, 32);
    g_signal_connect(panel, "realize", G_CALLBACK(on_panel_realize), NULL);
    g_signal_connect(panel, "map-event", G_CALLBACK(on_panel_realize), NULL);

    pbox = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 2);
    gtk_widget_set_name(pbox, "panel");
    gtk_container_add(GTK_CONTAINER(panel), pbox);

    mb = make_menu_button("Applications", apps_menu);
    gtk_box_pack_start(GTK_BOX(pbox), mb, FALSE, FALSE, 0);
    mb = make_menu_button("Places", places_menu);
    gtk_box_pack_start(GTK_BOX(pbox), mb, FALSE, FALSE, 0);
    mb = make_menu_button("System", sys_menu);
    gtk_box_pack_start(GTK_BOX(pbox), mb, FALSE, FALSE, 0);

    gtk_box_pack_start(GTK_BOX(pbox),
        make_launcher_block("/usr/share/reunix/icons/files24.raw", "Files",
            "/usr/local/mate/bin/caja --no-desktop --browser /usr/local/mate/home"),
        FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(pbox),
        make_launcher_block("/usr/share/reunix/icons/term24.raw", "Terminal",
            "/usr/X/bin/xterm"),
        FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(pbox),
        make_launcher_block("/usr/share/reunix/icons/edit24.raw", "Text Editor (vi)",
            "/usr/X/bin/xterm -e /usr/bin/vi"),
        FALSE, FALSE, 0);

    task_box = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 2);
    gtk_box_pack_start(GTK_BOX(pbox), task_box, TRUE, TRUE, 0);

    ws_box = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 2);
    gtk_box_pack_start(GTK_BOX(pbox), ws_box, FALSE, FALSE, 0);

    clock_label = gtk_label_new("--:--");
    gtk_widget_set_margin_end(clock_label, 8);
    gtk_box_pack_start(GTK_BOX(pbox), clock_label, FALSE, FALSE, 0);

    gtk_widget_show_all(dwin);
    gtk_widget_show_all(panel);
    fprintf(stderr, "shell: windows shown\n");

    refresh_tasks(NULL);
    refresh_workspaces(NULL);
    tick_clock(NULL);
    g_timeout_add(1000, refresh_tasks, NULL);
    g_timeout_add(1000, refresh_workspaces, NULL);
    g_timeout_add(1000, tick_clock, NULL);

    fprintf(stderr, "shell: entering main loop\n");
    gtk_main();
    return 0;
}
