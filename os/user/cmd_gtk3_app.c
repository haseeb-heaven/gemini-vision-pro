/* ReUnix project code; not part of original Research Unix V7.
 * ReUnix Notes - a real GTK 3 desktop application for AT&T SVR4.2
 * (UnixWare 1.0). Builds an editor window with a menu bar, toolbar,
 * document sidebar, system overview panel, text view and status bar,
 * and reports server-side pixel read-backs so the harness can prove that
 * Pango/HarfBuzz/Cairo rendered real glyphs. */

#include <gtk/gtk.h>
#include <gdk/gdkx.h>
#include <X11/Xlib.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static GtkWidget *app_textview;
static GtkWidget *app_stats;
static GtkWidget *app_window;
static int app_probe_done;
static int app_probe_scheduled;
static gboolean app_quit(gpointer data);
static void app_touch_ready_marker(void)
{
    FILE *f = fopen("/tmp/gtk3app-probed", "w");
    if (f != NULL) {
        fputs("ok\n", f);
        fclose(f);
    }
}

static void set_font(GtkWidget *widget, const char *spec)
{
    PangoFontDescription *fd = pango_font_description_from_string(spec);
    gtk_widget_override_font(widget, fd);
    pango_font_description_free(fd);
}

static int probe_text_region(Display *dpy, Window xid, int x, int y,
                             int w, int h, const char *tag)
{
    XImage *img;
    int xx;
    int yy;
    int hist[256];
    int row_ink[256];
    int ink = 0;
    int levels = 0;
    int rows = 0;
    int thick_rows = 0;
    int max_row = 0;
    int bg = 0;
    int best = -1;

    if (w <= 0 || h <= 0)
        return 0;
    if (w > 700)
        w = 700;
    if (h > 400)
        h = 400;
    if ((long)w * (long)h > 16000L) {
        h = (int)(16000L / (long)w);
        if (h < 1)
            h = 1;
    }
    img = XGetImage(dpy, xid, x, y, (unsigned int)w, (unsigned int)h,
                    AllPlanes, ZPixmap);
    if (img == NULL) {
        printf("REUNIX_GTK3_APP_%s_FAIL xid=0x%lx x=%d y=%d w=%d h=%d\n",
               tag, (unsigned long)xid, x, y, w, h);
        return 0;
    }
    memset(hist, 0, sizeof(hist));
    for (yy = 0; yy < h; yy++) {
        for (xx = 0; xx < w; xx++) {
            unsigned long px = XGetPixel(img, xx, yy);
            unsigned int r = (unsigned int)((px >> 16) & 0xffUL);
            unsigned int g = (unsigned int)((px >> 8) & 0xffUL);
            unsigned int b = (unsigned int)(px & 0xffUL);
            int lum = (int)((r * 30U + g * 59U + b * 11U) / 100U);
            hist[lum & 0xff]++;
        }
    }
    for (yy = 0; yy < 256; yy++) {
        if (hist[yy] > best) {
            best = hist[yy];
            bg = yy;
        }
    }
    memset(row_ink, 0, sizeof(row_ink));
    for (yy = 0; yy < h; yy++) {
        for (xx = 0; xx < w; xx++) {
            unsigned long px = XGetPixel(img, xx, yy);
            unsigned int r = (unsigned int)((px >> 16) & 0xffUL);
            unsigned int g = (unsigned int)((px >> 8) & 0xffUL);
            unsigned int b = (unsigned int)(px & 0xffUL);
            int lum = (int)((r * 30U + g * 59U + b * 11U) / 100U);
            int diff = lum - bg;
            if (diff < 0)
                diff = -diff;
            if (diff > 40) {
                ink++;
                row_ink[yy]++;
                hist[lum & 0xff] |= 0x10000;
            }
        }
    }
    for (yy = 0; yy < 256; yy++) {
        if ((hist[yy] & 0x10000) != 0)
            levels++;
    }
    for (yy = 0; yy < h; yy++) {
        if (row_ink[yy] > 0)
            rows++;
        if (row_ink[yy] > max_row)
            max_row = row_ink[yy];
    }
    for (yy = 0; yy < h; yy++) {
        if (max_row > 0 && row_ink[yy] >= 3 && row_ink[yy] * 4 >= max_row)
            thick_rows++;
    }
    printf("REUNIX_GTK3_APP_%s xid=0x%lx x=%d y=%d w=%d h=%d ink=%d levels=%d rows=%d thick_rows=%d max_row=%d bg=%d\n",
           tag, (unsigned long)xid, x, y, w, h, ink, levels, rows, thick_rows,
           max_row, bg);
    XDestroyImage(img);
    return ink;
}

static gboolean app_probe(gpointer data)
{
    GtkWidget *widget = (GtkWidget *)data;
    GdkWindow *gw = gtk_widget_get_window(widget);
    Window xid;
    Display *dpy;
    XWindowAttributes wa;
    Window qroot = 0;
    Window qparent = 0;
    Window *qkids = NULL;
    unsigned int qn = 0;
    int st;

    if (app_probe_done)
        return G_SOURCE_REMOVE;
    app_probe_done = 1;
    if (gw == NULL) {
        printf("REUNIX_GTK3_APP_PROBE_FAIL no-window\n");
        fflush(stdout);
        return G_SOURCE_REMOVE;
    }
    xid = gdk_x11_window_get_xid(gw);
    dpy = gdk_x11_get_default_xdisplay();
    memset(&wa, 0, sizeof(wa));
    st = XGetWindowAttributes(dpy, xid, &wa);
    if (st == 0) {
        memset(&wa, 0, sizeof(wa));
        st = XGetWindowAttributes(dpy, xid, &wa);
    }
    printf("REUNIX_GTK3_APP_ATTR st=%d map=%d %dx%d depth=%d class=%d mask=0x%lx mapped=%d\n",
           st, wa.map_state, wa.width, wa.height, wa.depth, wa.c_class,
           (unsigned long)wa.your_event_mask,
           gtk_widget_get_mapped(widget) ? 1 : 0);
    st = XQueryTree(dpy, DefaultRootWindow(dpy), &qroot, &qparent, &qkids, &qn);
    printf("REUNIX_GTK3_APP_TREE st=%d n=%u\n", st, qn);
    if (qkids != NULL)
        XFree(qkids);

    if (app_textview != NULL) {
        int tx = 0;
        int ty = 0;
        if (gtk_widget_translate_coordinates(app_textview, widget, 0, 0, &tx, &ty)) {
            int tw = gtk_widget_get_allocated_width(app_textview);
            int th = gtk_widget_get_allocated_height(app_textview);
            probe_text_region(dpy, xid, tx, ty, tw, th, "TEXT");
        }
    }
    if (app_stats != NULL) {
        int sx = 0;
        int sy = 0;
        if (gtk_widget_translate_coordinates(app_stats, widget, 0, 0, &sx, &sy)) {
            int sw = gtk_widget_get_allocated_width(app_stats);
            int sh = gtk_widget_get_allocated_height(app_stats);
            printf("REUNIX_GTK3_APP_STATS_DRAW w=%d h=%d\n", sw, sh);
            probe_text_region(dpy, xid, sx, sy, sw, sh, "STATS");
        }
    }
    fflush(stdout);
    app_touch_ready_marker();
    g_timeout_add(4000, app_quit, NULL);
    return G_SOURCE_REMOVE;
}

static int app_draw_count;

static gboolean app_probe_late(gpointer data)
{
    GtkWidget *widget = (GtkWidget *)data;
    GdkWindow *gw = gtk_widget_get_window(widget);
    Window xid;
    Display *dpy;
    XWindowAttributes wa;

    if (gw == NULL)
        return G_SOURCE_REMOVE;
    xid = gdk_x11_window_get_xid(gw);
    dpy = gdk_x11_get_default_xdisplay();
    memset(&wa, 0, sizeof(wa));
    if (XGetWindowAttributes(dpy, xid, &wa) != 0)
        printf("REUNIX_GTK3_APP_LATE_ATTR xid=0x%lx map=%d %dx%d\n",
               (unsigned long)xid, wa.map_state, wa.width, wa.height);
    if (app_textview != NULL) {
        int tx = 0;
        int ty = 0;
        if (gtk_widget_translate_coordinates(app_textview, widget, 0, 0, &tx, &ty)) {
            int tw = gtk_widget_get_allocated_width(app_textview);
            int th = gtk_widget_get_allocated_height(app_textview);
            int ink = probe_text_region(dpy, xid, tx, ty, tw, th, "LATE_TEXT");
            if (ink > 0) {
                FILE *f = fopen("/tmp/gtk3app-painted", "w");
                if (f != NULL) {
                    fputs("ok\n", f);
                    fclose(f);
                }
            }
        }
    }
    fflush(stdout);
    return G_SOURCE_REMOVE;
}

static gboolean app_drawn(GtkWidget *widget, cairo_t *cr, gpointer data)
{
    (void)widget;
    (void)cr;
    (void)data;
    app_draw_count++;
    if (app_draw_count <= 12) {
        printf("REUNIX_GTK3_APP_DRAW n=%d\n", app_draw_count);
        fflush(stdout);
    }
    if (!app_probe_scheduled) {
        app_probe_scheduled = 1;
        printf("REUNIX_GTK3_APP_DRAWN\n");
        fflush(stdout);
        g_timeout_add(1200, app_probe, app_window);
        g_timeout_add(10000, app_probe_late, app_window);
    }
    return FALSE;
}

static gboolean app_quit(gpointer data)
{
    (void)data;
    gtk_main_quit();
    return G_SOURCE_REMOVE;
}

static void add_menu(GtkWidget *bar, const char *name,
                     const char *const *items, int count)
{
    GtkWidget *top = gtk_menu_item_new_with_label(name);
    GtkWidget *menu = gtk_menu_new();
    int i;

    for (i = 0; i < count; i++) {
        if (items[i] == NULL) {
            gtk_menu_shell_append(GTK_MENU_SHELL(menu),
                                  gtk_separator_menu_item_new());
        } else {
            gtk_menu_shell_append(GTK_MENU_SHELL(menu),
                                  gtk_menu_item_new_with_label(items[i]));
        }
    }
    gtk_menu_item_set_submenu(GTK_MENU_ITEM(top), menu);
    gtk_menu_shell_append(GTK_MENU_SHELL(bar), top);
}

static GtkWidget *add_doc_row(GtkWidget *list, const char *name, const char *meta)
{
    GtkWidget *row = gtk_list_box_row_new();
    GtkWidget *box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
    GtkWidget *title = gtk_label_new(name);
    GtkWidget *sub = gtk_label_new(meta);

    gtk_label_set_xalign(GTK_LABEL(title), 0.0f);
    gtk_label_set_xalign(GTK_LABEL(sub), 0.0f);
    set_font(title, "DejaVu Sans 10");
    set_font(sub, "DejaVu Sans 8");
    gtk_box_pack_start(GTK_BOX(box), title, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(box), sub, FALSE, FALSE, 0);
    gtk_container_add(GTK_CONTAINER(row), box);
    gtk_container_add(GTK_CONTAINER(list), row);
    return row;
}

static GtkWidget *make_textview(void)
{
    GtkWidget *view = gtk_label_new(
        "ReUnix Notes\n"
        "AT&T System V Release 4.2 (UnixWare 1.0)\n"
        "\n"
        "This is a real GTK 3.24.38 application running on the ReUnix X11\n"
        "server. Pango, HarfBuzz, FreeType and Cairo rasterise every glyph\n"
        "from the bundled DejaVu Sans and DejaVu Sans Mono fonts.\n"
        "\n"
        "What you are looking at\n"
        "  - a GTK menu bar, toolbar and document sidebar\n"
        "  - a wrapped, anti-aliased document view\n"
        "  - a system overview panel with live progress bars\n"
        "  - the ReUnix window manager title bar around the window\n"
        "\n"
        "Everything here stays plain C11 on 32-bit x86.\n");

    gtk_label_set_xalign(GTK_LABEL(view), 0.0f);
    gtk_label_set_yalign(GTK_LABEL(view), 0.0f);
    gtk_widget_set_margin_start(view, 14);
    gtk_widget_set_margin_end(view, 14);
    gtk_widget_set_margin_top(view, 12);
    gtk_widget_set_margin_bottom(view, 12);
    set_font(view, "DejaVu Sans 10");
    return view;
}

static void add_button(GtkWidget *box, const char *label)
{
    GtkWidget *button = gtk_button_new_with_label(label);
    gtk_box_pack_start(GTK_BOX(box), button, FALSE, FALSE, 0);
}

static GtkWidget *add_stat_row(GtkWidget *box, const char *label,
                               double fraction, const char *text)
{
    GtkWidget *row = gtk_box_new(GTK_ORIENTATION_VERTICAL, 1);
    GtkWidget *caption = gtk_label_new(label);
    GtkWidget *bar = gtk_progress_bar_new();

    gtk_label_set_xalign(GTK_LABEL(caption), 0.0f);
    set_font(caption, "DejaVu Sans 9");
    gtk_progress_bar_set_fraction(GTK_PROGRESS_BAR(bar), fraction);
    gtk_progress_bar_set_text(GTK_PROGRESS_BAR(bar), text);
    gtk_box_pack_start(GTK_BOX(row), caption, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(row), bar, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(box), row, FALSE, FALSE, 0);
    return row;
}

int main(int argc, char **argv)
{
    GtkWidget *root;
    GtkWidget *menubar;
    GtkWidget *toolbar;
    GtkWidget *paned;
    GtkWidget *sidebar;
    GtkWidget *docs;
    GtkWidget *title;
    GtkWidget *editor;
    GtkWidget *status;
    GdkScreen *screen;
    int hold_ms = 2500;
    int i;

    gtk_init(&argc, &argv);
    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--hold") == 0 && i + 1 < argc)
            hold_ms = atoi(argv[i + 1]);
    }
    printf("REUNIX_GTK3_APP_INIT gtk=%d.%d.%d\n", gtk_get_major_version(),
           gtk_get_minor_version(), gtk_get_micro_version());
    screen = gdk_screen_get_default();
    printf("REUNIX_GTK3_APP_SCREEN %dx%d\n", gdk_screen_get_width(screen),
           gdk_screen_get_height(screen));
    fflush(stdout);

    app_window = gtk_window_new(GTK_WINDOW_TOPLEVEL);
    gtk_window_set_title(GTK_WINDOW(app_window), "ReUnix Notes - welcome.txt");
    gtk_window_set_default_size(GTK_WINDOW(app_window), 700, 470);
    gtk_window_move(GTK_WINDOW(app_window), 40, 40);
    g_signal_connect(app_window, "destroy", G_CALLBACK(gtk_main_quit), NULL);

    root = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);

    menubar = gtk_menu_bar_new();
    {
        static const char *const file_items[] = {
            "New", "Open...", "Save", "Save As...", NULL, "Quit"
        };
        static const char *const edit_items[] = {
            "Undo", "Redo", NULL, "Cut", "Copy", "Paste"
        };
        static const char *const view_items[] = {
            "Sidebar", "Zoom In", "Zoom Out", "Full Screen"
        };
        static const char *const help_items[] = { "About ReUnix Notes" };
        add_menu(menubar, "File", file_items, 6);
        add_menu(menubar, "Edit", edit_items, 6);
        add_menu(menubar, "View", view_items, 4);
        add_menu(menubar, "Help", help_items, 1);
    }
    gtk_box_pack_start(GTK_BOX(root), menubar, FALSE, FALSE, 0);

    toolbar = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 4);
    add_button(toolbar, "New");
    add_button(toolbar, "Open");
    add_button(toolbar, "Save");
    add_button(toolbar, "Cut");
    add_button(toolbar, "Copy");
    add_button(toolbar, "Paste");
    gtk_box_pack_start(GTK_BOX(root), toolbar, FALSE, FALSE, 4);

    paned = gtk_paned_new(GTK_ORIENTATION_HORIZONTAL);
    sidebar = gtk_box_new(GTK_ORIENTATION_VERTICAL, 4);
    gtk_widget_set_size_request(sidebar, 205, -1);
    title = gtk_label_new("DOCUMENTS");
    gtk_label_set_xalign(GTK_LABEL(title), 0.0f);
    set_font(title, "DejaVu Sans Bold 9");
    gtk_box_pack_start(GTK_BOX(sidebar), title, FALSE, FALSE, 6);

    docs = gtk_list_box_new();
    gtk_list_box_set_selection_mode(GTK_LIST_BOX(docs), GTK_SELECTION_SINGLE);
    add_doc_row(docs, "welcome.txt", "1.2 KB  -  today");
    add_doc_row(docs, "release-notes.txt", "3.4 KB  -  today");
    add_doc_row(docs, "todo.txt", "0.8 KB  -  yesterday");
    add_doc_row(docs, "reunix.conf", "512 B  -  yesterday");
    gtk_box_pack_start(GTK_BOX(sidebar), docs, FALSE, FALSE, 0);

    app_stats = gtk_box_new(GTK_ORIENTATION_VERTICAL, 4);
    gtk_widget_set_size_request(app_stats, 190, 120);
    title = gtk_label_new("System overview");
    gtk_label_set_xalign(GTK_LABEL(title), 0.0f);
    set_font(title, "DejaVu Sans Bold 9");
    gtk_box_pack_start(GTK_BOX(app_stats), title, FALSE, FALSE, 0);
    add_stat_row(app_stats, "CPU", 0.14, "14%");
    add_stat_row(app_stats, "Memory", 0.42, "42%");
    add_stat_row(app_stats, "Disk", 0.61, "61%");
    gtk_box_pack_end(GTK_BOX(sidebar), app_stats, FALSE, FALSE, 8);

    editor = make_textview();
    app_textview = editor;
    gtk_paned_pack1(GTK_PANED(paned), sidebar, FALSE, FALSE);
    gtk_paned_pack2(GTK_PANED(paned), editor, TRUE, FALSE);
    gtk_box_pack_start(GTK_BOX(root), paned, TRUE, TRUE, 0);

    status = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 18);
    {
        GtkWidget *left = gtk_label_new("ReUnix Modern  |  GTK 3.24.38 on AT&T System V");
        GtkWidget *right = gtk_label_new("Ln 1, Col 1  |  UTF-8  |  DejaVu Sans");
        gtk_label_set_xalign(GTK_LABEL(left), 0.0f);
        gtk_label_set_xalign(GTK_LABEL(right), 1.0f);
        set_font(left, "DejaVu Sans 9");
        set_font(right, "DejaVu Sans 9");
        gtk_box_pack_start(GTK_BOX(status), left, TRUE, TRUE, 0);
        gtk_box_pack_start(GTK_BOX(status), right, FALSE, FALSE, 0);
    }
    gtk_box_pack_start(GTK_BOX(root), status, FALSE, FALSE, 4);

    gtk_container_add(GTK_CONTAINER(app_window), root);
    g_signal_connect_after(app_window, "draw", G_CALLBACK(app_drawn), NULL);
    gtk_widget_show_all(app_window);
    printf("REUNIX_GTK3_APP_SHOWN title=ReUnix Notes - welcome.txt\n");
    fflush(stdout);
    g_timeout_add(15000, app_probe, app_window);
    g_timeout_add(25000, app_probe_late, app_window);
    g_timeout_add((guint)hold_ms, app_quit, NULL);
    gtk_main();
    printf("REUNIX_GTK3_APP_OK\n");
    fflush(stdout);
    return 0;
}
