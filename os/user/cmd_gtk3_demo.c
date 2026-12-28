/* ReUnix project code; not part of original Research Unix V7.
 * Real GTK 3 demo application for AT&T SVR4.2 (UnixWare 1.0).
 * Builds a GtkWindow with a label, a button and a cairo drawing area,
 * shows it through the ReUnix X11 server, and probes the server-side
 * window state (attributes, tree, pixels painted by GTK/cairo) with
 * plain Xlib. */

#include <gtk/gtk.h>
#include <gdk/gdkx.h>
#include <X11/Xlib.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static GtkWidget *demo_area;
static GtkWidget *demo_label;
static int demo_draw_w;
static int demo_draw_h;
static int probe_attempts;

static void probe_glyphs(Display *dpy, Window xid, int x, int y, int w, int h,
                         const char *tag)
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

    if (w <= 0 || h <= 0 || w > 700 || h > 256)
        return;
    img = XGetImage(dpy, xid, x, y, (unsigned int)w, (unsigned int)h,
                    AllPlanes, ZPixmap);
    if (img == NULL) {
        printf("REUNIX_GTK3_%s_FAIL xid=0x%lx x=%d y=%d w=%d h=%d\n",
               tag, (unsigned long)xid, x, y, w, h);
        return;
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
            if (diff > 32) {
                int v = (lum * 255) / 255;
                ink++;
                row_ink[yy]++;
                hist[v] |= 0x10000;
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
        if (max_row > 0 && row_ink[yy] >= 3 &&
            row_ink[yy] * 4 >= max_row)
            thick_rows++;
    }
    printf("REUNIX_GTK3_%s xid=0x%lx x=%d y=%d w=%d h=%d ink=%d levels=%d rows=%d thick_rows=%d max_row=%d bg=%d\n",
           tag, (unsigned long)xid, x, y, w, h, ink, levels, rows,
           thick_rows, max_row, bg);
    XDestroyImage(img);
}

static gboolean demo_draw(GtkWidget *widget, cairo_t *cr, gpointer data)
{
    (void)data;
    demo_draw_w = gtk_widget_get_allocated_width(widget);
    demo_draw_h = gtk_widget_get_allocated_height(widget);
    cairo_set_source_rgb(cr, 0.10, 0.32, 0.55);
    cairo_rectangle(cr, 0, 0, (double)gtk_widget_get_allocated_width(widget),
                    (double)gtk_widget_get_allocated_height(widget));
    cairo_fill(cr);
    cairo_set_source_rgb(cr, 0.95, 0.75, 0.15);
    cairo_rectangle(cr, 12.0, 12.0, 120.0, 36.0);
    cairo_fill(cr);
    {
        PangoLayout *pl = pango_cairo_create_layout(cr);
        PangoFontDescription *pfd =
            pango_font_description_from_string("DejaVu Sans 14");
        pango_layout_set_font_description(pl, pfd);
        pango_layout_set_text(pl, "ReUnix demo text", -1);
        cairo_set_source_rgb(cr, 1.0, 1.0, 1.0);
        cairo_move_to(cr, 150.0, 14.0);
        pango_cairo_show_layout(cr, pl);
        pango_font_description_free(pfd);
        g_object_unref(pl);
    }
    printf("REUNIX_GTK3_DRAW area=%dx%d\n",
           gtk_widget_get_allocated_width(widget),
           gtk_widget_get_allocated_height(widget));
    fflush(stdout);
    return FALSE;
}

static void probe_region(Display *dpy, Window xid, int x, int y, int w, int h,
                         const char *tag)
{
    XImage *img;
    int nonblack = 0;
    int blue = 0;
    int gold = 0;
    unsigned long checksum = 0;
    int xx;
    int yy;

    if (w <= 0 || h <= 0)
        return;
    img = XGetImage(dpy, xid, x, y, (unsigned int)w, (unsigned int)h,
                    AllPlanes, ZPixmap);
    if (img == NULL) {
        printf("REUNIX_GTK3_%s_FAIL xid=0x%lx x=%d y=%d w=%d h=%d\n",
               tag, (unsigned long)xid, x, y, w, h);
        return;
    }
    for (yy = 0; yy < h; yy++) {
        for (xx = 0; xx < w; xx++) {
            unsigned long px = XGetPixel(img, xx, yy);
            unsigned int r = (unsigned int)((px >> 16) & 0xffUL);
            unsigned int g = (unsigned int)((px >> 8) & 0xffUL);
            unsigned int b = (unsigned int)(px & 0xffUL);
            checksum = (checksum * 131UL + px) & 0xffffffffUL;
            if ((px & 0xffffffUL) != 0UL)
                nonblack++;
            if (b > 100U && g > 60U && g < 120U && r < 80U)
                blue++;
            if (r > 180U && g > 140U && b < 90U)
                gold++;
        }
    }
    printf("REUNIX_GTK3_%s xid=0x%lx x=%d y=%d w=%d h=%d nonblack=%d blue=%d gold=%d checksum=%08lx\n",
           tag, (unsigned long)xid, x, y, w, h, nonblack, blue, gold, checksum);
    XDestroyImage(img);
}

static gboolean demo_fullscreen(gpointer data)
{
    gtk_window_fullscreen(GTK_WINDOW(data));
    return G_SOURCE_REMOVE;
}

static gboolean demo_probe(gpointer data)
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

    if ((demo_draw_w < 600 || demo_draw_h < 300) && probe_attempts < 16) {
        probe_attempts++;
        gtk_window_fullscreen(GTK_WINDOW(data));
        if (demo_area != NULL)
            gtk_widget_queue_draw(demo_area);
        g_timeout_add(300, demo_probe, data);
        return G_SOURCE_REMOVE;
    }
    if (gw == NULL) {
        printf("REUNIX_GTK3_PIXELS_FAIL no-window\n");
        fflush(stdout);
        return G_SOURCE_REMOVE;
    }
    xid = gdk_x11_window_get_xid(gw);
    dpy = gdk_x11_get_default_xdisplay();

    memset(&wa, 0, sizeof(wa));
    st = XGetWindowAttributes(dpy, xid, &wa);
    printf("REUNIX_GTK3_ATTR st=%d map=%d %dx%d depth=%d class=%d\n",
           st, wa.map_state, wa.width, wa.height, wa.depth, wa.c_class);
    st = XQueryTree(dpy, DefaultRootWindow(dpy), &qroot, &qparent, &qkids, &qn);
    printf("REUNIX_GTK3_TREE st=%d n=%u\n", st, qn);
    if (qkids != NULL) {
        unsigned int qi;
        for (qi = 0; qi < qn; qi++) {
            XWindowAttributes ca;
            char *nm = NULL;
            memset(&ca, 0, sizeof(ca));
            XGetWindowAttributes(dpy, qkids[qi], &ca);
            XFetchName(dpy, qkids[qi], &nm);
            printf("REUNIX_GTK3_CHILD id=0x%lx map=%d %dx%d class=%d or=%d name=%s\n",
                   (unsigned long)qkids[qi], ca.map_state, ca.width, ca.height,
                   ca.c_class, ca.override_redirect, nm ? nm : "-");
            if (nm != NULL)
                XFree(nm);
        }
        XFree(qkids);
    }

    probe_region(dpy, xid, 0, 0, 120, 120, "PIXELS");

    if (demo_label != NULL) {
        int gw = wa.width;
        int gh = wa.height;
        if (gw > 400)
            gw = 400;
        if (gh > 32)
            gh = 32;
        probe_glyphs(dpy, xid, 0, 0, gw, gh, "GLYPHS");
    }

    if (demo_area != NULL) {
        int ax = 0;
        int ay = 0;
        if (gtk_widget_translate_coordinates(demo_area, widget, 0, 0, &ax, &ay)) {
            int aw = gtk_widget_get_allocated_width(demo_area);
            int ah = gtk_widget_get_allocated_height(demo_area);
            if (aw > 200)
                aw = 200;
            if (ah > 60)
                ah = 60;
            probe_region(dpy, xid, ax, ay, aw, ah, "AREA");
        }
    }
    fflush(stdout);
    return G_SOURCE_REMOVE;
}

static gboolean demo_quit(gpointer data)
{
    (void)data;
    gtk_main_quit();
    return G_SOURCE_REMOVE;
}

int main(int argc, char **argv)
{
    GtkWidget *window;
    GtkWidget *box;
    GtkWidget *label;
    GtkWidget *button;
    GtkWidget *area;
    GdkScreen *screen;
    int hold_ms = 8000;
    int i;

    gtk_init(&argc, &argv);
    for (i = 1; i + 1 < argc; i++) {
        if (strcmp(argv[i], "--hold") == 0)
            hold_ms = atoi(argv[i + 1]);
    }
    printf("REUNIX_GTK3_INIT gtk=%d.%d.%d\n", gtk_get_major_version(),
           gtk_get_minor_version(), gtk_get_micro_version());
    screen = gdk_screen_get_default();
    printf("REUNIX_GTK3_SCREEN %dx%d\n", gdk_screen_get_width(screen),
           gdk_screen_get_height(screen));
    fflush(stdout);

    window = gtk_window_new(GTK_WINDOW_TOPLEVEL);
    gtk_window_set_title(GTK_WINDOW(window), "ReUnix GTK 3");
    gtk_window_set_default_size(GTK_WINDOW(window), 420, 240);
    g_signal_connect(window, "destroy", G_CALLBACK(gtk_main_quit), NULL);

    box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(box), 12);
    label = gtk_label_new("Real GTK 3 on AT&T System V");
    {
        PangoFontDescription *fd = pango_font_description_from_string("DejaVu Sans 11");
        gtk_widget_override_font(label, fd);
        pango_font_description_free(fd);
    }
    demo_label = label;
    button = gtk_button_new_with_label("ReUnix");
    area = gtk_drawing_area_new();
    demo_area = area;
    gtk_widget_set_size_request(area, 200, 60);
    g_signal_connect(area, "draw", G_CALLBACK(demo_draw), NULL);

    gtk_box_pack_start(GTK_BOX(box), label, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(box), button, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(box), area, TRUE, TRUE, 0);
    gtk_container_add(GTK_CONTAINER(window), box);
    gtk_widget_show_all(window);
    g_timeout_add(100, demo_fullscreen, window);
    printf("REUNIX_GTK3_WINDOW_SHOWN title=ReUnix GTK 3\n");
    fflush(stdout);

    g_timeout_add(1200, demo_probe, window);
    g_timeout_add((guint)hold_ms, demo_quit, NULL);
    gtk_main();
    printf("REUNIX_GTK3_DEMO_OK\n");
    fflush(stdout);
    return 0;
}
