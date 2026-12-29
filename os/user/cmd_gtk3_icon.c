/* ReUnix project code; not part of original Research Unix V7.
 * GTK 3 PNG icon probe for AT&T SVR4.2 (UnixWare 1.0). Decodes a raster PNG
 * through the gdk-pixbuf PNG loader, renders it in a GTK 3 window and reads
 * the X server pixels back with plain Xlib. */

#include <gtk/gtk.h>
#include <gdk/gdkx.h>
#include <X11/Xlib.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static GdkPixbuf *icon_pixbuf;
static GtkWidget *icon_image;
static int icon_probe_attempts;

static void count_pixbuf_colors(GdkPixbuf *pb, int *red, int *blue)
{
    int w = gdk_pixbuf_get_width(pb);
    int h = gdk_pixbuf_get_height(pb);
    int nc = gdk_pixbuf_get_n_channels(pb);
    int rs = gdk_pixbuf_get_rowstride(pb);
    int has_alpha = gdk_pixbuf_get_has_alpha(pb);
    const guchar *px = gdk_pixbuf_read_pixels(pb);
    int x;
    int y;

    *red = 0;
    *blue = 0;
    if (px == NULL)
        return;
    for (y = 0; y < h; y++) {
        const guchar *row = px + y * rs;
        for (x = 0; x < w; x++) {
            const guchar *p = row + x * nc;
            if (has_alpha && nc >= 4 && p[3] < 128)
                continue;
            if (p[0] > 200 && p[1] < 80 && p[2] < 80)
                (*red)++;
            if (p[2] > 200 && p[0] < 80 && p[1] < 80)
                (*blue)++;
        }
    }
}

static int probe_window_pixels(Display *dpy, Window xid, int full_w, int full_h)
{
    int red = 0;
    int blue = 0;
    int tx;
    int ty;

    if (full_w <= 0 || full_h <= 0)
        return 0;
    for (ty = 0; ty < full_h; ty += 128) {
        for (tx = 0; tx < full_w; tx += 128) {
            int tw = full_w - tx;
            int th = full_h - ty;
            XImage *img;
            int x;
            int y;

            if (tw > 128)
                tw = 128;
            if (th > 128)
                th = 128;
            img = XGetImage(dpy, xid, tx, ty, (unsigned int)tw,
                            (unsigned int)th, AllPlanes, ZPixmap);
            if (img == NULL) {
                printf("REUNIX_GTK3_ICON_WINDOW_FAIL xid=0x%lx x=%d y=%d w=%d h=%d\n",
                       (unsigned long)xid, tx, ty, tw, th);
                return 0;
            }
            for (y = 0; y < th; y++) {
                for (x = 0; x < tw; x++) {
                    unsigned long px = XGetPixel(img, x, y);
                    unsigned int r = (unsigned int)((px >> 16) & 0xffUL);
                    unsigned int g = (unsigned int)((px >> 8) & 0xffUL);
                    unsigned int b = (unsigned int)(px & 0xffUL);
                    if (r > 200U && g < 80U && b < 80U)
                        red++;
                    if (b > 200U && r < 80U && g < 80U)
                        blue++;
                }
            }
            XDestroyImage(img);
        }
    }
    printf("REUNIX_GTK3_ICON_WINDOW xid=0x%lx w=%d h=%d red=%d blue=%d\n",
           (unsigned long)xid, full_w, full_h, red, blue);
    return (red > 0 && blue > 0) ? 1 : 0;
}

static gboolean icon_probe(gpointer data)
{
    GtkWidget *window = GTK_WIDGET(data);
    GdkWindow *gw = gtk_widget_get_window(window);
    Display *dpy;
    XWindowAttributes wa;
    Window xid;

    if (gw == NULL) {
        if (icon_probe_attempts++ < 20) {
            g_timeout_add(300, icon_probe, data);
            return G_SOURCE_REMOVE;
        }
        printf("REUNIX_GTK3_ICON_WINDOW_FAIL no-window\n");
        fflush(stdout);
        return G_SOURCE_REMOVE;
    }
    xid = gdk_x11_window_get_xid(gw);
    dpy = gdk_x11_get_default_xdisplay();
    memset(&wa, 0, sizeof(wa));
    if (!XGetWindowAttributes(dpy, xid, &wa) || wa.map_state != IsViewable) {
        if (icon_probe_attempts++ < 20) {
            g_timeout_add(300, icon_probe, data);
            return G_SOURCE_REMOVE;
        }
    }
    printf("REUNIX_GTK3_ICON_ATTR xid=0x%lx st=%d map=%d %dx%d depth=%d\n",
           (unsigned long)xid, 1, wa.map_state, wa.width, wa.height, wa.depth);
    if (probe_window_pixels(dpy, xid, wa.width, wa.height))
        icon_probe_attempts = 100;
    else
        gtk_widget_queue_draw(window);
    fflush(stdout);
    if (icon_probe_attempts++ < 20)
        g_timeout_add(800, icon_probe, data);
    return G_SOURCE_REMOVE;
}

static gboolean icon_quit(gpointer data)
{
    (void)data;
    gtk_main_quit();
    return G_SOURCE_REMOVE;
}

int main(int argc, char **argv)
{
    const char *path = "/icon.png";
    int hold_ms = 15000;
    int i;
    GdkPixbufFormat *fmt = NULL;
    char *fmt_name = NULL;
    int fw = 0;
    int fh = 0;
    GError *err = NULL;
    GdkPixbuf *scaled;
    int red = 0;
    int blue = 0;
    GtkWidget *window;
    GtkWidget *image;

    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--png") == 0 && i + 1 < argc)
            path = argv[++i];
        else if (strcmp(argv[i], "--hold") == 0 && i + 1 < argc)
            hold_ms = atoi(argv[++i]);
    }

    gtk_init(&argc, &argv);
    printf("REUNIX_GTK3_ICON_INIT gtk=%d.%d.%d\n", gtk_get_major_version(),
           gtk_get_minor_version(), gtk_get_micro_version());
    fflush(stdout);

    fmt = gdk_pixbuf_get_file_info(path, &fw, &fh);
    if (fmt == NULL) {
        printf("REUNIX_PNG_DECODE_FAIL info path=%s\n", path);
        fflush(stdout);
        return 1;
    }
    icon_pixbuf = gdk_pixbuf_new_from_file(path, &err);
    if (icon_pixbuf == NULL) {
        printf("REUNIX_PNG_DECODE_FAIL load err=%s\n",
               err != NULL ? err->message : "unknown");
        fflush(stdout);
        if (err != NULL)
            g_error_free(err);
        return 1;
    }
    fmt_name = gdk_pixbuf_format_get_name(fmt);
    count_pixbuf_colors(icon_pixbuf, &red, &blue);
    printf("REUNIX_PNG_DECODE format=%s w=%d h=%d info=%dx%d channels=%d alpha=%d red=%d blue=%d\n",
           fmt_name != NULL ? fmt_name : "?",
           gdk_pixbuf_get_width(icon_pixbuf), gdk_pixbuf_get_height(icon_pixbuf),
           fw, fh, gdk_pixbuf_get_n_channels(icon_pixbuf),
           gdk_pixbuf_get_has_alpha(icon_pixbuf), red, blue);
    g_free(fmt_name);
    fflush(stdout);
    if (red <= 0 || blue <= 0) {
        printf("REUNIX_PNG_DECODE_FAIL pixels red=%d blue=%d\n", red, blue);
        fflush(stdout);
        return 1;
    }
    printf("REUNIX_PNG_DECODE_OK\n");
    fflush(stdout);

    window = gtk_window_new(GTK_WINDOW_TOPLEVEL);
    gtk_window_set_title(GTK_WINDOW(window), "ReUnix PNG Icon");
    gtk_window_set_default_size(GTK_WINDOW(window), 320, 220);
    g_signal_connect(window, "destroy", G_CALLBACK(gtk_main_quit), NULL);
    {
        GError *ierr = NULL;
        if (!gtk_window_set_icon_from_file(GTK_WINDOW(window), path, &ierr)) {
            printf("REUNIX_GTK3_ICON_SET_FAIL err=%s\n",
                   ierr != NULL ? ierr->message : "unknown");
            fflush(stdout);
            if (ierr != NULL)
                g_error_free(ierr);
            return 1;
        }
        printf("REUNIX_GTK3_ICON_SET path=%s\n", path);
    }
    scaled = gdk_pixbuf_scale_simple(icon_pixbuf, 128, 128, GDK_INTERP_NEAREST);
    if (scaled == NULL) {
        printf("REUNIX_GTK3_ICON_SCALE_FAIL\n");
        fflush(stdout);
        return 1;
    }
    image = gtk_image_new_from_pixbuf(scaled);
    icon_image = image;
    g_object_unref(scaled);
    gtk_container_set_border_width(GTK_CONTAINER(window), 16);
    gtk_container_add(GTK_CONTAINER(window), image);
    gtk_widget_show_all(window);
    printf("REUNIX_GTK3_ICON_SHOWN title=ReUnix PNG Icon\n");
    fflush(stdout);

    g_timeout_add(1200, icon_probe, window);
    g_timeout_add((guint)hold_ms, icon_quit, NULL);
    gtk_main();
    printf("REUNIX_GTK3_ICON_OK\n");
    fflush(stdout);
    return 0;
}
