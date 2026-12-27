/* ReUnix project code; not part of original Research Unix V7.
 * Real GTK 3 demo application for AT&T SVR4.2 (UnixWare 1.0).
 * Builds a GtkWindow with a label, a button and a cairo drawing area,
 * shows it through the ReUnix X11 server, and probes the server-side
 * window state (attributes, tree, rendered pixels) with plain Xlib. */

#include <gtk/gtk.h>
#include <gdk/gdkx.h>
#include <X11/Xlib.h>
#include <stdio.h>
#include <string.h>

static gboolean demo_draw(GtkWidget *widget, cairo_t *cr, gpointer data)
{
    (void)data;
    cairo_set_source_rgb(cr, 0.10, 0.32, 0.55);
    cairo_rectangle(cr, 0, 0, (double)gtk_widget_get_allocated_width(widget),
                    (double)gtk_widget_get_allocated_height(widget));
    cairo_fill(cr);
    cairo_set_source_rgb(cr, 0.95, 0.75, 0.15);
    cairo_rectangle(cr, 12.0, 12.0, 120.0, 36.0);
    cairo_fill(cr);
    printf("REUNIX_GTK3_DRAW area=%dx%d\n",
           gtk_widget_get_allocated_width(widget),
           gtk_widget_get_allocated_height(widget));
    fflush(stdout);
    return FALSE;
}

static gboolean demo_probe(gpointer data)
{
    GtkWidget *widget = (GtkWidget *)data;
    GdkWindow *gw = gtk_widget_get_window(widget);

    if (gw == NULL) {
        printf("REUNIX_GTK3_PIXELS_FAIL no-window\n");
        fflush(stdout);
        return G_SOURCE_REMOVE;
    }
    {
        Window xid = gdk_x11_window_get_xid(gw);
        Display *dpy = gdk_x11_get_default_xdisplay();
        XWindowAttributes wa;
        Window qroot = 0;
        Window qparent = 0;
        Window *qkids = NULL;
        unsigned int qn = 0;
        int st;
        XImage *img;

        memset(&wa, 0, sizeof(wa));
        st = XGetWindowAttributes(dpy, xid, &wa);
        printf("REUNIX_GTK3_ATTR st=%d map=%d %dx%d depth=%d class=%d\n",
               st, wa.map_state, wa.width, wa.height, wa.depth, wa.c_class);
        st = XQueryTree(dpy, DefaultRootWindow(dpy), &qroot, &qparent, &qkids, &qn);
        printf("REUNIX_GTK3_TREE st=%d n=%u\n", st, qn);
        if (qkids != NULL)
            XFree(qkids);
        img = XGetImage(dpy, xid, 0, 0, 120, 120, AllPlanes, ZPixmap);
        if (img != NULL) {
            int nonblack = 0;
            unsigned long checksum = 0;
            int xx;
            int yy;

            for (yy = 0; yy < 120; yy++) {
                for (xx = 0; xx < 120; xx++) {
                    unsigned long px = XGetPixel(img, xx, yy);
                    checksum = (checksum * 131UL + px) & 0xffffffffUL;
                    if ((px & 0xffffffUL) != 0UL)
                        nonblack++;
                }
            }
            printf("REUNIX_GTK3_PIXELS xid=0x%lx nonblack=%d checksum=%08lx\n",
                   (unsigned long)xid, nonblack, checksum);
            XDestroyImage(img);
        } else {
            printf("REUNIX_GTK3_PIXELS_FAIL xid=0x%lx\n", (unsigned long)xid);
        }
        fflush(stdout);
    }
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

    gtk_init(&argc, &argv);
    printf("REUNIX_GTK3_INIT gtk=%d.%d.%d\n", gtk_get_major_version(),
           gtk_get_minor_version(), gtk_get_micro_version());
    fflush(stdout);

    window = gtk_window_new(GTK_WINDOW_TOPLEVEL);
    gtk_window_set_title(GTK_WINDOW(window), "ReUnix GTK 3");
    gtk_window_set_default_size(GTK_WINDOW(window), 420, 240);
    g_signal_connect(window, "destroy", G_CALLBACK(gtk_main_quit), NULL);

    box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(box), 12);
    label = gtk_label_new("Real GTK 3 on AT&T System V");
    button = gtk_button_new_with_label("ReUnix");
    area = gtk_drawing_area_new();
    gtk_widget_set_size_request(area, 200, 60);
    g_signal_connect(area, "draw", G_CALLBACK(demo_draw), NULL);

    gtk_container_add(GTK_CONTAINER(box), label);
    gtk_container_add(GTK_CONTAINER(box), button);
    gtk_container_add(GTK_CONTAINER(box), area);
    gtk_container_add(GTK_CONTAINER(window), box);
    gtk_widget_show_all(window);
    printf("REUNIX_GTK3_WINDOW_SHOWN title=ReUnix GTK 3\n");
    fflush(stdout);

    g_timeout_add(1200, demo_probe, window);
    g_timeout_add(2500, demo_quit, NULL);
    gtk_main();
    printf("REUNIX_GTK3_DEMO_OK\n");
    fflush(stdout);
    return 0;
}
