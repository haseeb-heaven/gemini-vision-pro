/* ReUnix project code; not part of original Research Unix V7. */
/* Minimal real GTK 3 window for the ReUnix AT&T System V desktop: one
 * top-level window with a label, a button and a Cairo drawing area. */

#include <gtk/gtk.h>
#include <stdio.h>

static gboolean demo_quit(gpointer data)
{
    (void)data;
    gtk_main_quit();
    return G_SOURCE_REMOVE;
}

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

    g_timeout_add(2500, demo_quit, NULL);
    gtk_main();
    printf("REUNIX_GTK3_DEMO_OK\n");
    fflush(stdout);
    return 0;
}
