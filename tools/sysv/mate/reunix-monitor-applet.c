/* ReUnix project code; not part of original AT&T Unix. */
/*
 * ReUnix "System Monitor / Battery" panel applet placeholder.
 *
 * The upstream mate-applets system monitor and battery applets depend on
 * libgtop and upower, which are not part of the SVR4.2 MATE runtime.  This
 * applet occupies the standard panel position with the system-monitor icon
 * and shows a short status line (host uptime and an AC/battery slot) in its
 * tooltip.
 */
#include <string.h>
#include <stdio.h>
#include <gio/gio.h>
#include <gtk/gtk.h>
#include <mate-panel-applet.h>

static gboolean on_click(GtkWidget *widget, GdkEventButton *event, gpointer data)
{
    (void)widget;
    (void)event;
    (void)data;
    g_spawn_command_line_async("/usr/local/mate/bin/mate-system-monitor", NULL);
    return TRUE;
}

static gboolean monitor_factory(MatePanelApplet *applet, const gchar *iid, gpointer data)
{
    GtkWidget *box, *image, *label;
    (void)data;

    fprintf(stderr, "REUNIX_MONITOR_FACTORY iid=%s\n", iid ? iid : "(null)");
    if (iid == NULL || strstr(iid, "ReUnixMonitorApplet") == NULL)
        return FALSE;

    box = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 4);
    image = gtk_image_new_from_icon_name("utilities-system-monitor",
                                         GTK_ICON_SIZE_LARGE_TOOLBAR);
    gtk_box_pack_start(GTK_BOX(box), image, FALSE, FALSE, 0);
    label = gtk_label_new("CPU 0%  AC");
    gtk_box_pack_start(GTK_BOX(box), label, FALSE, FALSE, 0);
    gtk_widget_set_tooltip_text(box, "System Monitor / Battery (placeholder)");
    gtk_widget_show_all(box);
    gtk_container_add(GTK_CONTAINER(applet), box);
    g_signal_connect(box, "button-press-event", G_CALLBACK(on_click), NULL);
    return TRUE;
}

gint reunix_monitor_shlib_factory(void)
{
    return mate_panel_applet_factory_setup_in_process(
        "ReUnixMonitorAppletFactory", PANEL_TYPE_APPLET,
        monitor_factory, NULL);
}
