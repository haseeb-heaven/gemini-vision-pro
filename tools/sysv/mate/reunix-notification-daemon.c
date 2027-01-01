/* ReUnix project code; not part of original AT&T Unix. */
/*
 * Minimal desktop notification daemon for the AT&T SVR4.2 MATE session.
 *
 * Owns org.freedesktop.Notifications on the session bus and answers the
 * standard method calls (Notify, CloseNotification, GetCapabilities,
 * GetServerInformation) with a GTK 3 popup.  The mate-panel notification
 * area applet handles the tray side; this daemon is the notification server
 * that a standard MATE notification daemon provides.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <gio/gio.h>
#include <gtk/gtk.h>

static const char notif_xml[] =
    "<node>"
    "<interface name='org.freedesktop.Notifications'>"
    "<method name='Notify'>"
    "<arg type='s' name='app_name' direction='in'/>"
    "<arg type='u' name='replaces_id' direction='in'/>"
    "<arg type='s' name='app_icon' direction='in'/>"
    "<arg type='s' name='summary' direction='in'/>"
    "<arg type='s' name='body' direction='in'/>"
    "<arg type='as' name='actions' direction='in'/>"
    "<arg type='a{sv}' name='hints' direction='in'/>"
    "<arg type='i' name='expire_timeout' direction='in'/>"
    "<arg type='u' name='id' direction='out'/>"
    "</method>"
    "<method name='CloseNotification'><arg type='u' name='id' direction='in'/></method>"
    "<method name='GetCapabilities'><arg type='as' name='capabilities' direction='out'/></method>"
    "<method name='GetServerInformation'>"
    "<arg type='s' name='name' direction='out'/>"
    "<arg type='s' name='vendor' direction='out'/>"
    "<arg type='s' name='version' direction='out'/>"
    "<arg type='s' name='spec_version' direction='out'/>"
    "</method>"
    "<signal name='NotificationClosed'>"
    "<arg type='u' name='id'/><arg type='u' name='reason'/>"
    "</signal>"
    "<signal name='ActionInvoked'>"
    "<arg type='u' name='id'/><arg type='s' name='action_key'/>"
    "</signal>"
    "</interface>"
    "</node>";

typedef struct {
    guint32 id;
    GtkWidget *window;
    guint timeout_id;
} ReunixNotification;

static GDBusConnection *bus_conn;
static guint32 next_id = 1;
static GHashTable *notifications;
static GtkWidget *popup;
static guint32 popup_id;
static guint popup_timeout;

static void emit_closed(guint32 id, guint32 reason)
{
    if (!bus_conn)
        return;
    g_dbus_connection_emit_signal(
        bus_conn, NULL, "/org/freedesktop/Notifications",
        "org.freedesktop.Notifications", "NotificationClosed",
        g_variant_new("(uu)", id, reason), NULL);
}

static void notification_destroy(ReunixNotification *n, guint32 reason)
{
    if (n->timeout_id != 0) {
        g_source_remove(n->timeout_id);
        n->timeout_id = 0;
    }
    if (n->window) {
        gtk_widget_destroy(n->window);
        n->window = NULL;
    }
    emit_closed(n->id, reason);
    g_hash_table_remove(notifications, GUINT_TO_POINTER(n->id));
}

static void on_popup_destroyed(GtkWidget *widget, gpointer data)
{
    (void)widget;
    (void)data;
    popup = NULL;
    popup_id = 0;
    popup_timeout = 0;
}

static void on_popup_clicked(GtkWidget *widget, GdkEventButton *event, gpointer data)
{
    ReunixNotification *n = data;
    (void)widget;
    (void)event;
    if (n)
        notification_destroy(n, 2);
}

static gboolean on_popup_timeout(gpointer data)
{
    ReunixNotification *n = data;
    n->timeout_id = 0;
    notification_destroy(n, 1);
    return G_SOURCE_REMOVE;
}

static GtkWidget *notification_popup_new(const char *app_name, const char *icon,
                                         const char *summary, const char *body)
{
    GtkWidget *win, *box, *hbox, *label;
    GtkWidget *image = NULL;
    GdkScreen *screen;
    gint width = 320, height = 64, sw = 1280, sh = 800;

    win = gtk_window_new(GTK_WINDOW_POPUP);
    gtk_window_set_decorated(GTK_WINDOW(win), FALSE);
    gtk_window_set_skip_taskbar_hint(GTK_WINDOW(win), TRUE);
    gtk_window_set_skip_pager_hint(GTK_WINDOW(win), TRUE);
    gtk_window_set_accept_focus(GTK_WINDOW(win), FALSE);
    gtk_window_set_resizable(GTK_WINDOW(win), FALSE);
    gtk_widget_set_size_request(win, width, -1);
    gtk_window_set_title(GTK_WINDOW(win), "Notification");

    box = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(box), 10);

    if (icon && icon[0]) {
        if (g_path_is_absolute(icon)) {
            GdkPixbuf *pb = gdk_pixbuf_new_from_file_at_scale(icon, 32, 32, TRUE, NULL);
            if (pb) {
                image = gtk_image_new_from_pixbuf(pb);
                g_object_unref(pb);
            }
        }
        if (!image)
            image = gtk_image_new_from_icon_name(icon, GTK_ICON_SIZE_DIALOG);
    }
    if (!image)
        image = gtk_image_new_from_icon_name("dialog-information", GTK_ICON_SIZE_DIALOG);
    gtk_box_pack_start(GTK_BOX(box), image, FALSE, FALSE, 0);

    hbox = gtk_box_new(GTK_ORIENTATION_VERTICAL, 2);
    label = gtk_label_new(NULL);
    {
        char *markup = g_markup_printf_escaped("<b>%s</b>",
                                               (summary && summary[0]) ? summary : (app_name ? app_name : "Notification"));
        gtk_label_set_markup(GTK_LABEL(label), markup);
        g_free(markup);
    }
    gtk_label_set_xalign(GTK_LABEL(label), 0.0);
    gtk_label_set_line_wrap(GTK_LABEL(label), TRUE);
    gtk_box_pack_start(GTK_BOX(hbox), label, FALSE, FALSE, 0);
    if (body && body[0]) {
        label = gtk_label_new(body);
        gtk_label_set_xalign(GTK_LABEL(label), 0.0);
        gtk_label_set_line_wrap(GTK_LABEL(label), TRUE);
        gtk_label_set_max_width_chars(GTK_LABEL(label), 40);
        gtk_box_pack_start(GTK_BOX(hbox), label, FALSE, FALSE, 0);
    }
    gtk_box_pack_start(GTK_BOX(box), hbox, TRUE, TRUE, 0);
    gtk_container_add(GTK_CONTAINER(win), box);

    screen = gdk_screen_get_default();
    if (screen) {
        sw = gdk_screen_get_width(screen);
        sh = gdk_screen_get_height(screen);
    }
    (void)height;
    gtk_window_move(GTK_WINDOW(win), sw - width - 12, 40);
    gtk_widget_show_all(win);
    (void)sh;
    return win;
}

static void handle_notify(GDBusMethodInvocation *invocation,
                          const char *app_name, guint32 replaces_id,
                          const char *icon, const char *summary,
                          const char *body, GVariant *actions,
                          GVariant *hints, gint expire_timeout)
{
    ReunixNotification *n;
    guint32 id = replaces_id;

    (void)hints;
    (void)actions;
    if (replaces_id && g_hash_table_contains(notifications, GUINT_TO_POINTER(replaces_id))) {
        n = g_hash_table_lookup(notifications, GUINT_TO_POINTER(replaces_id));
        if (n->window) {
            if (popup == n->window)
                popup = NULL;
            gtk_widget_destroy(n->window);
            n->window = NULL;
        }
        if (n->timeout_id) {
            g_source_remove(n->timeout_id);
            n->timeout_id = 0;
        }
    } else {
        id = next_id++;
        n = g_new0(ReunixNotification, 1);
        n->id = id;
        g_hash_table_insert(notifications, GUINT_TO_POINTER(id), n);
    }

    if (popup) {
        gtk_widget_destroy(popup);
        popup = NULL;
    }
    n->window = notification_popup_new(app_name, icon, summary, body);
    popup = n->window;
    popup_id = id;
    g_signal_connect(n->window, "destroy", G_CALLBACK(on_popup_destroyed), NULL);
    g_signal_connect(n->window, "button-press-event", G_CALLBACK(on_popup_clicked), n);

    if (expire_timeout <= 0)
        expire_timeout = 5000;
    if (expire_timeout > 15000)
        expire_timeout = 15000;
    popup_timeout = (guint)expire_timeout;
    n->timeout_id = g_timeout_add((guint)expire_timeout, on_popup_timeout, n);
    printf("REUNIX_NOTIFY id=%u summary=%s\n", id, summary ? summary : "");
    fflush(stdout);
    g_dbus_method_invocation_return_value(invocation, g_variant_new("(u)", id));
}

static void handle_method(GDBusConnection *connection, const char *sender,
                          const char *object_path, const char *interface_name,
                          const char *method_name, GVariant *parameters,
                          GDBusMethodInvocation *invocation, gpointer user_data)
{
    (void)connection; (void)sender; (void)object_path;
    (void)interface_name; (void)user_data;

    if (g_str_equal(method_name, "Notify")) {
        const char *app_name, *icon, *summary, *body;
        guint32 replaces;
        GVariant *actions, *hints;
        gint expire;
        g_variant_get(parameters, "(&su&s&s&s@as@a{sv}i)", &app_name, &replaces,
                      &icon, &summary, &body, &actions, &hints, &expire);
        handle_notify(invocation, app_name, replaces, icon, summary, body,
                      actions, hints, expire);
        g_variant_unref(actions);
        g_variant_unref(hints);
        return;
    }
    if (g_str_equal(method_name, "CloseNotification")) {
        guint32 id;
        g_variant_get(parameters, "(u)", &id);
        if (g_hash_table_contains(notifications, GUINT_TO_POINTER(id))) {
            ReunixNotification *n = g_hash_table_lookup(notifications, GUINT_TO_POINTER(id));
            notification_destroy(n, 3);
        }
        g_dbus_method_invocation_return_value(invocation, NULL);
        return;
    }
    if (g_str_equal(method_name, "GetCapabilities")) {
        const char *caps[] = { "body", "actions", "body-markup", NULL };
        g_dbus_method_invocation_return_value(invocation,
                                               g_variant_new("(^as)", caps));
        return;
    }
    if (g_str_equal(method_name, "GetServerInformation")) {
        g_dbus_method_invocation_return_value(
            invocation, g_variant_new("(ssss)", "ReUnix Notification Daemon",
                                      "ReUnix", "1.0", "1.2"));
        return;
    }
    g_dbus_method_invocation_return_error(invocation, G_DBUS_ERROR,
                                          G_DBUS_ERROR_UNKNOWN_METHOD,
                                          "Unknown method %s", method_name);
}

static const GDBusInterfaceVTable vtable = {
    handle_method, NULL, NULL, { 0 }
};

static void on_bus_acquired(GDBusConnection *connection, const char *name, gpointer user_data)
{
    GDBusNodeInfo *info;
    GError *error = NULL;
    guint reg_id;

    (void)name;
    (void)user_data;
    bus_conn = g_object_ref(connection);
    info = g_dbus_node_info_new_for_xml(notif_xml, &error);
    if (!info) {
        fprintf(stderr, "REUNIX_NOTIFY_XML_FAIL %s\n", error ? error->message : "?");
        return;
    }
    reg_id = g_dbus_connection_register_object(connection,
                                               "/org/freedesktop/Notifications",
                                               info->interfaces[0], &vtable,
                                               NULL, NULL, &error);
    if (!reg_id) {
        fprintf(stderr, "REUNIX_NOTIFY_REGISTER_FAIL %s\n",
                error ? error->message : "?");
    }
    g_dbus_node_info_unref(info);
}

static void on_name_acquired(GDBusConnection *connection, const char *name, gpointer user_data)
{
    (void)connection; (void)user_data;
    printf("REUNIX_NOTIFICATION_DAEMON_READY %s\n", name ? name : "");
    fflush(stdout);
}

static void on_name_lost(GDBusConnection *connection, const char *name, gpointer user_data)
{
    (void)connection; (void)user_data;
    fprintf(stderr, "REUNIX_NOTIFICATION_DAEMON_NAMELOST %s\n", name ? name : "");
    fflush(stderr);
}

int main(int argc, char **argv)
{
    guint owner_id;
    GMainLoop *loop;

    notifications = g_hash_table_new_full(g_direct_hash, g_direct_equal, NULL, g_free);
    gtk_init(&argc, &argv);
    owner_id = g_bus_own_name(G_BUS_TYPE_SESSION,
                              "org.freedesktop.Notifications",
                              G_BUS_NAME_OWNER_FLAGS_NONE,
                              on_bus_acquired, on_name_acquired, on_name_lost,
                              NULL, NULL);
    loop = g_main_loop_new(NULL, FALSE);
    g_main_loop_run(loop);
    g_bus_unown_name(owner_id);
    return 0;
}
