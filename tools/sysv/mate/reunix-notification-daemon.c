/* ReUnix project code; not part of original AT&T Unix. */
/*
 * Minimal desktop notification daemon for the AT&T SVR4.2 MATE session.
 *
 * Owns org.freedesktop.Notifications on the session bus through libdbus
 * (the GLib GDBus server path does not deliver method calls in the S4
 * runtime) and answers the standard method calls (Notify, CloseNotification,
 * GetCapabilities, GetServerInformation) with a GTK 3 popup.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dbus/dbus.h>
#include <gtk/gtk.h>

#define NOTIFY_BUS_NAME "org.freedesktop.Notifications"
#define NOTIFY_OBJECT_PATH "/org/freedesktop/Notifications"
#define NOTIFY_INTERFACE "org.freedesktop.Notifications"

typedef struct {
    guint32 id;
    GtkWidget *window;
    guint timeout_id;
} ReunixNotification;

static DBusConnection *bus_conn;
static guint32 next_id = 1;
static GHashTable *notifications;
static GtkWidget *popup;
static guint32 popup_id;

static void emit_closed(guint32 id, guint32 reason)
{
    DBusMessage *sig;
    dbus_uint32_t uid = id;
    dbus_uint32_t cause = reason;

    if (!bus_conn)
        return;
    sig = dbus_message_new_signal(NOTIFY_OBJECT_PATH, NOTIFY_INTERFACE,
                                  "NotificationClosed");
    if (!sig)
        return;
    dbus_message_append_args(sig, DBUS_TYPE_UINT32, &uid,
                             DBUS_TYPE_UINT32, &cause, DBUS_TYPE_INVALID);
    dbus_connection_send(bus_conn, sig, NULL);
    dbus_connection_flush(bus_conn);
    dbus_message_unref(sig);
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
    gint width = 320, sw = 1280;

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
    if (screen)
        sw = gdk_screen_get_width(screen);
    gtk_window_move(GTK_WINDOW(win), sw - width - 12, 40);
    gtk_widget_show_all(win);
    return win;
}

static void handle_notify(DBusMessage *msg, const char *app_name, guint32 replaces_id,
                          const char *icon, const char *summary,
                          const char *body, gint expire_timeout)
{
    ReunixNotification *n;
    guint32 id = replaces_id;
    DBusMessage *reply;
    dbus_uint32_t reply_id;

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
    n->timeout_id = g_timeout_add((guint)expire_timeout, on_popup_timeout, n);
    printf("REUNIX_NOTIFY id=%u summary=%s\n", id, summary ? summary : "");
    fflush(stdout);

    reply_id = id;
    reply = dbus_message_new_method_return(msg);
    if (reply) {
        dbus_message_append_args(reply, DBUS_TYPE_UINT32, &reply_id, DBUS_TYPE_INVALID);
        dbus_connection_send(bus_conn, reply, NULL);
        dbus_connection_flush(bus_conn);
        dbus_message_unref(reply);
    }
}

static void send_method_reply(DBusMessage *msg)
{
    DBusMessage *reply = dbus_message_new_method_return(msg);
    if (reply) {
        dbus_connection_send(bus_conn, reply, NULL);
        dbus_connection_flush(bus_conn);
        dbus_message_unref(reply);
    }
}

static DBusHandlerResult notify_message(DBusConnection *conn, DBusMessage *msg,
                                        void *user_data)
{
    (void)conn;
    (void)user_data;

    if (dbus_message_is_method_call(msg, NOTIFY_INTERFACE, "Notify")) {
        DBusMessageIter it, sub;
        const char *app_name = "", *icon = "", *summary = "", *body = "";
        dbus_uint32_t replaces = 0;
        dbus_int32_t expire = 0;

        if (!dbus_message_iter_init(msg, &it))
            return DBUS_HANDLER_RESULT_NOT_YET_HANDLED;
        if (dbus_message_iter_get_arg_type(&it) != DBUS_TYPE_STRING)
            return DBUS_HANDLER_RESULT_NOT_YET_HANDLED;
        dbus_message_iter_get_basic(&it, &app_name);
        dbus_message_iter_next(&it);
        if (dbus_message_iter_get_arg_type(&it) == DBUS_TYPE_UINT32)
            dbus_message_iter_get_basic(&it, &replaces);
        dbus_message_iter_next(&it);
        if (dbus_message_iter_get_arg_type(&it) == DBUS_TYPE_STRING)
            dbus_message_iter_get_basic(&it, &icon);
        dbus_message_iter_next(&it);
        if (dbus_message_iter_get_arg_type(&it) == DBUS_TYPE_STRING)
            dbus_message_iter_get_basic(&it, &summary);
        dbus_message_iter_next(&it);
        if (dbus_message_iter_get_arg_type(&it) == DBUS_TYPE_STRING)
            dbus_message_iter_get_basic(&it, &body);
        dbus_message_iter_next(&it);
        if (dbus_message_iter_get_arg_type(&it) == DBUS_TYPE_ARRAY) {
            dbus_message_iter_recurse(&it, &sub);
            while (dbus_message_iter_get_arg_type(&sub) != DBUS_TYPE_INVALID)
                dbus_message_iter_next(&sub);
        }
        dbus_message_iter_next(&it);
        if (dbus_message_iter_get_arg_type(&it) == DBUS_TYPE_ARRAY) {
            dbus_message_iter_recurse(&it, &sub);
            while (dbus_message_iter_get_arg_type(&sub) != DBUS_TYPE_INVALID)
                dbus_message_iter_next(&sub);
        }
        dbus_message_iter_next(&it);
        if (dbus_message_iter_get_arg_type(&it) == DBUS_TYPE_INT32)
            dbus_message_iter_get_basic(&it, &expire);
        handle_notify(msg, app_name, replaces, icon, summary, body, expire);
        return DBUS_HANDLER_RESULT_HANDLED;
    }
    if (dbus_message_is_method_call(msg, NOTIFY_INTERFACE, "CloseNotification")) {
        dbus_uint32_t id = 0;
        if (dbus_message_get_args(msg, NULL, DBUS_TYPE_UINT32, &id, DBUS_TYPE_INVALID)) {
            if (g_hash_table_contains(notifications, GUINT_TO_POINTER(id))) {
                ReunixNotification *n = g_hash_table_lookup(notifications, GUINT_TO_POINTER(id));
                notification_destroy(n, 3);
            }
        }
        send_method_reply(msg);
        return DBUS_HANDLER_RESULT_HANDLED;
    }
    if (dbus_message_is_method_call(msg, NOTIFY_INTERFACE, "GetCapabilities")) {
        DBusMessage *reply = dbus_message_new_method_return(msg);
        if (reply) {
            DBusMessageIter it, arr;
            const char *caps[] = { "body", "actions", "body-markup" };
            int i;
            dbus_message_iter_init_append(reply, &it);
            dbus_message_iter_open_container(&it, DBUS_TYPE_ARRAY, "s", &arr);
            for (i = 0; i < 3; i++)
                dbus_message_iter_append_basic(&arr, DBUS_TYPE_STRING, &caps[i]);
            dbus_message_iter_close_container(&it, &arr);
            dbus_connection_send(bus_conn, reply, NULL);
            dbus_connection_flush(bus_conn);
            dbus_message_unref(reply);
        }
        return DBUS_HANDLER_RESULT_HANDLED;
    }
    if (dbus_message_is_method_call(msg, NOTIFY_INTERFACE, "GetServerInformation")) {
        DBusMessage *reply = dbus_message_new_method_return(msg);
        if (reply) {
            const char *name = "ReUnix Notification Daemon";
            const char *vendor = "ReUnix";
            const char *version = "1.0";
            const char *spec = "1.2";
            dbus_message_append_args(reply, DBUS_TYPE_STRING, &name,
                                     DBUS_TYPE_STRING, &vendor,
                                     DBUS_TYPE_STRING, &version,
                                     DBUS_TYPE_STRING, &spec, DBUS_TYPE_INVALID);
            dbus_connection_send(bus_conn, reply, NULL);
            dbus_connection_flush(bus_conn);
            dbus_message_unref(reply);
        }
        return DBUS_HANDLER_RESULT_HANDLED;
    }
    return DBUS_HANDLER_RESULT_NOT_YET_HANDLED;
}

static gboolean on_bus_poll(gpointer data)
{
    (void)data;
    if (bus_conn)
        dbus_connection_read_write_dispatch(bus_conn, 0);
    return G_SOURCE_CONTINUE;
}

int main(int argc, char **argv)
{
    DBusError error;
    DBusObjectPathVTable vtable;

    notifications = g_hash_table_new_full(g_direct_hash, g_direct_equal, NULL, g_free);
    gtk_init(&argc, &argv);

    dbus_error_init(&error);
    bus_conn = dbus_bus_get(DBUS_BUS_SESSION, &error);
    if (!bus_conn) {
        fprintf(stderr, "REUNIX_NOTIFICATION_DAEMON_BUS_FAIL %s\n",
                error.message ? error.message : "?");
        dbus_error_free(&error);
        return 1;
    }
    dbus_connection_set_exit_on_disconnect(bus_conn, FALSE);

    memset(&vtable, 0, sizeof(vtable));
    vtable.message_function = notify_message;
    if (!dbus_connection_register_object_path(bus_conn, NOTIFY_OBJECT_PATH,
                                              &vtable, NULL)) {
        fprintf(stderr, "REUNIX_NOTIFICATION_DAEMON_REGISTER_FAIL\n");
        return 1;
    }
    if (dbus_bus_request_name(bus_conn, NOTIFY_BUS_NAME,
                              DBUS_NAME_FLAG_DO_NOT_QUEUE, &error) !=
            DBUS_REQUEST_NAME_REPLY_PRIMARY_OWNER) {
        fprintf(stderr, "REUNIX_NOTIFICATION_DAEMON_NAMELOST %s\n",
                error.message ? error.message : "name not owned");
        dbus_error_free(&error);
        return 1;
    }
    printf("REUNIX_NOTIFICATION_DAEMON_READY %s\n", NOTIFY_BUS_NAME);
    fflush(stdout);

    g_timeout_add(20, on_bus_poll, NULL);
    gtk_main();
    return 0;
}
