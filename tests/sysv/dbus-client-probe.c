/* ReUnix project code; not part of original AT&T Unix. */
/*
 * Session-bus client probe for the AT&T SVR4.2 (UnixWare 1.0) guest:
 * verifies the daemon owns org.freedesktop.DBus, our test service owns its
 * well-known name, and performs a real libdbus method-call round trip.
 */
#include <dbus/dbus.h>
#include <stdio.h>
#include <string.h>

#define REUNIX_DBUS_SERVICE_NAME "org.reunix.TestService"
#define REUNIX_DBUS_OBJECT_PATH "/org/reunix/Test"
#define REUNIX_DBUS_INTERFACE "org.reunix.Test"

int main(void)
{
    DBusError error;
    DBusConnection *conn;
    DBusMessage *call;
    DBusMessage *reply;
    DBusMessageIter iter;
    const char *unique;
    const char *text = NULL;
    dbus_bool_t has_owner = FALSE;
    dbus_bool_t daemon_owner = FALSE;
    const char *arg = "client";

    setvbuf(stdout, NULL, _IONBF, 0);
    dbus_error_init(&error);
    conn = dbus_bus_get(DBUS_BUS_SESSION, &error);
    if (conn == NULL) {
        printf("REUNIX_DBUS_CLIENT_FAIL connect %s\n",
            error.message != NULL ? error.message : "failed");
        dbus_error_free(&error);
        return 1;
    }
    dbus_connection_set_exit_on_disconnect(conn, FALSE);
    unique = dbus_bus_get_unique_name(conn);
    daemon_owner = dbus_bus_name_has_owner(conn, "org.freedesktop.DBus", &error);
    if (dbus_error_is_set(&error)) {
        printf("REUNIX_DBUS_CLIENT_FAIL daemon-owner %s\n", error.message);
        dbus_error_free(&error);
        return 1;
    }
    has_owner = dbus_bus_name_has_owner(conn, REUNIX_DBUS_SERVICE_NAME, &error);
    if (dbus_error_is_set(&error)) {
        printf("REUNIX_DBUS_CLIENT_FAIL service-owner %s\n", error.message);
        dbus_error_free(&error);
        return 1;
    }
    if (!daemon_owner || !has_owner) {
        printf("REUNIX_DBUS_CLIENT_FAIL owner daemon=%d service=%d\n",
            daemon_owner ? 1 : 0, has_owner ? 1 : 0);
        return 1;
    }
    call = dbus_message_new_method_call(REUNIX_DBUS_SERVICE_NAME,
        REUNIX_DBUS_OBJECT_PATH, REUNIX_DBUS_INTERFACE, "Echo");
    if (call == NULL) {
        printf("REUNIX_DBUS_CLIENT_FAIL new-method-call\n");
        return 1;
    }
    if (!dbus_message_append_args(call, DBUS_TYPE_STRING, &arg,
            DBUS_TYPE_INVALID)) {
        printf("REUNIX_DBUS_CLIENT_FAIL append-args\n");
        return 1;
    }
    reply = dbus_connection_send_with_reply_and_block(conn, call, 10000,
        &error);
    dbus_message_unref(call);
    if (reply == NULL) {
        printf("REUNIX_DBUS_CLIENT_FAIL call %s\n",
            error.message != NULL ? error.message : "failed");
        dbus_error_free(&error);
        return 1;
    }
    if (!dbus_message_iter_init(reply, &iter) ||
        dbus_message_iter_get_arg_type(&iter) != DBUS_TYPE_STRING) {
        printf("REUNIX_DBUS_CLIENT_FAIL reply-type\n");
        dbus_message_unref(reply);
        return 1;
    }
    dbus_message_iter_get_basic(&iter, &text);
    printf("REUNIX_DBUS_CLIENT_ROUNDTRIP reply=%s unique=%s\n",
        text != NULL ? text : "(null)", unique != NULL ? unique : "(null)");
    if (text == NULL || strcmp(text, "echo:client") != 0) {
        printf("REUNIX_DBUS_CLIENT_FAIL echo-mismatch\n");
        dbus_message_unref(reply);
        return 1;
    }
    dbus_message_unref(reply);
    dbus_connection_unref(conn);
    printf("REUNIX_DBUS_CLIENT_OK\n");
    return 0;
}
