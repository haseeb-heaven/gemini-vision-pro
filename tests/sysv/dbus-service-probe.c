/* ReUnix project code; not part of original AT&T Unix. */
/*
 * Session-bus service probe for the AT&T SVR4.2 (UnixWare 1.0) guest:
 * connects over the TLI socket shim, owns a well-known bus name and answers
 * Echo calls from a real D-Bus client (dbus-send or libdbus).
 */
#include <dbus/dbus.h>
#include <stdio.h>
#include <string.h>

#define REUNIX_DBUS_SERVICE_NAME "org.reunix.TestService"
#define REUNIX_DBUS_OBJECT_PATH "/org/reunix/Test"
#define REUNIX_DBUS_INTERFACE "org.reunix.Test"

static int stop_requested;

static DBusHandlerResult service_message(DBusConnection *conn,
    DBusMessage *msg, void *user_data)
{
    const char *arg = NULL;
    DBusMessage *reply;
    char text[256];

    (void)user_data;
    if (dbus_message_is_method_call(msg, REUNIX_DBUS_INTERFACE, "Echo")) {
        if (!dbus_message_get_args(msg, NULL, DBUS_TYPE_STRING, &arg,
                DBUS_TYPE_INVALID))
            return DBUS_HANDLER_RESULT_NOT_YET_HANDLED;
        snprintf(text, sizeof(text), "echo:%s", arg);
        reply = dbus_message_new_method_return(msg);
        if (reply == NULL)
            return DBUS_HANDLER_RESULT_NEED_MEMORY;
        {
            const char *out = text;
            dbus_bool_t appended = dbus_message_append_args(reply,
                DBUS_TYPE_STRING, &out, DBUS_TYPE_INVALID);
                if (!appended) {
                dbus_message_unref(reply);
                return DBUS_HANDLER_RESULT_NEED_MEMORY;
            }
        }
        dbus_connection_send(conn, reply, NULL);
        dbus_connection_flush(conn);
        dbus_message_unref(reply);
        printf("REUNIX_DBUS_SERVICE_ECHO %s\n", text);
        fflush(stdout);
        return DBUS_HANDLER_RESULT_HANDLED;
    }
    if (dbus_message_is_method_call(msg, REUNIX_DBUS_INTERFACE, "Stop")) {
        reply = dbus_message_new_method_return(msg);
        if (reply != NULL) {
            dbus_connection_send(conn, reply, NULL);
            dbus_connection_flush(conn);
            dbus_message_unref(reply);
        }
        stop_requested = 1;
        return DBUS_HANDLER_RESULT_HANDLED;
    }
    return DBUS_HANDLER_RESULT_NOT_YET_HANDLED;
}

int main(void)
{
    DBusError error;
    DBusConnection *conn;
    DBusObjectPathVTable vtable;
    int reply;
    int i;

    setvbuf(stdout, NULL, _IONBF, 0);
    dbus_error_init(&error);
    conn = dbus_bus_get(DBUS_BUS_SESSION, &error);
    if (conn == NULL) {
        printf("REUNIX_DBUS_SERVICE_FAIL connect %s\n",
            error.message != NULL ? error.message : "failed");
        dbus_error_free(&error);
        return 1;
    }
    dbus_connection_set_exit_on_disconnect(conn, FALSE);
    memset(&vtable, 0, sizeof(vtable));
    vtable.message_function = service_message;
    if (!dbus_connection_register_object_path(conn, REUNIX_DBUS_OBJECT_PATH,
            &vtable, NULL)) {
        printf("REUNIX_DBUS_SERVICE_FAIL register-path\n");
        return 1;
    }
    reply = dbus_bus_request_name(conn, REUNIX_DBUS_SERVICE_NAME,
        DBUS_NAME_FLAG_DO_NOT_QUEUE, &error);
    if (dbus_error_is_set(&error) || reply != DBUS_REQUEST_NAME_REPLY_PRIMARY_OWNER) {
        printf("REUNIX_DBUS_SERVICE_FAIL request-name reply=%d %s\n", reply,
            error.message != NULL ? error.message : "");
        dbus_error_free(&error);
        return 1;
    }
    printf("REUNIX_DBUS_SERVICE_OWNED name=%s\n", REUNIX_DBUS_SERVICE_NAME);
    for (i = 0; i < 400 && !stop_requested; i++) {
        if (!dbus_connection_read_write_dispatch(conn, 100))
            break;
    }
    printf("REUNIX_DBUS_SERVICE_DONE stop=%d\n", stop_requested);
    dbus_connection_unref(conn);
    return stop_requested ? 0 : 2;
}
