/* ReUnix project code; not part of original AT&T Unix. */
/*
 * Guest client probe for the AT&T SVR4.2 TLI/AF_UNIX socket shim: verifies
 * bind/connect error semantics and then connects to the real session
 * dbus-daemon with the upstream libdbus client library.
 */
#include <dbus/dbus.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

static int check_tli_semantics(void)
{
    struct sockaddr_un addr;
    int fd;
    int fd2;
    int rc;
    int err;

    unlink("/tmp/reunix-no-such-bus");
    fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) {
        printf("REUNIX_TLI_SEMANTICS_FAIL socket errno=%d\n", errno);
        return 0;
    }
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", "/tmp/reunix-no-such-bus");
    errno = 0;
    rc = connect(fd, (const struct sockaddr *)&addr, sizeof(addr));
    err = errno;
    close(fd);
    if (rc != -1 || err != ENOENT) {
        printf("REUNIX_TLI_SEMANTICS_FAIL missing-connect rc=%d errno=%d\n", rc, err);
        return 0;
    }

    unlink("/tmp/reunix-tli-bind");
    fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) {
        printf("REUNIX_TLI_SEMANTICS_FAIL socket2 errno=%d\n", errno);
        return 0;
    }
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", "/tmp/reunix-tli-bind");
    errno = 0;
    rc = bind(fd, (const struct sockaddr *)&addr, sizeof(addr));
    if (rc != 0) {
        printf("REUNIX_TLI_SEMANTICS_FAIL first-bind rc=%d errno=%d\n", rc, errno);
        close(fd);
        return 0;
    }
    fd2 = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd2 < 0) {
        printf("REUNIX_TLI_SEMANTICS_FAIL socket3 errno=%d\n", errno);
        close(fd);
        unlink("/tmp/reunix-tli-bind");
        return 0;
    }
    errno = 0;
    rc = bind(fd2, (const struct sockaddr *)&addr, sizeof(addr));
    err = errno;
    close(fd2);
    close(fd);
    unlink("/tmp/reunix-tli-bind");
    if (rc != -1 || err != EADDRINUSE) {
        printf("REUNIX_TLI_SEMANTICS_FAIL duplicate-bind rc=%d errno=%d\n", rc, err);
        return 0;
    }
    printf("REUNIX_TLI_SEMANTICS_OK\n");
    return 1;
}

int main(void)
{
    DBusError error;
    DBusConnection *connection;
    const char *name;
    dbus_bool_t has_owner;

    if (!check_tli_semantics())
        return 1;

    dbus_error_init(&error);
    connection = dbus_bus_get(DBUS_BUS_SESSION, &error);
    if (connection == NULL) {
        printf("REUNIX_DBUS_CLIENT_FAIL %s\n",
               error.message != NULL ? error.message : "connect failed");
        dbus_error_free(&error);
        return 1;
    }
    name = dbus_bus_get_unique_name(connection);
    has_owner = dbus_bus_name_has_owner(connection,
                                        "org.freedesktop.DBus", &error);
    printf("REUNIX_DBUS_CLIENT_OK name=%s owner=%d\n",
           name != NULL ? name : "(null)", has_owner ? 1 : 0);
    dbus_connection_unref(connection);
    return 0;
}
