/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <sys/socket.h>
#include <sys/un.h>

int main(void)
{
    int s1, s2;
    struct sockaddr_un addr;

    s1 = socket(AF_UNIX, SOCK_STREAM, 0);
    s2 = socket(AF_UNIX, SOCK_STREAM, 0);
    CONF_CHECK(s1 >= 0 && s2 >= 0, "two AF_UNIX sockets");
    if (s1 < 0 || s2 < 0)
        return conf_finish();
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strcpy(addr.sun_path, "/tmp/cf_sockerr");
    unlink("/tmp/cf_sockerr");
    CONF_CHECK(bind(s1, (struct sockaddr *)&addr, sizeof(addr)) == 0, "first bind");
    errno = 0;
    CONF_CHECK(bind(s2, (struct sockaddr *)&addr, sizeof(addr)) == -1 && errno == EADDRINUSE,
               "duplicate bind -> EADDRINUSE");
    strcpy(addr.sun_path, "/tmp/cf_sockerr_missing");
    unlink("/tmp/cf_sockerr_missing");
    errno = 0;
    CONF_CHECK(connect(s2, (struct sockaddr *)&addr, sizeof(addr)) == -1 &&
               (errno == ENOENT || errno == ECONNREFUSED),
               "connect missing path -> ENOENT/ECONNREFUSED");
    close(s1);
    close(s2);
    unlink("/tmp/cf_sockerr");
    return conf_finish();
}
