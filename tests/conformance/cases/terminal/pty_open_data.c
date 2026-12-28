/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <stdlib.h>
#include <fcntl.h>

int main(void)
{
    int m, s;
    char *name;
    char buf[8];
    ssize_t n;

    m = posix_openpt(O_RDWR | O_NOCTTY);
    CONF_CHECK(m >= 0, "posix_openpt");
    if (m < 0)
        return conf_finish();
    CONF_CHECK(grantpt(m) == 0, "grantpt");
    CONF_CHECK(unlockpt(m) == 0, "unlockpt");
    name = ptsname(m);
    CONF_CHECK(name != NULL, "ptsname");
    if (name != NULL) {
        s = open(name, O_RDWR | O_NOCTTY);
        CONF_CHECK(s >= 0, "open ptsname slave");
        if (s >= 0) {
            n = write(m, "pty", 3);
            CONF_CHECK(n == 3, "write master");
            memset(buf, 0, sizeof(buf));
            n = read(s, buf, 8);
            CONF_CHECK(n == 3 && strcmp(buf, "pty") == 0, "read slave");
            close(s);
        }
    }
    close(m);
    return conf_finish();
}
