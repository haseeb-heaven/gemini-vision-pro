/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <fcntl.h>
#include <termios.h>

int main(void)
{
    int fd;
    int nullfd;

    fd = open("/dev/ptys2", O_RDWR | O_NOCTTY);
    CONF_CHECK(fd >= 0, "open pty slave");
    if (fd >= 0) {
        CONF_CHECK(isatty(fd) == 1, "isatty pty slave true");
        CONF_CHECK(tcsetpgrp(fd, getpgrp()) == 0, "tcsetpgrp pty");
        CONF_CHECK(tcgetpgrp(fd) == getpgrp(), "tcgetpgrp pty matches");
        close(fd);
    }
    nullfd = open("/dev/null", O_RDONLY);
    if (nullfd >= 0) {
        CONF_CHECK(isatty(nullfd) == 0, "isatty /dev/null false");
        close(nullfd);
    }
    return conf_finish();
}
