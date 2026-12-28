/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <termios.h>
#include <fcntl.h>

int main(void)
{
    struct termios orig, mod;
    int fd;

    fd = open("/dev/ptys1", O_RDWR | O_NOCTTY);
    CONF_CHECK(fd >= 0, "open pty slave");
    if (fd < 0)
        return conf_finish();
    CONF_CHECK(tcgetattr(fd, &orig) == 0, "tcgetattr pty slave");
    mod = orig;
    mod.c_lflag &= ~(tcflag_t)(ECHO | ICANON);
    mod.c_oflag |= OPOST;
    CONF_CHECK(tcsetattr(fd, TCSANOW, &mod) == 0, "tcsetattr TCSANOW");
    memset(&mod, 0, sizeof(mod));
    CONF_CHECK(tcgetattr(fd, &mod) == 0, "tcgetattr after set");
    CONF_CHECK((mod.c_lflag & (ECHO | ICANON)) == 0, "flags cleared persist");
    CONF_CHECK(tcflush(fd, TCIOFLUSH) == 0, "tcflush");
    CONF_CHECK(tcdrain(fd) == 0, "tcdrain");
    CONF_CHECK(tcsetattr(fd, TCSANOW, &orig) == 0, "restore termios");
    errno = 0;
    CONF_CHECK(tcgetattr(99, &orig) == -1 && errno == EBADF, "tcgetattr bad fd -> EBADF");
    close(fd);
    return conf_finish();
}
