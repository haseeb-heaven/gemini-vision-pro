/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <fcntl.h>

int main(void)
{
    int fd, nfd;
    int flags;

    unlink("/tmp/cf_fcntl");
    fd = open("/tmp/cf_fcntl", O_CREAT | O_RDWR, 0644);
    CONF_CHECK(fd >= 0, "open");
    if (fd < 0)
        return conf_finish();
    flags = fcntl(fd, F_GETFD);
    CONF_CHECK(flags >= 0 && (flags & FD_CLOEXEC) == 0, "F_GETFD starts clear");
    CONF_CHECK(fcntl(fd, F_SETFD, FD_CLOEXEC) == 0, "F_SETFD FD_CLOEXEC");
    flags = fcntl(fd, F_GETFD);
    CONF_CHECK(flags >= 0 && (flags & FD_CLOEXEC) != 0, "F_GETFD shows FD_CLOEXEC");
    nfd = fcntl(fd, F_DUPFD, 5);
    CONF_CHECK(nfd >= 5, "F_DUPFD returns fd >= arg");
    flags = fcntl(nfd, F_GETFD);
    CONF_CHECK(flags >= 0 && (flags & FD_CLOEXEC) == 0, "F_DUPFD clears FD_CLOEXEC");
    close(nfd);
    close(fd);
    errno = 0;
    CONF_CHECK(fcntl(99, F_GETFD) == -1 && errno == EBADF, "fcntl bad fd -> EBADF");
    errno = 0;
    CONF_CHECK(dup(99) == -1 && errno == EBADF, "dup bad fd -> EBADF");
    errno = 0;
    CONF_CHECK(close(99) == -1 && errno == EBADF, "close bad fd -> EBADF");
    unlink("/tmp/cf_fcntl");
    return conf_finish();
}
