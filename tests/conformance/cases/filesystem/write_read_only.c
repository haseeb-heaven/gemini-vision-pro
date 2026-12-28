/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <fcntl.h>
#include <sys/stat.h>

int main(void)
{
    int fd;
    char buf[8];

    unlink("/tmp/cf_ro");
    fd = open("/tmp/cf_ro", O_CREAT | O_RDWR, 0644);
    if (fd >= 0) { write(fd, "abc", 3); close(fd); }
    fd = open("/tmp/cf_ro", O_RDONLY);
    CONF_CHECK(fd >= 0, "open O_RDONLY");
    if (fd >= 0) {
        errno = 0;
        CONF_CHECK(write(fd, "z", 1) == -1 && errno == EBADF,
                   "write on O_RDONLY -> EBADF");
        close(fd);
    }
    fd = open("/tmp/cf_ro", O_WRONLY);
    CONF_CHECK(fd >= 0, "open O_WRONLY");
    if (fd >= 0) {
        errno = 0;
        CONF_CHECK(read(fd, buf, 1) == -1 && errno == EBADF,
                   "read on O_WRONLY -> EBADF");
        close(fd);
    }
    unlink("/tmp/cf_ro");
    return conf_finish();
}
