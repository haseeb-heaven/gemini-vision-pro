/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <fcntl.h>

int main(void)
{
    char c;
    errno = 0;
    CONF_CHECK(read(99, &c, 1) == -1 && errno == EBADF, "read bad fd -> EBADF");
    errno = 0;
    CONF_CHECK(write(99, "x", 1) == -1 && errno == EBADF, "write bad fd -> EBADF");
    errno = 0;
    CONF_CHECK(lseek(99, 0, SEEK_SET) == -1 && errno == EBADF, "lseek bad fd -> EBADF");
    {
        int fd = open("/tmp/cf_lseek_file", O_CREAT | O_RDWR, 0644);
        CONF_CHECK(fd >= 0, "open file for lseek tests");
        if (fd >= 0) {
            write(fd, "xyz", 3);
            errno = 0;
            CONF_CHECK(lseek(fd, 0, 99) == -1 && errno == EINVAL,
                       "lseek bad whence -> EINVAL");
            errno = 0;
            CONF_CHECK(lseek(fd, -5, SEEK_SET) == -1 && errno == EINVAL,
                       "lseek negative offset -> EINVAL");
            close(fd);
        }
        unlink("/tmp/cf_lseek_file");
    }
    return conf_finish();
}
