/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <fcntl.h>
#include <sys/stat.h>

int main(void)
{
    struct stat st;
    int fd;

    unlink("/tmp/cf_cfch");
    fd = open("/tmp/cf_cfch", O_CREAT | O_RDWR, 0600);
    CONF_CHECK(fd >= 0, "open");
    if (fd < 0)
        return conf_finish();
    CONF_CHECK(fchmod(fd, 0751) == 0, "fchmod");
    CONF_CHECK(fstat(fd, &st) == 0 && (st.st_mode & 0777) == 0751,
               "fchmod mode reflected");
    errno = 0;
    CONF_CHECK(fchmod(99, 0644) == -1 && errno == EBADF, "fchmod bad fd -> EBADF");
    close(fd);
    errno = 0;
    CONF_CHECK(chmod("/tmp/cf_cfch_missing", 0644) == -1 && errno == ENOENT,
               "chmod missing -> ENOENT");
    unlink("/tmp/cf_cfch");
    return conf_finish();
}
