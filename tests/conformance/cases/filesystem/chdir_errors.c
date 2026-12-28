/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <fcntl.h>
#include <sys/stat.h>

int main(void)
{
    int fd;
    char cwd[64];

    errno = 0;
    CONF_CHECK(chdir("/tmp/cf_no_such_dir") == -1 && errno == ENOENT,
               "chdir missing -> ENOENT");
    fd = open("/tmp/cf_reg", O_CREAT | O_RDWR, 0644);
    if (fd >= 0) close(fd);
    errno = 0;
    CONF_CHECK(chdir("/tmp/cf_reg") == -1 && errno == ENOTDIR,
               "chdir regular file -> ENOTDIR");
    CONF_CHECK(getcwd(cwd, sizeof(cwd)) != NULL && cwd[0] == '/',
               "getcwd returns absolute path");
    unlink("/tmp/cf_reg");
    return conf_finish();
}
