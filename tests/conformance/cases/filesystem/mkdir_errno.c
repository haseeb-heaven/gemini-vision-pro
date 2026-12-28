/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <fcntl.h>
#include <sys/stat.h>

int main(void)
{
    int fd;

    mkdir("/tmp/cf_mk", 0755);
    errno = 0;
    CONF_CHECK(mkdir("/tmp/cf_mk", 0755) == -1 && errno == EEXIST,
               "mkdir existing -> EEXIST");
    fd = open("/tmp/cf_mk/file", O_CREAT | O_RDWR, 0644);
    if (fd >= 0) close(fd);
    errno = 0;
    CONF_CHECK(rmdir("/tmp/cf_mk") == -1 && (errno == ENOTEMPTY || errno == EEXIST),
               "rmdir non-empty -> ENOTEMPTY/EEXIST");
    errno = 0;
    CONF_CHECK(rmdir("/tmp/cf_mk/file") == -1 && errno == ENOTDIR,
               "rmdir file -> ENOTDIR");
    errno = 0;
    CONF_CHECK(mkdir("/tmp/cf_mk/no/such/dir", 0755) == -1 && errno == ENOENT,
               "mkdir missing parent -> ENOENT");
    unlink("/tmp/cf_mk/file");
    rmdir("/tmp/cf_mk");
    return conf_finish();
}
