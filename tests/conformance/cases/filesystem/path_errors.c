/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <fcntl.h>
#include <sys/stat.h>

int main(void)
{
    int fd;
    unlink("/tmp/cf_pfile");
    fd = open("/tmp/cf_pfile", O_CREAT | O_RDWR, 0644);
    if (fd >= 0) close(fd);
    errno = 0;
    CONF_CHECK(open("/tmp/cf_pfile/child", O_RDONLY) == -1 && errno == ENOTDIR,
               "path through regular file -> ENOTDIR");
    errno = 0;
    CONF_CHECK(open("/tmp/cf_nonexistent_dir/x", O_RDONLY) == -1 && errno == ENOENT,
               "path in missing directory -> ENOENT");
    unlink("/tmp/cf_pfile");
    return conf_finish();
}
