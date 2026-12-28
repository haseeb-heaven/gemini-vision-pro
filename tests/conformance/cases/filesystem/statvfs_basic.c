/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <sys/statvfs.h>
#include <fcntl.h>

int main(void)
{
    struct statvfs vfs;
    int fd;

    CONF_CHECK(statvfs("/", &vfs) == 0, "statvfs /");
    if (statvfs("/", &vfs) == 0) {
        CONF_CHECK(vfs.f_bsize > 0, "f_bsize positive");
        CONF_CHECK(vfs.f_blocks > 0, "f_blocks positive");
        CONF_CHECK(vfs.f_namemax >= 14, "f_namemax plausible");
    }
    errno = 0;
    CONF_CHECK(statvfs("/tmp/cf_vfs_missing", &vfs) == -1 && errno == ENOENT,
               "statvfs missing -> ENOENT");
    fd = open("/tmp/cf_vfs", O_CREAT | O_RDWR, 0644);
    if (fd >= 0) {
        CONF_CHECK(fstatvfs(fd, &vfs) == 0, "fstatvfs open file");
        close(fd);
        unlink("/tmp/cf_vfs");
    } else {
        CONF_CHECK(0, "open for fstatvfs");
    }
    return conf_finish();
}
