/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <fcntl.h>
#include <sys/stat.h>

int main(void)
{
    int fd;
    int r;
    errno = 0;
    CONF_CHECK(link("/tmp/cf_link_missing_a", "/tmp/cf_link_b") == -1 && errno == ENOENT,
               "link missing source -> ENOENT");
    unlink("/tmp/cf_l1");
    unlink("/tmp/cf_l2");
    fd = open("/tmp/cf_l1", O_CREAT | O_RDWR, 0644);
    if (fd >= 0) close(fd);
    fd = open("/tmp/cf_l2", O_CREAT | O_RDWR, 0644);
    if (fd >= 0) close(fd);
    errno = 0;
    CONF_CHECK(link("/tmp/cf_l1", "/tmp/cf_l2") == -1 && errno == EEXIST,
               "link existing target -> EEXIST");
    CONF_CHECK(symlink("/tmp/cf_l1", "/tmp/cf_l2") == -1 && errno == EEXIST,
               "symlink existing target -> EEXIST");
    errno = 0;
    CONF_CHECK(unlink("/tmp/cf_l_missing") == -1 && errno == ENOENT,
               "unlink missing -> ENOENT");
    mkdir("/tmp/cf_ldir", 0755);
    errno = 0;
    r = unlink("/tmp/cf_ldir");
    CONF_CHECK(r == -1 && (errno == EISDIR || errno == EPERM),
               "unlink directory -> EISDIR/EPERM");
    rmdir("/tmp/cf_ldir");
    unlink("/tmp/cf_l1");
    unlink("/tmp/cf_l2");
    return conf_finish();
}
