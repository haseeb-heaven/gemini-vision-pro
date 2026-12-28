/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <fcntl.h>
#include <sys/stat.h>

int main(void)
{
    int fd;
    struct stat st;
    char buf[16];

    unlink("/tmp/cf_ftr");
    fd = open("/tmp/cf_ftr", O_CREAT | O_RDWR, 0644);
    CONF_CHECK(fd >= 0, "open");
    if (fd < 0)
        return conf_finish();
    write(fd, "0123456789", 10);
    CONF_CHECK(ftruncate(fd, 4) == 0, "ftruncate shrink");
    CONF_CHECK(fstat(fd, &st) == 0 && st.st_size == 4, "size shrunk to 4");
    CONF_CHECK(ftruncate(fd, 8) == 0, "ftruncate grow");
    CONF_CHECK(fstat(fd, &st) == 0 && st.st_size == 8, "size grown to 8");
    lseek(fd, 0, SEEK_SET);
    memset(buf, 0, sizeof(buf));
    CONF_CHECK(read(fd, buf, 8) == 8, "read 8 bytes");
    CONF_CHECK(memcmp(buf, "0123\0\0\0\0", 8) == 0, "grown bytes are zero");
    CONF_CHECK(fsync(fd) == 0, "fsync succeeds");
    close(fd);
    CONF_CHECK(truncate("/tmp/cf_ftr", 2) == 0, "truncate path");
    CONF_CHECK(stat("/tmp/cf_ftr", &st) == 0 && st.st_size == 2, "path size 2");
    errno = 0;
    CONF_CHECK(ftruncate(99, 0) == -1 && errno == EBADF, "ftruncate bad fd -> EBADF");
    unlink("/tmp/cf_ftr");
    return conf_finish();
}
