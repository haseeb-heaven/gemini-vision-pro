/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <fcntl.h>
#include <sys/stat.h>

int main(void)
{
    struct stat st;
    int fd;
    char buf[16];

    unlink("/tmp/cf_trunc");
    fd = open("/tmp/cf_trunc", O_CREAT | O_RDWR, 0644);
    CONF_CHECK(fd >= 0, "create file");
    write(fd, "abcdef", 6);
    close(fd);
    CONF_CHECK(stat("/tmp/cf_trunc", &st) == 0 && st.st_size == 6, "size 6");
    fd = open("/tmp/cf_trunc", O_RDWR | O_TRUNC);
    CONF_CHECK(fd >= 0, "reopen O_TRUNC");
    if (fd >= 0) {
        CONF_CHECK(fstat(fd, &st) == 0 && st.st_size == 0, "O_TRUNC truncates");
        write(fd, "xy", 2);
        close(fd);
    }
    fd = open("/tmp/cf_trunc", O_WRONLY | O_APPEND);
    CONF_CHECK(fd >= 0, "open O_APPEND");
    if (fd >= 0) {
        lseek(fd, 0, SEEK_SET);
        write(fd, "Z", 1);
        close(fd);
    }
    fd = open("/tmp/cf_trunc", O_RDONLY);
    memset(buf, 0, sizeof(buf));
    CONF_CHECK(fd >= 0 && read(fd, buf, sizeof(buf) - 1) == 3, "read appended file");
    if (fd >= 0) close(fd);
    CONF_CHECK(strcmp(buf, "xyZ") == 0, "O_APPEND writes at end despite lseek");
    unlink("/tmp/cf_trunc");
    return conf_finish();
}
