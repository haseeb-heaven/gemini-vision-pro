/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <fcntl.h>
#include <sys/stat.h>

int main(void)
{
    int fd;
    struct stat st;
    char buf[16];

    mkdir("/tmp/cfd1", 0755);
    mkdir("/tmp/cfd2", 0755);
    unlink("/tmp/cfd1/a");
    unlink("/tmp/cfd2/b");
    unlink("/tmp/cfd1/moved");
    fd = open("/tmp/cfd1/a", O_CREAT | O_RDWR, 0644);
    if (fd >= 0) { write(fd, "old", 3); close(fd); }
    fd = open("/tmp/cfd2/b", O_CREAT | O_RDWR, 0644);
    if (fd >= 0) { write(fd, "new", 3); close(fd); }
    CONF_CHECK(rename("/tmp/cfd1/a", "/tmp/cfd1/moved") == 0, "rename within dir");
    CONF_CHECK(access("/tmp/cfd1/a", F_OK) == -1, "old name gone");
    CONF_CHECK(access("/tmp/cfd1/moved", F_OK) == 0, "new name exists");
    CONF_CHECK(rename("/tmp/cfd1/moved", "/tmp/cfd2/b") == 0, "rename replaces existing");
    fd = open("/tmp/cfd2/b", O_RDONLY);
    memset(buf, 0, sizeof(buf));
    if (fd >= 0) { read(fd, buf, sizeof(buf) - 1); close(fd); }
    CONF_CHECK(strcmp(buf, "old") == 0, "replacement content came from source");
    CONF_CHECK(stat("/tmp/cfd2/b", &st) == 0 && st.st_size == 3, "target stat updated");
    errno = 0;
    CONF_CHECK(rename("/tmp/cfd1/missing", "/tmp/cfd2/x") == -1 && errno == ENOENT,
               "rename missing source -> ENOENT");
    unlink("/tmp/cfd2/b");
    rmdir("/tmp/cfd1");
    rmdir("/tmp/cfd2");
    return conf_finish();
}
