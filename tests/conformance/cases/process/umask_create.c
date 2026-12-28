/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <fcntl.h>
#include <sys/stat.h>

int main(void)
{
    mode_t old;
    struct stat st;
    int fd;

    old = umask(077);
    unlink("/tmp/cf_umask");
    fd = open("/tmp/cf_umask", O_CREAT | O_RDWR, 0666);
    if (fd >= 0) close(fd);
    CONF_CHECK(stat("/tmp/cf_umask", &st) == 0, "stat created file");
    CONF_CHECK((st.st_mode & 0777) == 0600, "umask 077 yields 0600");
    umask(022);
    unlink("/tmp/cf_umask");
    fd = open("/tmp/cf_umask", O_CREAT | O_RDWR, 0666);
    if (fd >= 0) close(fd);
    CONF_CHECK(stat("/tmp/cf_umask", &st) == 0, "stat second file");
    CONF_CHECK((st.st_mode & 0777) == 0644, "umask 022 yields 0644");
    CONF_CHECK(umask(old) == 022, "umask returns previous mask");
    unlink("/tmp/cf_umask");
    return conf_finish();
}
