/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <fcntl.h>
#include <sys/stat.h>
#include <utime.h>
#include <time.h>

int main(void)
{
    struct utimbuf tb;
    struct stat st;
    int fd;

    unlink("/tmp/cf_utime");
    fd = open("/tmp/cf_utime", O_CREAT | O_RDWR, 0644);
    if (fd >= 0) close(fd);
    tb.actime = 1000000;
    tb.modtime = 1000000;
    CONF_CHECK(utime("/tmp/cf_utime", &tb) == 0, "utime sets times");
    CONF_CHECK(stat("/tmp/cf_utime", &st) == 0 && st.st_mtime == 1000000,
               "stat mtime updated");
    CONF_CHECK(utime("/tmp/cf_utime", NULL) == 0, "utime NULL uses current time");
    CONF_CHECK(stat("/tmp/cf_utime", &st) == 0 && st.st_mtime > 1000000,
               "mtime advanced to current");
    errno = 0;
    CONF_CHECK(utime("/tmp/cf_utime_missing", &tb) == -1 && errno == ENOENT,
               "utime missing -> ENOENT");
    unlink("/tmp/cf_utime");
    return conf_finish();
}
