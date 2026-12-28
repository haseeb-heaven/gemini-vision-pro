/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <sys/stat.h>

int main(void)
{
    struct stat st;
    char buf[4];
    ssize_t n;

    unlink("/tmp/cf_la");
    unlink("/tmp/cf_lb");
    CONF_CHECK(symlink("/tmp/cf_lb", "/tmp/cf_la") == 0, "symlink a -> b");
    CONF_CHECK(symlink("/tmp/cf_la", "/tmp/cf_lb") == 0, "symlink b -> a");
    errno = 0;
    CONF_CHECK(stat("/tmp/cf_la", &st) == -1 && errno == ELOOP,
               "stat symlink loop -> ELOOP");
    CONF_CHECK(lstat("/tmp/cf_la", &st) == 0 && S_ISLNK(st.st_mode),
               "lstat loop link succeeds");
    n = readlink("/tmp/cf_la", buf, sizeof(buf));
    CONF_CHECK(n == (ssize_t)sizeof(buf), "readlink truncates to buffer size");
    unlink("/tmp/cf_la");
    unlink("/tmp/cf_lb");
    return conf_finish();
}
