/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <sys/select.h>
#include <sys/time.h>

int main(void)
{
    int fds[2];
    fd_set rd;
    struct timeval tv;
    char c;

    CONF_CHECK(pipe(fds) == 0, "pipe");
    FD_ZERO(&rd);
    FD_SET(fds[0], &rd);
    tv.tv_sec = 0;
    tv.tv_usec = 0;
    CONF_CHECK(select(fds[0] + 1, &rd, NULL, NULL, &tv) == 0,
               "select timeout on empty pipe -> 0");
    write(fds[1], "s", 1);
    FD_ZERO(&rd);
    FD_SET(fds[0], &rd);
    tv.tv_sec = 0;
    tv.tv_usec = 0;
    CONF_CHECK(select(fds[0] + 1, &rd, NULL, NULL, &tv) == 1 && FD_ISSET(fds[0], &rd),
               "select reports readable fd");
    read(fds[0], &c, 1);
    FD_ZERO(&rd);
    FD_SET(fds[1], &rd);
    CONF_CHECK(select(fds[1] + 1, NULL, &rd, NULL, &tv) == 1 && FD_ISSET(fds[1], &rd),
               "select reports writable pipe");
    close(fds[0]);
    close(fds[1]);
    return conf_finish();
}
