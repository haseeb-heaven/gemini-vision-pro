/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <fcntl.h>
#include <sys/wait.h>

int main(void)
{
    int fds[2];
    int flags;
    pid_t pid;
    int status = 0;
    char out = 0;

    CONF_CHECK(pipe(fds) == 0, "pipe");
    flags = fcntl(fds[0], F_GETFL);
    CONF_CHECK(flags >= 0, "F_GETFL pipe");
    CONF_CHECK(fcntl(fds[0], F_SETFL, flags | O_NONBLOCK) == 0, "set O_NONBLOCK");
    flags = fcntl(fds[0], F_GETFL);
    CONF_CHECK(flags >= 0 && (flags & O_NONBLOCK) != 0, "F_GETFL sees O_NONBLOCK");

    pid = fork();
    if (pid == 0) {
        char c;
        errno = 0;
        if (read(fds[0], &c, 1) == -1 && errno == EAGAIN)
            _exit(0);
        _exit(1);
    }
    CONF_CHECK(pid > 0, "fork probe child");
    waitpid(pid, &status, 0);
    CONF_CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0,
               "nonblocking read empty pipe -> EAGAIN");

    write(fds[1], "n", 1);
    CONF_CHECK(read(fds[0], &out, 1) == 1 && out == 'n',
               "read after write succeeds");
    close(fds[0]);
    close(fds[1]);
    return conf_finish();
}
