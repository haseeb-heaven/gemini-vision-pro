/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <signal.h>
#include <sys/wait.h>

int main(void)
{
    int fds[2];
    int status = 0;
    pid_t pid;
    int code = 0;

    CONF_CHECK(pipe(fds) == 0, "pipe");
    pid = fork();
    if (pid == 0) {
        int c = 1;
        close(fds[0]);
        if (setsid() < 0)
            c = 2;
        else if (getpgrp() != getpid())
            c = 3;
        else if (getpgid(getpid()) != getpid())
            c = 4;
        else if (setsid() != -1 || errno != EPERM)
            c = 5;
        write(fds[1], &c, sizeof(c));
        close(fds[1]);
        _exit(0);
    }
    close(fds[1]);
    read(fds[0], &code, sizeof(code));
    close(fds[0]);
    waitpid(pid, &status, 0);
    CONF_CHECK(code == 1, "setsid makes leader of new group/session; second fails EPERM");
    return conf_finish();
}
