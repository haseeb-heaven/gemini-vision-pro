/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <signal.h>
#include <time.h>
#include <sys/wait.h>

int main(void)
{
    int status = 0;
    pid_t pid;
    int r;

    pid = fork();
    if (pid == 0) {
        if (setpgid(0, 0) != 0)
            _exit(1);
        for (;;) {
            struct timespec ts;
            ts.tv_sec = 1;
            ts.tv_nsec = 0;
            nanosleep(&ts, NULL);
        }
    }
    CONF_CHECK(pid > 0, "fork child");
    r = setpgid(pid, pid);
    CONF_CHECK(r == 0, "parent setpgid child");
    r = kill(-pid, SIGTERM);
    CONF_CHECK(r == 0, "kill negative pgid");
    if (r != 0)
        kill(pid, SIGTERM);
    r = waitpid(pid, &status, 0);
    CONF_CHECK(r == pid && WIFSIGNALED(status) && WTERMSIG(status) == SIGTERM,
               "process group signal terminated child");
    return conf_finish();
}
