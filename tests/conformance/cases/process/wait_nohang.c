/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <sys/wait.h>
#include <time.h>

int main(void)
{
    int status = 0;
    pid_t pid, r;

    pid = fork();
    if (pid == 0) {
        struct timespec ts;
        ts.tv_sec = 0;
        ts.tv_nsec = 30000000;
        nanosleep(&ts, NULL);
        _exit(9);
    }
    CONF_CHECK(pid > 0, "fork child");
    r = waitpid(pid, &status, WNOHANG);
    CONF_CHECK(r == 0, "waitpid WNOHANG on live child returns 0");
    r = waitpid(pid, &status, 0);
    CONF_CHECK(r == pid && WIFEXITED(status) && WEXITSTATUS(status) == 9,
               "blocking waitpid reaps child");
    r = waitpid(-1, &status, WNOHANG);
    CONF_CHECK(r == -1 && errno == ECHILD, "WNOHANG no children -> ECHILD");
    return conf_finish();
}
