/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <signal.h>
#include <time.h>
#include <sys/wait.h>

static volatile int got = 0;
static void handler(int sig) { (void)sig; got = 1; }

int main(void)
{
    struct sigaction sa;
    int status = 0;
    pid_t pid;
    int i;

    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handler;
    CONF_CHECK(sigaction(SIGUSR1, &sa, NULL) == 0, "install handler");
    pid = fork();
    if (pid == 0) {
        kill(getppid(), SIGUSR1);
        _exit(0);
    }
    waitpid(pid, &status, 0);
    for (i = 0; i < 200 && !got; i++) {
        struct timespec ts;
        ts.tv_sec = 0;
        ts.tv_nsec = 5000000;
        nanosleep(&ts, NULL);
    }
    CONF_CHECK(got == 1, "child kill reached parent handler");
    return conf_finish();
}
