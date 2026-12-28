/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <sys/wait.h>

int main(void)
{
    pid_t p1, p2, r;
    int status = 0;
    int seen1 = 0, seen2 = 0;
    int i;

    p1 = fork();
    if (p1 == 0) _exit(3);
    p2 = fork();
    if (p2 == 0) _exit(4);
    CONF_CHECK(p1 > 0 && p2 > 0 && p1 != p2, "two children forked");
    for (i = 0; i < 2; i++) {
        r = waitpid(-1, &status, 0);
        if (r == p1 && WIFEXITED(status) && WEXITSTATUS(status) == 3)
            seen1 = 1;
        else if (r == p2 && WIFEXITED(status) && WEXITSTATUS(status) == 4)
            seen2 = 1;
    }
    CONF_CHECK(seen1 && seen2, "waitpid(-1) reaped both with statuses");
    return conf_finish();
}
