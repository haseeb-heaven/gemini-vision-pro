/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <signal.h>

int main(void)
{
    struct sigaction act, old;

    memset(&act, 0, sizeof(act));
    act.sa_handler = SIG_IGN;
    CONF_CHECK(sigaction(SIGUSR1, &act, &old) == 0, "install SIG_IGN");
    CONF_CHECK(old.sa_handler == SIG_DFL, "old handler was SIG_DFL");
    CONF_CHECK(raise(SIGUSR1) == 0, "raise ignored signal");
    CONF_CHECK(sigaction(SIGUSR1, &old, NULL) == 0, "restore SIG_DFL");
    CONF_CHECK(sigaction(SIGUSR1, NULL, &act) == 0, "query handler");
    CONF_CHECK(act.sa_handler == SIG_DFL, "handler restored to SIG_DFL");
    return conf_finish();
}
