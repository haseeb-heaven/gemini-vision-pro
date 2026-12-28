/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <sys/ipc.h>
#include <sys/msg.h>

struct cf_msg {
    long mtype;
    char mtext[32];
};

int main(void)
{
    int q;
    struct cf_msg out;
    struct cf_msg in;

    q = msgget(IPC_PRIVATE, IPC_CREAT | 0600);
    CONF_CHECK(q >= 0, "msgget");
    if (q < 0)
        return conf_finish();
    out.mtype = 7;
    strcpy(out.mtext, "hello-msg");
    CONF_CHECK(msgsnd(q, &out, 10, 0) == 0, "msgsnd");
    memset(&in, 0, sizeof(in));
    CONF_CHECK(msgrcv(q, &in, 32, 7, 0) == 10, "msgrcv matching type");
    CONF_CHECK(in.mtype == 7 && strcmp(in.mtext, "hello-msg") == 0,
               "message payload and type match");
    errno = 0;
    CONF_CHECK(msgrcv(q, &in, 32, 0, IPC_NOWAIT) == -1 && errno == ENOMSG,
               "msgrcv empty IPC_NOWAIT -> ENOMSG");
    msgctl(q, IPC_RMID, NULL);
    return conf_finish();
}
