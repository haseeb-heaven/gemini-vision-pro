/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <sys/ipc.h>
#include <sys/sem.h>

int main(void)
{
    int s;
    struct sembuf op;

    s = semget(IPC_PRIVATE, 1, IPC_CREAT | 0600);
    CONF_CHECK(s >= 0, "semget");
    if (s < 0)
        return conf_finish();
    CONF_CHECK(semctl(s, 0, SETVAL, 2) == 0, "SETVAL 2");
    CONF_CHECK(semctl(s, 0, GETVAL) == 2, "GETVAL 2");
    op.sem_num = 0;
    op.sem_op = -1;
    op.sem_flg = IPC_NOWAIT;
    CONF_CHECK(semop(s, &op, 1) == 0, "semop decrement");
    CONF_CHECK(semctl(s, 0, GETVAL) == 1, "GETVAL 1");
    op.sem_op = 1;
    CONF_CHECK(semop(s, &op, 1) == 0, "semop increment");
    CONF_CHECK(semctl(s, 0, GETVAL) == 2, "GETVAL 2 again");
    semctl(s, 0, IPC_RMID);
    return conf_finish();
}
