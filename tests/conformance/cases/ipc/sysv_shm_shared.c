/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <sys/ipc.h>
#include <sys/shm.h>
#include <sys/wait.h>

int main(void)
{
    int id;
    char *p;
    int status = 0;
    pid_t pid;

    id = shmget(IPC_PRIVATE, 4096, IPC_CREAT | 0600);
    CONF_CHECK(id >= 0, "shmget");
    if (id < 0)
        return conf_finish();
    p = (char *)shmat(id, NULL, 0);
    CONF_CHECK(p != (char *)-1, "shmat");
    if (p == (char *)-1) {
        shmctl(id, IPC_RMID, NULL);
        return conf_finish();
    }
    strcpy(p, "shared");
    pid = fork();
    if (pid == 0) {
        char *q = (char *)shmat(id, NULL, 0);
        if (q == (char *)-1)
            _exit(2);
        if (strcmp(q, "shared") != 0)
            _exit(3);
        strcpy(q, "child");
        shmdt(q);
        _exit(0);
    }
    waitpid(pid, &status, 0);
    CONF_CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0,
               "child saw and updated shared memory");
    CONF_CHECK(strcmp(p, "child") == 0, "parent sees child update");
    shmdt(p);
    shmctl(id, IPC_RMID, NULL);
    return conf_finish();
}
