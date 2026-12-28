/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <fcntl.h>
#include <sys/wait.h>
#include <sys/stat.h>

static int run_child(int fd, int cloexec)
{
    int status = 0;
    pid_t pid;
    char cmd[128];

    pid = fork();
    if (pid == 0) {
        if (cloexec) {
            if (fcntl(fd, F_SETFD, FD_CLOEXEC) != 0)
                _exit(120);
        }
        snprintf(cmd, sizeof(cmd), "echo MARK >&%d", fd);
        {
            char *argv[] = { (char *)"posix-sh", (char *)"-c", cmd, (char *)0 };
            char *envp[] = { (char *)"PATH=/bin:/usr/bin", (char *)0 };
            execve("/usr/bin/posix-sh", argv, envp);
        }
        _exit(121);
    }
    waitpid(pid, &status, 0);
    if (WIFEXITED(status))
        return WEXITSTATUS(status);
    return 122;
}

int main(void)
{
    int fd;
    struct stat st;
    off_t before;

    unlink("/tmp/cf_cloexec");
    fd = open("/tmp/cf_cloexec", O_CREAT | O_RDWR, 0644);
    CONF_CHECK(fd >= 0, "open file");
    if (fd < 0)
        return conf_finish();
    if (fd > 20) {
        CONF_CHECK(0, "unexpected fd number for probe");
        close(fd);
        unlink("/tmp/cf_cloexec");
        return conf_finish();
    }
    write(fd, "base\n", 5);
    before = 5;
    run_child(fd, 0);
    CONF_CHECK(fstat(fd, &st) == 0 && st.st_size > before,
               "inherited fd writable after exec");
    close(fd);
    unlink("/tmp/cf_cloexec");
    fd = open("/tmp/cf_cloexec", O_CREAT | O_RDWR, 0644);
    CONF_CHECK(fd >= 0 && fd <= 20, "reopen file for cloexec test");
    if (fd < 0)
        return conf_finish();
    write(fd, "base\n", 5);
    run_child(fd, 1);
    CONF_CHECK(fstat(fd, &st) == 0 && st.st_size == 5,
               "FD_CLOEXEC fd closed after exec");
    close(fd);
    unlink("/tmp/cf_cloexec");
    return conf_finish();
}
