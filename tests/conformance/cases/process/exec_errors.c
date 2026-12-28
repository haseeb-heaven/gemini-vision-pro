/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>

int main(void)
{
    int status = 0;
    pid_t pid;
    int fd;
    char *argv[] = { (char *)"missing", (char *)0 };
    char *envp[] = { (char *)"PATH=/bin:/usr/bin", (char *)0 };

    pid = fork();
    if (pid == 0) {
        errno = 0;
        execve("/tmp/cf_no_such_program", argv, envp);
        _exit(errno == ENOENT ? 101 : 102);
    }
    waitpid(pid, &status, 0);
    CONF_CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 101,
               "execve missing path -> ENOENT");

    unlink("/tmp/cf_noexec");
    fd = open("/tmp/cf_noexec", O_CREAT | O_RDWR, 0644);
    if (fd >= 0) close(fd);
    chmod("/tmp/cf_noexec", 0644);
    pid = fork();
    if (pid == 0) {
        errno = 0;
        execve("/tmp/cf_noexec", argv, envp);
        _exit(errno == EACCES ? 103 : 104);
    }
    waitpid(pid, &status, 0);
    CONF_CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 103,
               "execve non-executable -> EACCES");
    unlink("/tmp/cf_noexec");
    return conf_finish();
}
