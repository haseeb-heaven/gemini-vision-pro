/* ReUnix project code; not part of original Research Unix V7. */
/* Console/serial getty: respawns login(1); supports single-user marker. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__STDC_HOSTED__) && __STDC_HOSTED__ == 0
#include <v7_sys.h>
#define platform_fork() v7_fork()
#define platform_wait(status) v7_wait(status)
#define platform_exec(path, argv, envp) v7_execve((path), (argv), (envp))
#define platform_open(path, mode) v7_open((path), (mode))
#define platform_close(fd) v7_close(fd)
#define platform_write(fd, buf, len) v7_write((fd), (buf), (len))
#define platform_exit(status) v7_exit(status)
#define platform_unlink(path) v7_unlink(path)
#else
#include <fcntl.h>
#include <unistd.h>
#include <sys/wait.h>
#define platform_fork() fork()
#define platform_wait(status) wait(status)
#define platform_exec(path, argv, envp) execve((path), (argv), (envp))
#define platform_open(path, mode) open((path), (mode))
#define platform_close(fd) close(fd)
#define platform_write(fd, buf, len) ((int)write((fd), (buf), (len)))
#define platform_exit(status) _exit(status)
#define platform_unlink(path) unlink(path)
#endif

#define GETTY_SINGLE_USER_MARKER "/etc/single-user"

extern char **environ;

static int file_exists(const char *path)
{
    int fd = platform_open(path, 0);

    if (fd >= 0) {
        (void)platform_close(fd);
        return 1;
    }
    return 0;
}

static void write_text(const char *text)
{
    (void)platform_write(1, text, strlen(text));
}

int main(int argc, char **argv)
{
    (void)argc;
    (void)argv;

    if (file_exists(GETTY_SINGLE_USER_MARKER)) {
        static char *shell_args[2];
        write_text("ReUnix single-user mode (root shell).\n");
        shell_args[0] = "sh";
        shell_args[1] = NULL;
        (void)platform_exec("/bin/sh", shell_args, environ);
        write_text("getty: cannot execute /bin/sh\n");
        return 1;
    }

    for (;;) {
        int pid = platform_fork();
        int status = 0;

        if (pid == 0) {
            static char *login_args[2];
            login_args[0] = "login";
            login_args[1] = NULL;
            (void)platform_exec("/bin/login", login_args, environ);
            write_text("getty: cannot execute /bin/login\n");
            platform_exit(1);
        }
        if (pid > 0) {
            (void)platform_wait(&status);
            (void)platform_unlink("/tmp/.reunix-session");
            write_text("\nReUnix login session ended.\n");
            continue;
        }
        write_text("getty: fork failed\n");
        return 1;
    }
}
