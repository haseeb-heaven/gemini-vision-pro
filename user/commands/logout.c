/* ReUnix project code; not part of original Research Unix V7. */
/* logout(1): terminate the interactive login shell and return to login. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__STDC_HOSTED__) && __STDC_HOSTED__ == 0
#include <v7_sys.h>
#define platform_open(path, mode) v7_open((path), (mode))
#define platform_read(fd, buf, len) v7_read((fd), (buf), (len))
#define platform_close(fd) v7_close(fd)
#define platform_unlink(path) v7_unlink(path)
#define platform_kill(pid, sig) v7_kill((pid), (sig))
#define platform_getuid() v7_getuid()
#define platform_exit(status) v7_exit(status)
#else
#include <fcntl.h>
#include <unistd.h>
#include <signal.h>
#define platform_open(path, mode) open((path), (mode))
#define platform_read(fd, buf, len) ((int)read((fd), (buf), (len)))
#define platform_close(fd) close(fd)
#define platform_unlink(path) unlink(path)
#define platform_kill(pid, sig) kill((pid), (sig))
#define platform_getuid() ((int)getuid())
#define platform_exit(status) _exit(status)
#endif

#define SESSION_FILE "/tmp/.reunix-session"

int main(void)
{
    char buffer[32];
    int fd = platform_open(SESSION_FILE, 0);
    int length;
    int pid = 0;
    int i;

    if (fd < 0) {
        fprintf(stderr, "logout: no active login session\n");
        return 1;
    }
    length = platform_read(fd, buffer, sizeof(buffer) - 1);
    (void)platform_close(fd);
    if (length <= 0) {
        (void)platform_unlink(SESSION_FILE);
        fprintf(stderr, "logout: invalid session state\n");
        return 1;
    }
    buffer[length] = '\0';
    for (i = 0; i < length && buffer[i] >= '0' && buffer[i] <= '9'; i++) {
        pid = pid * 10 + (buffer[i] - '0');
    }
    (void)platform_unlink(SESSION_FILE);
    if (i == 0 || pid <= 1) {
        fprintf(stderr, "logout: invalid session pid\n");
        return 1;
    }
    /* The V7 Bourne shell ignores SIGTERM and resets on interactive exit,
     * so terminate the recorded login shell directly. */
    (void)platform_kill(pid, 9);
    platform_exit(0);
    return 0;
}
