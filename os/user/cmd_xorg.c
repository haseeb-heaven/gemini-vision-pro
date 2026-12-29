/* ReUnix project code; not part of original Research Unix V7.
 * /usr/bin/Xorg: X11 display server entry point (x11_server.c). */

#include "x11_internal.h"
#include <signal.h>

static void write_pid_file(void)
{
    int fd;
    int pid = v7_getpid();
    char buf[16];
    int n = 0;
    char tmp[8];
    int t = 0;
    if (pid <= 0)
        return;
    while (pid > 0 && t < 8) {
        tmp[t++] = (char)('0' + (pid % 10));
        pid /= 10;
    }
    while (t > 0)
        buf[n++] = tmp[--t];
    buf[n++] = '\n';
    fd = v7_creat("/usr/reunix-xorg.pid", 0644);
    if (fd >= 0) {
        v7_write(fd, buf, (size_t)n);
        v7_close(fd);
    }
}

int main(void)
{
    signal(SIGPIPE, SIG_IGN);
    write_pid_file();
    return x11_server_main();
}
