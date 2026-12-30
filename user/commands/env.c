/* ReUnix project code; not part of original Research Unix V7. */
/* Clean-room C11 implementation of env(1). */

#define _XOPEN_SOURCE 700

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

extern char **environ;

int main(int argc, char **argv)
{
    int i = 1;
    int clear = 0;

    while (i < argc && strcmp(argv[i], "-i") == 0) {
        clear = 1;
        i++;
    }
    if (clear)
        environ = NULL;
    while (i < argc && strchr(argv[i], '=') != NULL) {
        if (putenv(argv[i]) != 0) {
            fprintf(stderr, "env: cannot set %s\n", argv[i]);
            return 125;
        }
        i++;
    }
    if (i >= argc) {
        if (environ != NULL)
            for (int j = 0; environ[j] != NULL; j++)
                puts(environ[j]);
        return 0;
    }
    {
        const char *cmd = argv[i];
        char path[256];
        if (strchr(cmd, '/') != NULL) {
            execve(cmd, &argv[i], environ);
        } else {
            snprintf(path, sizeof(path), "/bin/%s", cmd);
            execve(path, &argv[i], environ);
            snprintf(path, sizeof(path), "/usr/bin/%s", cmd);
            execve(path, &argv[i], environ);
        }
        fprintf(stderr, "env: %s: cannot execute\n", cmd);
    }
    return 127;
}
