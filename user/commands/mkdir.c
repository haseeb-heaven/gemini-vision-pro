/* ReUnix project code; not part of original Research Unix V7. */
/* Clean-room C11 implementation of mkdir(1) with the POSIX -p option. */

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

static int make_directory(const char *path, mode_t mode, int explicit_mode)
{
    struct stat st;

    if (mkdir(path, mode) == 0) {
        if (explicit_mode) {
            (void)chmod(path, mode);
        }
        return 0;
    }
    if (errno == EEXIST && stat(path, &st) == 0 && S_ISDIR(st.st_mode)) {
        if (explicit_mode) {
            (void)chmod(path, mode);
        }
        return 0;
    }
    fprintf(stderr, "mkdir: cannot create %s\n", path);
    return 1;
}

static int make_parents(const char *path, mode_t mode, int explicit_mode)
{
    char buffer[1024];
    size_t len = strlen(path);

    if (len == 0 || len >= sizeof(buffer)) {
        fprintf(stderr, "mkdir: invalid path %s\n", path);
        return 1;
    }
    memcpy(buffer, path, len + 1);
    for (size_t i = 1; i < len; i++) {
        if (buffer[i] == '/') {
            struct stat st;
            buffer[i] = '\0';
            if (mkdir(buffer, 0777) != 0) {
                if (!(errno == EEXIST && stat(buffer, &st) == 0 && S_ISDIR(st.st_mode))) {
                    fprintf(stderr, "mkdir: cannot create %s\n", buffer);
                    return 1;
                }
            }
            buffer[i] = '/';
        }
    }
    return make_directory(path, mode, explicit_mode);
}

int main(int argc, char **argv)
{
    int parents = 0;
    int explicit_mode = 0;
    mode_t mode = 0777;
    int argi = 1;
    int status = 0;

    while (argi < argc && argv[argi][0] == '-' && argv[argi][1] != '\0') {
        const char *arg = argv[argi];
        if (strcmp(arg, "--") == 0) {
            argi++;
            break;
        }
        if (strcmp(arg, "-p") == 0) {
            parents = 1;
            argi++;
        } else if (strcmp(arg, "-m") == 0) {
            if (argi + 1 >= argc) {
                fprintf(stderr, "mkdir: option -m requires an argument\n");
                return 1;
            }
            mode = (mode_t)strtol(argv[argi + 1], NULL, 8);
            explicit_mode = 1;
            argi += 2;
        } else if (strncmp(arg, "-m", 2) == 0) {
            mode = (mode_t)strtol(arg + 2, NULL, 8);
            explicit_mode = 1;
            argi++;
        } else {
            fprintf(stderr, "mkdir: invalid option %s\n", arg);
            return 1;
        }
    }

    if (argi >= argc) {
        fprintf(stderr, "usage: mkdir [-p] [-m mode] directory ...\n");
        return 1;
    }
    for (; argi < argc; argi++) {
        int rc = parents ? make_parents(argv[argi], mode, explicit_mode)
                         : make_directory(argv[argi], mode, explicit_mode);
        if (rc != 0) {
            status = 1;
        }
    }
    return status;
}
