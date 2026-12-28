/* ReUnix project code; not part of original Research Unix V7. */
/* Clean-room C11 implementation of touch(1) with the POSIX -c option. */

#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int touch_one(const char *path, int create_if_missing)
{
    struct stat st;
    int fd;
    char byte;

    if (stat(path, &st) != 0) {
        if (!create_if_missing) {
            return 0;
        }
        fd = open(path, O_WRONLY | O_CREAT, 0666);
        if (fd < 0) {
            fprintf(stderr, "touch: cannot create %s\n", path);
            return 1;
        }
        if (close(fd) != 0) {
            fprintf(stderr, "touch: cannot close %s\n", path);
            return 1;
        }
        return 0;
    }
    if (st.st_size == 0) {
        fd = open(path, O_WRONLY | O_CREAT, 0666);
        if (fd < 0) {
            fprintf(stderr, "touch: cannot open %s\n", path);
            return 1;
        }
        if (close(fd) != 0) {
            fprintf(stderr, "touch: cannot close %s\n", path);
            return 1;
        }
        return 0;
    }
    /* V7 has no utimes syscall: read and rewrite one byte to update times. */
    fd = open(path, O_RDWR);
    if (fd < 0) {
        fd = open(path, O_WRONLY);
    }
    if (fd < 0) {
        fprintf(stderr, "touch: cannot open %s\n", path);
        return 1;
    }
    if (read(fd, &byte, 1) == 1) {
        if (lseek(fd, 0, SEEK_SET) < 0 || write(fd, &byte, 1) != 1) {
            fprintf(stderr, "touch: cannot update %s\n", path);
            close(fd);
            return 1;
        }
    }
    close(fd);
    return 0;
}

int main(int argc, char **argv)
{
    int create_if_missing = 1;
    int argi = 1;
    int status = 0;

    while (argi < argc && argv[argi][0] == '-' && argv[argi][1] != '\0') {
        const char *arg = argv[argi];
        if (strcmp(arg, "--") == 0) {
            argi++;
            break;
        }
        if (strcmp(arg, "-c") == 0) {
            create_if_missing = 0;
            argi++;
            continue;
        }
        fprintf(stderr, "touch: invalid option %s\n", arg);
        return 1;
    }

    if (argi >= argc) {
        fprintf(stderr, "usage: touch [-c] file ...\n");
        return 1;
    }
    for (; argi < argc; argi++) {
        if (touch_one(argv[argi], create_if_missing) != 0) {
            status = 1;
        }
    }
    return status;
}
