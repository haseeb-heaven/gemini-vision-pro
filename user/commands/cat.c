/* ReUnix project code; not part of original Research Unix V7. */
/* Clean-room C11 implementation of cat(1) with the POSIX -u option. */

#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static int copy_stream(int fd)
{
    char buffer[4096];
    ssize_t got;

    while ((got = read(fd, buffer, sizeof(buffer))) > 0) {
        ssize_t written = 0;
        while (written < got) {
            ssize_t n = write(1, buffer + written, (size_t)(got - written));
            if (n <= 0) {
                fprintf(stderr, "cat: write error\n");
                return 1;
            }
            written += n;
        }
    }
    if (got < 0) {
        fprintf(stderr, "cat: read error\n");
        return 1;
    }
    return 0;
}

int main(int argc, char **argv)
{
    int status = 0;
    int had_file = 0;
    int argi = 1;

    while (argi < argc && argv[argi][0] == '-' && argv[argi][1] != '\0') {
        if (strcmp(argv[argi], "--") == 0) {
            argi++;
            break;
        }
        if (strcmp(argv[argi], "-u") == 0) {
            /* -u requests unbuffered output; this implementation writes through. */
            argi++;
            continue;
        }
        fprintf(stderr, "cat: invalid option %s\n", argv[argi]);
        return 1;
    }

    for (; argi < argc; argi++) {
        int fd;
        had_file = 1;
        fd = (strcmp(argv[argi], "-") == 0) ? 0 : open(argv[argi], O_RDONLY);
        if (fd < 0) {
            fprintf(stderr, "cat: cannot open %s\n", argv[argi]);
            status = 1;
            continue;
        }
        if (copy_stream(fd) != 0) {
            status = 1;
        }
        if (fd != 0) {
            close(fd);
        }
    }
    if (!had_file && copy_stream(0) != 0) {
        status = 1;
    }
    return status;
}
