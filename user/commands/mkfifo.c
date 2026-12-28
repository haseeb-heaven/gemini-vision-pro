/* ReUnix project code; not part of original Research Unix V7. */
/* Clean-room C11 implementation of mkfifo(1). */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static int parse_mode(const char *text, mode_t *out)
{
    char *end = NULL;
    long value;

    if (text == NULL || text[0] < '0' || text[0] > '7') {
        return -1;
    }
    value = strtol(text, &end, 8);
    if (end == text || *end != '\0' || value < 0 || value > 07777L) {
        return -1;
    }
    *out = (mode_t)value;
    return 0;
}

int main(int argc, char **argv)
{
    mode_t mode = 0666;
    int explicit_mode = 0;
    int i = 1;
    int status = 0;

    while (i < argc && argv[i][0] == '-' && argv[i][1] != '\0') {
        if (strcmp(argv[i], "--") == 0) {
            i++;
            break;
        }
        if (strcmp(argv[i], "-m") == 0) {
            if (i + 1 >= argc || parse_mode(argv[i + 1], &mode) != 0) {
                fprintf(stderr, "mkfifo: invalid mode\n");
                return 1;
            }
            explicit_mode = 1;
            i += 2;
        } else if (strncmp(argv[i], "-m", 2) == 0) {
            if (parse_mode(argv[i] + 2, &mode) != 0) {
                fprintf(stderr, "mkfifo: invalid mode\n");
                return 1;
            }
            explicit_mode = 1;
            i++;
        } else {
            fprintf(stderr, "mkfifo: unknown option %s\n", argv[i]);
            return 1;
        }
    }
    if (i >= argc) {
        fprintf(stderr, "mkfifo: missing operand\n");
        return 1;
    }
    for (; i < argc; i++) {
        if (mkfifo(argv[i], mode) != 0) {
            fprintf(stderr, "mkfifo: cannot create %s\n", argv[i]);
            status = 1;
        } else if (explicit_mode) {
            (void)chmod(argv[i], mode);
        }
    }
    return status;
}
