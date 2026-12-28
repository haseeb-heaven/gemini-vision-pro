/* ReUnix project code; not part of original Research Unix V7. */
/* Clean-room C11 implementation of tail(1), V10-compatible -n/-N options. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TAIL_MIN_CAPACITY 4096L
#define TAIL_MAX_CAPACITY 32768L
#define TAIL_BYTES_PER_LINE 512L

static int tail_stream(FILE *fp, long lines)
{
    long capacity;
    char *buffer;
    size_t head = 0;
    size_t length = 0;
    long newlines = 0;
    int ch;

    if (lines <= 0) {
        return 0;
    }
    capacity = (lines > 64L ? 64L : lines) * TAIL_BYTES_PER_LINE;
    if (capacity < TAIL_MIN_CAPACITY) {
        capacity = TAIL_MIN_CAPACITY;
    }
    if (capacity > TAIL_MAX_CAPACITY) {
        capacity = TAIL_MAX_CAPACITY;
    }
    buffer = (char *)malloc((size_t)capacity);
    if (buffer == NULL) {
        return 1;
    }

    while ((ch = fgetc(fp)) != EOF) {
        if (length == (size_t)capacity) {
            size_t dropped = 0;
            int found_newline = 0;
            while (dropped < length) {
                if (buffer[(head + dropped) % (size_t)capacity] == '\n') {
                    found_newline = 1;
                    break;
                }
                dropped++;
            }
            if (found_newline) {
                dropped++;
                newlines--;
            } else if (capacity < 16L * 1024L * 1024L) {
                long new_capacity = capacity * 2;
                char *grown = (char *)malloc((size_t)new_capacity);
                if (grown == NULL) {
                    free(buffer);
                    return 1;
                }
                for (size_t i = 0; i < length; i++) {
                    grown[i] = buffer[(head + i) % (size_t)capacity];
                }
                free(buffer);
                buffer = grown;
                capacity = new_capacity;
                head = 0;
                dropped = 0;
            } else {
                dropped = 1;
            }
            if (dropped > 0) {
                head = (head + dropped) % (size_t)capacity;
                length -= dropped;
            }
        }
        buffer[(head + length) % (size_t)capacity] = (char)ch;
        length++;
        if (ch == '\n') {
            newlines++;
        }
    }

    if (length > 0 && buffer[(head + length - 1) % (size_t)capacity] != '\n') {
        newlines++;
    }
    while (newlines > lines && length > 0) {
        if (buffer[head] == '\n') {
            newlines--;
        }
        head = (head + 1) % (size_t)capacity;
        length--;
    }
    while (length > 0) {
        putchar(buffer[head]);
        head = (head + 1) % (size_t)capacity;
        length--;
    }

    free(buffer);
    return ferror(fp) ? 1 : 0;
}

static int tail_chars(FILE *fp, long count)
{
    char *ring;
    long capacity = count;
    long stored = 0;
    long start = 0;
    int ch;

    if (count <= 0) {
        return 0;
    }
    ring = (char *)malloc((size_t)capacity);
    if (ring == NULL) {
        fprintf(stderr, "tail: out of memory\n");
        return 1;
    }
    while ((ch = fgetc(fp)) != EOF) {
        ring[(start + stored) % capacity] = (char)ch;
        if (stored < capacity) {
            stored++;
        } else {
            start = (start + 1) % capacity;
        }
    }
    for (long i = 0; i < stored; i++) {
        putchar(ring[(start + i) % capacity]);
    }
    free(ring);
    return ferror(fp) ? 1 : 0;
}

static int tail_from_start(FILE *fp, long count, int chars)
{
    int ch;

    if (count > 1) {
        count--;
    } else {
        count = 0;
    }
    if (chars) {
        while (count > 0 && (ch = fgetc(fp)) != EOF) {
            count--;
        }
    } else {
        while (count > 0 && (ch = fgetc(fp)) != EOF) {
            if (ch == '\n') {
                count--;
            }
        }
    }
    while ((ch = fgetc(fp)) != EOF) {
        putchar(ch);
    }
    return ferror(fp) ? 1 : 0;
}

int main(int argc, char **argv)
{
    long lines = 10;
    int chars = 0;
    int from_start = 0;
    int argi = 1;
    int status = 0;
    int file_count;

    while (argi < argc && (argv[argi][0] == '-' || argv[argi][0] == '+') &&
           argv[argi][1] != '\0') {
        if (argv[argi][0] == '+' && argv[argi][1] >= '0' && argv[argi][1] <= '9') {
            from_start = 1;
            lines = (long)atoi(argv[argi] + 1);
            argi++;
            continue;
        }
        if (strcmp(argv[argi], "--") == 0) {
            argi++;
            break;
        }
        if (strcmp(argv[argi], "-n") == 0 || strcmp(argv[argi], "-c") == 0) {
            if (argi + 1 >= argc) {
                fprintf(stderr, "tail: option requires an argument\n");
                return 1;
            }
            chars = (argv[argi][1] == 'c');
            argi++;
            if (argv[argi][0] == '+') {
                from_start = 1;
                lines = (long)atoi(argv[argi] + 1);
            } else {
                lines = (long)atoi(argv[argi]);
            }
            argi++;
        } else if (argv[argi][1] == 'c' && argv[argi][2] >= '0' && argv[argi][2] <= '9') {
            chars = 1;
            lines = (long)atoi(argv[argi] + 2);
            argi++;
        } else if (argv[argi][1] >= '0' && argv[argi][1] <= '9') {
            lines = (long)atoi(argv[argi] + 1);
            argi++;
        } else if (argv[argi][1] == 'n' && argv[argi][2] >= '0' && argv[argi][2] <= '9') {
            lines = (long)atoi(argv[argi] + 2);
            argi++;
        } else {
            fprintf(stderr, "tail: invalid option %s\n", argv[argi]);
            return 1;
        }
    }

    if (lines < 0) {
        fprintf(stderr, "tail: illegal line count\n");
        return 1;
    }

    file_count = argc - argi;
    if (file_count <= 0) {
        return from_start ? tail_from_start(stdin, lines, chars)
                          : (chars ? tail_chars(stdin, lines) : tail_stream(stdin, lines));
    }

    for (int i = argi; i < argc; i++) {
        FILE *fp = (strcmp(argv[i], "-") == 0) ? stdin : fopen(argv[i], "r");
        if (fp == NULL) {
            fprintf(stderr, "tail: cannot open %s\n", argv[i]);
            status = 1;
            continue;
        }
        if (file_count > 1) {
            printf("%s==> %s <==\n", i > argi ? "\n" : "", argv[i]);
        }
        if ((from_start ? tail_from_start(fp, lines, chars)
                        : (chars ? tail_chars(fp, lines) : tail_stream(fp, lines))) != 0) {
            status = 1;
        }
        if (fp != stdin) {
            fclose(fp);
        }
    }
    return status;
}
