/* ReUnix project code; not part of original Research Unix V7. */
/* Clean-room C11 implementation of strings(1). */

#include <ctype.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_string(const char *buf, unsigned long offset,
                         bool show_offset, int radix)
{
    if (show_offset) {
        if (radix == 10) {
            printf("%7lu %s\n", offset, buf);
        } else if (radix == 16) {
            printf("%7lx %s\n", offset, buf);
        } else {
            printf("%7lo %s\n", offset, buf);
        }
    } else {
        puts(buf);
    }
}

static void scan_strings(FILE *fp, int min_len, bool show_offset, int radix)
{
    char buf[4096];
    unsigned char chunk[4096];
    int blen = 0;
    unsigned long offset = 0;
    unsigned long start_off = 0;
    size_t got;

    while ((got = fread(chunk, 1, sizeof(chunk), fp)) > 0) {
        size_t k;
        for (k = 0; k < got; k++) {
            int ch = chunk[k];
            if ((ch >= 0x20 && ch <= 0x7e) || ch == '\t') {
                if (blen == 0) {
                    start_off = offset;
                }
                if (blen + 1 < (int)sizeof(buf)) {
                    buf[blen++] = (char)ch;
                }
            } else {
                if (blen >= min_len) {
                    buf[blen] = '\0';
                    print_string(buf, start_off, show_offset, radix);
                }
                blen = 0;
            }
            offset++;
        }
    }
    if (blen >= min_len) {
        buf[blen] = '\0';
        print_string(buf, start_off, show_offset, radix);
    }
}

int main(int argc, char **argv)
{
    int min_len = 4;
    bool show_offset = false;
    int radix = 8;
    int argi = 1;
    int status = 0;

    while (argi < argc && argv[argi][0] == '-' && argv[argi][1] != '\0') {
        if (strcmp(argv[argi], "--") == 0) {
            argi++;
            break;
        }
        if (strcmp(argv[argi], "-o") == 0) {
            show_offset = true;
            radix = 8;
            argi++;
        } else if (strcmp(argv[argi], "-t") == 0) {
            if (argi + 1 >= argc) {
                fprintf(stderr, "strings: missing radix\n");
                return 1;
            }
            argi++;
            show_offset = true;
            if (argv[argi][0] == 'd') {
                radix = 10;
            } else if (argv[argi][0] == 'x') {
                radix = 16;
            } else if (argv[argi][0] == 'o') {
                radix = 8;
            } else {
                fprintf(stderr, "strings: invalid radix %s\n", argv[argi]);
                return 1;
            }
            argi++;
        } else if (strcmp(argv[argi], "-n") == 0) {
            if (argi + 1 >= argc) {
                fprintf(stderr, "strings: missing length\n");
                return 1;
            }
            min_len = atoi(argv[++argi]);
            argi++;
        } else if (argv[argi][1] == 'n' && argv[argi][2] != '\0') {
            min_len = atoi(argv[argi] + 2);
            argi++;
        } else if (argv[argi][1] >= '0' && argv[argi][1] <= '9') {
            min_len = atoi(argv[argi] + 1);
            argi++;
        } else {
            fprintf(stderr, "strings: invalid option %s\n", argv[argi]);
            return 1;
        }
    }

    if (min_len <= 0) {
        fprintf(stderr, "strings: invalid minimum length\n");
        return 1;
    }

    if (argi >= argc) {
        scan_strings(stdin, min_len, show_offset, radix);
        return 0;
    }

    for (int i = argi; i < argc; i++) {
        FILE *fp = (strcmp(argv[i], "-") == 0) ? stdin : fopen(argv[i], "rb");
        if (fp == NULL) {
            fprintf(stderr, "strings: cannot open %s\n", argv[i]);
            status = 1;
            continue;
        }
        scan_strings(fp, min_len, show_offset, radix);
        if (fp != stdin) {
            fclose(fp);
        }
    }
    return status;
}
