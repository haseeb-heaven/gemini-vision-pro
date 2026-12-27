/* ReUnix project code; not part of original Research Unix V7. */
/* Exec target for the process stress tests: exits with the decimal code
 * given as argv[1]. */

#include "process_util.h"

int main(int argc, char **argv)
{
    int code = 0;

    if (argc >= 2) {
        const char *p = argv[1];
        while (*p >= '0' && *p <= '9') {
            code = code * 10 + (*p - '0');
            p++;
        }
    }
    v7_exit(code & 0377);
    return 0;
}
