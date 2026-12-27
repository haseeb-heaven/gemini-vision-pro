/* ReUnix project code; not part of original Research Unix V7.
 * Small application compiled and run inside the guest by the on-image
 * /bin/cc compiler (V7 C dialect). Exits 7 when the first argument starts
 * with 'f' so the demo can verify non-zero exit status propagation. */

#include <stdio.h>

int main(argc, argv)
int argc; /* NOSONAR: V7 cc is pre-ANSI and rejects ANSI prototypes */
char **argv; /* NOSONAR: V7 cc is pre-ANSI and rejects ANSI prototypes */
{
    int i;
    int acc;

    acc = 1;
    printf("DEMO_APP start argc=%d\n", argc);
    i = 1;
    while (i <= 12) {
        acc = (acc * 31 + i) % 1000003;
        i++;
    }
    printf("DEMO_APP result=%d\n", acc);
    if (argc > 1 && argv[1][0] == 'f') {
        printf("DEMO_APP fail-mode\n");
        return 7;
    }
    printf("DEMO_APP ok\n");
    return 0;
}
