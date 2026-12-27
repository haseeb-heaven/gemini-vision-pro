/* ReUnix project code; not part of original Research Unix V7.
 * Strict C11 syntax probe: used to record whether the on-image compiler
 * accepts C11-only constructs (inline declaration in a for header). */

#include <stdio.h>

int main(void)
{
    int total = 0;

    for (int i = 0; i < 4; i++) {
        total += i;
    }
    printf("C11_PROBE total=%d\n", total);
    return 0;
}
