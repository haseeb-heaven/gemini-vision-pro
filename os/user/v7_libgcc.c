/* ReUnix project code; not part of original Research Unix V7. */
/* 64-bit integer division/modulo helpers required when linking i386 objects
   compiled for the freestanding ReUnix target (compiler-rt builtins absent). */

#include <stdint.h>
#include <stdlib.h>

uint64_t __udivmoddi4(uint64_t numerator, uint64_t denominator, uint64_t *remainder)
{
    uint64_t quotient = 0;
    uint64_t rest = 0;
    int bits = 64;

    if (denominator == 0) {
        if (remainder != 0)
            *remainder = 0;
        return 0;
    }
    if (denominator > numerator) {
        if (remainder != 0)
            *remainder = numerator;
        return 0;
    }
    while (bits-- > 0) {
        rest = (rest << 1) | ((numerator >> bits) & 1U);
        if (rest >= denominator) {
            rest -= denominator;
            quotient |= (uint64_t)1 << bits;
        }
    }
    if (remainder != 0)
        *remainder = rest;
    return quotient;
}

uint64_t __udivdi3(uint64_t numerator, uint64_t denominator)
{
    return __udivmoddi4(numerator, denominator, 0);
}

uint64_t __umoddi3(uint64_t numerator, uint64_t denominator)
{
    uint64_t remainder = 0;
    __udivmoddi4(numerator, denominator, &remainder);
    return remainder;
}

int64_t __divdi3(int64_t numerator, int64_t denominator)
{
    int negative = (numerator < 0) != (denominator < 0);
    uint64_t left = numerator < 0 ? (uint64_t)(-numerator) : (uint64_t)numerator;
    uint64_t right = denominator < 0 ? (uint64_t)(-denominator) : (uint64_t)denominator;
    uint64_t quotient = __udivmoddi4(left, right, 0);
    return negative ? -(int64_t)quotient : (int64_t)quotient;
}

int64_t __moddi3(int64_t numerator, int64_t denominator)
{
    int negative = numerator < 0;
    uint64_t left = numerator < 0 ? (uint64_t)(-numerator) : (uint64_t)numerator;
    uint64_t right = denominator < 0 ? (uint64_t)(-denominator) : (uint64_t)denominator;
    uint64_t remainder = 0;
    __udivmoddi4(left, right, &remainder);
    return negative ? -(int64_t)remainder : (int64_t)remainder;
}

lldiv_t lldiv(long long x, long long y)
{
    lldiv_t r;
    r.quot = x / y;
    r.rem = x % y;
    return r;
}
