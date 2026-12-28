/* ReUnix project code; not part of original Research Unix V7. */
#ifndef _TRUEUNIX_FENV_H
#define _TRUEUNIX_FENV_H

#define FE_INVALID   0x01
#define FE_DIVBYZERO 0x04
#define FE_OVERFLOW  0x08
#define FE_UNDERFLOW 0x10
#define FE_INEXACT   0x20
#define FE_ALL_EXCEPT (FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW | FE_INEXACT)

#define FE_TONEAREST  0
#define FE_DOWNWARD   1
#define FE_UPWARD     2
#define FE_TOWARDZERO 3

static inline int feclearexcept(int excepts)
{
    (void)excepts;
    return 0;
}

static inline int fetestexcept(int excepts)
{
    (void)excepts;
    return 0;
}

static inline int feraiseexcept(int excepts)
{
    (void)excepts;
    return 0;
}

static inline int fegetround(void)
{
    return FE_TONEAREST;
}

static inline int fesetround(int mode)
{
    (void)mode;
    return 0;
}

#endif
