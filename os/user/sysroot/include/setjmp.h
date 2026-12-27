/* ReUnix project code; not part of original Research Unix V7. */
#ifndef _TRUEUNIX_SETJMP_H
#define _TRUEUNIX_SETJMP_H

#ifdef __cplusplus
extern "C" {
#endif

typedef int jmp_buf[8];

int setjmp(jmp_buf env);
void longjmp(jmp_buf env, int value);
#define _setjmp setjmp
#define _longjmp longjmp


#ifdef __cplusplus
}
#endif
#endif
