/* ReUnix project code; not part of original Research Unix V7. */
#ifndef _TRUEUNIX_ASSERT_H
#define _TRUEUNIX_ASSERT_H

#ifdef __cplusplus
extern "C" {
#endif

#ifdef NDEBUG
#define assert(expression) ((void)0)
#else
void __assert_fail(const char *expression, const char *file, int line);
#define assert(expression) ((expression) ? (void)0 : __assert_fail(#expression, __FILE__, __LINE__))
#endif


#ifdef __cplusplus
}
#endif
#endif
