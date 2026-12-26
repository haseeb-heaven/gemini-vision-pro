/* ReUnix project code; not part of original Research Unix V7. */

#ifndef REUNIX_USER_STDDEF_H
#define REUNIX_USER_STDDEF_H

typedef unsigned int size_t;
typedef int ssize_t;
typedef int ptrdiff_t;

#if !defined(__cplusplus) && !defined(REUNIX_WCHAR_T_DEFINED)
#define REUNIX_WCHAR_T_DEFINED
typedef __WCHAR_TYPE__ wchar_t;
#endif

#ifndef NULL
#ifdef __cplusplus
#define NULL nullptr
#else
#define NULL ((void *)0)
#endif
#endif

#define offsetof(type, member) __builtin_offsetof(type, member)

#endif
