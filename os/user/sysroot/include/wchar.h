/* ReUnix project code; not part of original Research Unix V7. */
#ifndef _TRUEUNIX_WCHAR_H
#define _TRUEUNIX_WCHAR_H

#include <stddef.h>

#if !defined(__cplusplus) && !defined(REUNIX_WCHAR_T_DEFINED)
#define REUNIX_WCHAR_T_DEFINED
typedef __WCHAR_TYPE__ wchar_t;
#endif
typedef unsigned int wint_t;

#define WEOF ((wint_t)-1)

wchar_t *wcscpy(wchar_t *dest, const wchar_t *src);
wchar_t *wcsncpy(wchar_t *dest, const wchar_t *src, size_t n);
size_t wcslen(const wchar_t *s);
int wcscmp(const wchar_t *a, const wchar_t *b);
int wcsncmp(const wchar_t *a, const wchar_t *b, size_t n);
wchar_t *wcschr(const wchar_t *s, wchar_t c);
wchar_t *wcscat(wchar_t *dest, const wchar_t *src);
int wctomb(char *s, wchar_t wc);
size_t wcstombs(char *dest, const wchar_t *src, size_t n);
size_t mbstowcs(wchar_t *dest, const char *src, size_t n);

#endif
