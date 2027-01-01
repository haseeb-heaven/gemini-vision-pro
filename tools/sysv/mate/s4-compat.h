/* ReUnix project code; not part of original Research Unix V7. */
/* Forced-include prototypes missing from the S4 sysroot libc headers that
 * upstream mate-terminal/vte expect. The functions are implemented in
 * ReUnix libc; only the C declarations are supplied here. */
#ifndef REUNIX_MATE_S4_COMPAT_H
#define REUNIX_MATE_S4_COMPAT_H

int tcgetpgrp(int fd);

static inline char *strchrnul(const char *s, int c)
{
    while (*s != '\0' && *s != (char)c)
        s++;
    return (char *)s;
}

#endif
