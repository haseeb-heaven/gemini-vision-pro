/* ReUnix project code; not part of original Research Unix V7. */
#ifndef _TRUEUNIX_SYS_SELECT_H
#define _TRUEUNIX_SYS_SELECT_H

#include <sys/types.h>
#include <sys/time.h>

typedef struct {
    union {
        unsigned int bits[32];
        unsigned int fds_bits[32];
        unsigned int __fds_bits[32];
    };
} fd_set;

#define FD_ZERO(set) do { unsigned int _i; for (_i = 0; _i < 32U; _i++) (set)->bits[_i] = 0U; } while (0)
#define FD_SET(fd, set) do { int _f = (fd); if (_f >= 0 && _f < 256) (set)->bits[_f / 32] |= (1U << (_f % 32)); } while (0)
#define FD_CLR(fd, set) do { int _f = (fd); if (_f >= 0 && _f < 256) (set)->bits[_f / 32] &= ~(1U << (_f % 32)); } while (0)
#define FD_ISSET(fd, set) ((((fd) >= 0 && (fd) < 256) ? ((set)->bits[(fd) / 32] & (1U << ((fd) % 32))) : 0) != 0)

int select(int nfds, fd_set *readfds, fd_set *writefds, fd_set *exceptfds,
           struct timeval *timeout);

#define FD_SETSIZE 64
#endif
