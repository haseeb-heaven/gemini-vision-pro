/* ReUnix project code; not part of original Research Unix V7. */
#ifndef _TRUEUNIX_ERRNO_H
#define _TRUEUNIX_ERRNO_H

extern int errno;

#define EPERM   1
#define ENOENT  2
#define ESRCH   3
#define EINTR   4
#define EIO     5
#define ENXIO   6
#define E2BIG   7
#define ENOEXEC 8
#define EBADF   9
#define ECHILD  10
#define EAGAIN  11
#define ENOMEM  12
#define EACCES  13
#define EFAULT  14
#define EBUSY   16
#define EDEADLK 35
#define EEXIST  17
#define EXDEV   18
#define ENODEV  19
#define ENOTDIR 20
#define EISDIR  21
#define EINVAL  22
#define ENFILE  23
#define EMFILE  24
#define ENOTTY  25
#define EFBIG   27
#define ENOSPC  28
#define ESPIPE  29
#define EROFS   30
#define EPIPE   32
#define EDOM    33
#define ERANGE  34
#define ENAMETOOLONG 36
#define ENOLCK  37
#define ELOOP   40
#define ENOMSG  42
#define ENOSYS  38
#define EILSEQ  84
#define EDEADLK 45
#define EOVERFLOW 79
#define ENOTSOCK 88
#define EAFNOSUPPORT 97
#define EADDRINUSE   98
#define ECONNREFUSED 111

#ifndef ETIMEDOUT
#define ETIMEDOUT 110
#endif
#ifndef ECONNREFUSED
#define ECONNREFUSED 111
#endif
#ifndef ENOTCONN
#define ENOTCONN 107
#endif
#ifndef EDESTADDRREQ
#define EDESTADDRREQ 89
#endif
#define ENOTSUP 95
#define EOPNOTSUPP ENOTSUP
#define ENOTSOCK 88
#define ENOBUFS 105
#define EHOSTUNREACH 113
#define ENETUNREACH 101
#define EWOULDBLOCK EAGAIN
#define EPROTOTYPE 91
#define ENOPROTOOPT 92
#define EPROTONOSUPPORT 93
#define EADDRNOTAVAIL 99
#define ENETDOWN 100
#define ECONNRESET 104
#define EMSGSIZE 90
#define ENOTEMPTY 39
#define EINPROGRESS 115
#define ETIME 62
#define EALREADY 114
#define ESHUTDOWN 58
#endif
