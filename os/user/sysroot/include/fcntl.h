/* ReUnix project code; not part of original Research Unix V7. */
#ifndef _TRUEUNIX_FCNTL_H
#define _TRUEUNIX_FCNTL_H

#include <sys/types.h>

#define O_RDONLY 0x0000
#define O_WRONLY 0x0001
#define O_RDWR   0x0002
#define O_ACCMODE 0x0003
#define O_NDELAY 0x0004
#define O_APPEND 0x0008
#define O_NONBLOCK 0x0080
#define O_CREAT  0x0100
#define O_TRUNC  0x0200
#define O_EXCL   0x0400
#define O_NOCTTY 0x0800

#define F_DUPFD  0
#define F_DUPFD_CLOEXEC 1030
#define F_GETFD  1
#define F_SETFD  2
#define F_GETFL  3
#define F_SETFL  4
#define F_GETLK  5
#define F_SETLK  6
#define F_SETLKW 7

#define FD_CLOEXEC 1

#define F_RDLCK 1
#define F_WRLCK 2
#define F_UNLCK 3

struct flock {
    short l_type;
    short l_whence;
    off_t l_start;
    off_t l_len;
    pid_t l_pid;
};

int open(const char *pathname, int flags, ...);
int creat(const char *pathname, mode_t mode);
int fcntl(int fd, int cmd, ...);

#define O_NOFOLLOW 0x20000
#define O_CLOEXEC 0x80000
#define O_DIRECTORY 0x10000
#define O_SYNC 0x101000
#define AT_FDCWD -100
int openat(int fd, const char *pathname, int flags, ...);
#endif
