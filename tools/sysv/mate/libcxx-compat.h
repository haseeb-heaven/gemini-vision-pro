/* ReUnix project code; not part of original Research Unix V7. */
/* Forced-include compatibility definitions for the host LLVM libc++ headers
 * when cross-building upstream C++ userland (vte-2.91) for AT&T SVR4.2.
 * The ReUnix S4 libc headers predate C11 <stddef.h>/<wchar.h> additions, and
 * a few declarations are C-linkage only, so they are supplied here. */
#ifndef REUNIX_MATE_LIBCXX_COMPAT_H
#define REUNIX_MATE_LIBCXX_COMPAT_H

#include <stddef.h>

typedef struct {
    long long __reunix_align_ll;
    long double __reunix_align_ld;
} max_align_t;

typedef int mbstate_t;

#ifdef __cplusplus
extern "C" {
#endif

#include <sys/types.h>
#include <signal.h>
#include <termios.h>

int mkstemp(char *tmpl);
int open(const char *, int, ...);
int close(int);
pid_t setsid(void);
uid_t getuid(void);
struct passwd;
struct passwd *getpwuid(uid_t);
int sigemptyset(sigset_t *set);
void (*signal(int signal_number, void (*handler)(int)))(int);
int chdir(const char *path);
pid_t getpgid(pid_t pid);
int fcntl(int fd, int cmd, ...);
pid_t getpid(void);
int dup2(int oldfd, int newfd);
void _exit(int status);
int ioctl(int fd, unsigned long request, ...);
pid_t fork(void);
ssize_t read(int fd, void *buf, size_t count);
ssize_t write(int fd, const void *buf, size_t count);
int execve(const char *pathname, char *const argv[], char *const envp[]);
int execv(const char *pathname, char *const argv[]);
int lseek(int fd, int offset, int whence);
int unlink(const char *pathname);
int ftruncate(int fd, int length);
int tcgetattr(int fd, struct termios *termios_p);
void *wmemchr(const void *s, int c, unsigned int n);

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
namespace std {
inline namespace __1 {
[[noreturn]] inline void __throw_out_of_range(const char *) { __builtin_trap(); }
[[noreturn]] inline void __throw_out_of_range_fmt(const char *, ...) { __builtin_trap(); }
[[noreturn]] inline void __throw_length_error(const char *) { __builtin_trap(); }
[[noreturn]] inline void __throw_logic_error(const char *) { __builtin_trap(); }
[[noreturn]] inline void __throw_invalid_argument(const char *) { __builtin_trap(); }
[[noreturn]] inline void __throw_runtime_error(const char *) { __builtin_trap(); }
[[noreturn]] inline void __throw_domain_error(const char *) { __builtin_trap(); }
[[noreturn]] inline void __throw_range_error(const char *) { __builtin_trap(); }
[[noreturn]] inline void __throw_overflow_error(const char *) { __builtin_trap(); }
[[noreturn]] inline void __throw_underflow_error(const char *) { __builtin_trap(); }
}
}
#endif

#ifndef W_EXITCODE
#define W_EXITCODE(ret, sig) ((ret) << 8 | (sig))
#endif

#endif
