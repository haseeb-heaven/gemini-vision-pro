/* ReUnix project code; not part of original Research Unix V7. */
/*
 * Standard POSIX/SVR4 wrapper library forwarding to native ReUnix syscalls
 * and userland runtime libraries for the IA-32 cross-compilation sysroot.
 */

#include "v7_sys.h"
#include "v7_dl.h"
#include "v7_pthread.h"

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <dirent.h>
#include <locale.h>
#include <langinfo.h>
#include <poll.h>
#include <dlfcn.h>
#include <pthread.h>
#include <signal.h>
#include <time.h>
#include <sys/select.h>
#include <sys/time.h>
#include <sys/ipc.h>
#include <resolv.h>
#include <sys/shm.h>
#include <sys/sem.h>
#include <sys/msg.h>
#include <sys/resource.h>
#include <ulimit.h>
#include "reunix/w5_services.h"
#include <netdb.h>
#include <termios.h>
#include <wchar.h>
#include <wctype.h>
#include "reunix_dns_wire.h"
#include "reunix_l10n.h"

int errno = 0;
int h_errno = 0;

#define REUNIX_SOCK_FD_MAX 64
struct reunix_sock_state {
    int inited;
    int nonblock;
    int rcvtimeo_ms;
    int sndtimeo_ms;
    int family;
    int connected;
    int pair;
    int pair_rd;
    int pair_wr;
    int placeholder;
    int unix_listen;
    int listen_q;
    int alive_wr;
    char unix_path[108];
};
static struct reunix_sock_state reunix_socks[REUNIX_SOCK_FD_MAX];

static struct reunix_sock_state *reunix_sock_state(int fd)
{
    if (fd < 0 || fd >= REUNIX_SOCK_FD_MAX)
        return NULL;
    return &reunix_socks[fd];
}

static void reunix_sock_reset(int fd)
{
    struct reunix_sock_state *st = reunix_sock_state(fd);

    if (st != NULL) {
        memset(st, 0, sizeof(*st));
        st->inited = 1;
        st->rcvtimeo_ms = -1;
        st->sndtimeo_ms = -1;
        st->pair_rd = -1;
        st->pair_wr = -1;
        st->listen_q = -1;
        st->alive_wr = -1;
    }
}

#ifdef REUNIX_SVR4
static long long reunix_poll_now_ms(void);
#endif

#define REUNIX_FD_MAX 64
static unsigned int reunix_fd_status[REUNIX_FD_MAX];
static unsigned char reunix_fd_cloexec[REUNIX_FD_MAX];
static char reunix_fd_path[REUNIX_FD_MAX][128];

static struct reunix_sock_state *reunix_pair_state(int fd)
{
    struct reunix_sock_state *st = reunix_sock_state(fd);

    if (st != NULL && st->inited && st->pair)
        return st;
    return NULL;
}

static void reunix_fd_forget(int fd)
{
    if (fd >= 0 && fd < REUNIX_FD_MAX) {
        reunix_fd_status[fd] = 0;
        reunix_fd_cloexec[fd] = 0;
        reunix_fd_path[fd][0] = 0;
    }
}

static int reunix_fd_wait(int fd, short events)
{
    struct pollfd pfd;
    int r;

    if (fd < 0 || fd >= REUNIX_FD_MAX || (reunix_fd_status[fd] & O_NONBLOCK) == 0)
        return 0;
    pfd.fd = fd;
    pfd.events = events;
    pfd.revents = 0;
    r = poll(&pfd, 1, 0);
    if (r < 0)
        return 0;
    if (r == 0 || (pfd.revents & (events | POLLHUP | POLLERR | POLLNVAL)) == 0) {
        errno = EAGAIN;
        return -1;
    }
    return 0;
}

static int reunix_sock_precheck(int fd, short events)
{
    struct reunix_sock_state *st = reunix_sock_state(fd);
    struct pollfd pfd;
    int timeout_ms;
    int r;

    if (st == NULL || !st->inited)
        return 0;
    if (st->nonblock)
        timeout_ms = 0;
    else if (st->rcvtimeo_ms >= 0)
        timeout_ms = st->rcvtimeo_ms;
    else
        return 0;
    pfd.fd = fd;
    pfd.events = events;
    pfd.revents = 0;
    r = poll(&pfd, 1, timeout_ms);
    if (r > 0 && (pfd.revents & (events | POLLHUP | POLLERR)) != 0)
        return 0;
    errno = EAGAIN;
    return -1;
}

static int reunix_sock_sendprecheck(int fd)
{
    struct reunix_sock_state *st = reunix_sock_state(fd);
    struct pollfd pfd;
    int timeout_ms;
    int r;

    if (st == NULL || !st->inited)
        return 0;
    if (st->nonblock)
        timeout_ms = 0;
    else if (st->sndtimeo_ms >= 0)
        timeout_ms = st->sndtimeo_ms;
    else
        return 0;
    pfd.fd = fd;
    pfd.events = POLLOUT;
    pfd.revents = 0;
    r = poll(&pfd, 1, timeout_ms);
    if (r > 0 && (pfd.revents & (POLLOUT | POLLHUP | POLLERR)) != 0)
        return 0;
    errno = EAGAIN;
    return -1;
}

static int dns_parse_ip(const char *text, unsigned char out[4])
{
    int i;

    if (text == NULL)
        return -1;
    for (i = 0; i < 4; i++) {
        int value = 0;
        int digits = 0;

        while (*text >= '0' && *text <= '9') {
            value = value * 10 + (*text - '0');
            if (value > 255)
                return -1;
            digits = 1;
            text++;
        }
        if (!digits)
            return -1;
        out[i] = (unsigned char)value;
        if (i < 3) {
            if (*text != '.')
                return -1;
            text++;
        }
    }
    return (*text == '\0' || *text == ' ' || *text == '\t' ||
        *text == '\n' || *text == '\r') ? 0 : -1;
}

static void dns_config(unsigned char server[4], unsigned short *port)
{
    FILE *fp;
    char line[128];
    const char *env;

    server[0] = 10;
    server[1] = 0;
    server[2] = 2;
    server[3] = 3;
    *port = 53;
    fp = fopen("/etc/resolv.conf", "r");
    if (fp != NULL) {
        while (fgets(line, (int)sizeof(line), fp) != NULL) {
            char *p = line;

            while (*p == ' ' || *p == '\t')
                p++;
            if (strncmp(p, "nameserver", 10) != 0)
                continue;
            p += 10;
            while (*p == ' ' || *p == '\t')
                p++;
            if (dns_parse_ip(p, server) == 0)
                break;
        }
        fclose(fp);
    }
    env = getenv("REUNIX_DNS_SERVER");
    if (env != NULL)
        (void)dns_parse_ip(env, server);
    env = getenv("REUNIX_DNS_PORT");
    if (env != NULL) {
        long value = strtol(env, NULL, 10);

        if (value > 0 && value < 65536)
            *port = (unsigned short)value;
    }
}

static unsigned short dns_next_id(void)
{
    static unsigned short counter = 0x4a21;

    counter = (unsigned short)(counter + 0x0103);
    if (counter == 0)
        counter = 1;
    return counter;
}

static int dns_query_tcp(const unsigned char *query, int qlen,
    const unsigned char *server, unsigned short port, unsigned short id,
    unsigned char *answer, int answer_length)
{
    struct sockaddr_in dst;
    unsigned char hdr[2];
    int fd;
    int got;
    int total;

    fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0)
        return -1;
    memset(&dst, 0, sizeof(dst));
    dst.sin_family = AF_INET;
    dst.sin_port = htons(port);
    memcpy(&dst.sin_addr, server, 4);
    if (connect(fd, (const struct sockaddr *)&dst, sizeof(dst)) < 0) {
        close(fd);
        return -1;
    }
    hdr[0] = (unsigned char)((qlen >> 8) & 0xff);
    hdr[1] = (unsigned char)(qlen & 0xff);
    if (send(fd, hdr, 2, 0) != 2 || send(fd, query, (size_t)qlen, 0) != qlen) {
        close(fd);
        return -1;
    }
    got = 0;
    while (got < 2) {
        int r = (int)recv(fd, hdr + got, (size_t)(2 - got), 0);

        if (r <= 0)
            break;
        got += r;
    }
    if (got != 2) {
        close(fd);
        return -1;
    }
    total = ((int)hdr[0] << 8) | hdr[1];
    if (total < 12 || total > answer_length) {
        close(fd);
        return -1;
    }
    got = 0;
    while (got < total) {
        int r = (int)recv(fd, answer + got, (size_t)(total - got), 0);

        if (r <= 0)
            break;
        got += r;
    }
    close(fd);
    if (got != total)
        return -1;
    if ((((unsigned short)answer[0] << 8) | answer[1]) != id)
        return -1;
    return total;
}

int reunix_dns_query(const char *name, int qtype, unsigned char *answer,
    int answer_length)
{
    unsigned char server[4];
    unsigned short port;
    unsigned char query[REUNIX_DNS_MAX_MSG];
    struct sockaddr_in dst;
    int fd;
    int attempt;
    int r;

    if (name == NULL || answer == NULL || answer_length < 12)
        return -1;
    if (qtype <= 0)
        qtype = 1;
    if (answer_length > REUNIX_DNS_MAX_MSG)
        answer_length = REUNIX_DNS_MAX_MSG;
    dns_config(server, &port);
    fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0) {
        h_errno = NO_RECOVERY;
        return -1;
    }
    for (attempt = 0; attempt < 2; attempt++) {
        unsigned short id = dns_next_id();
        struct pollfd pfd;
        socklen_t slen;
        int qlen;

        qlen = reunix_dns_build_query(query, (int)sizeof(query), id, name,
            (unsigned short)qtype);
        if (qlen < 0) {
            close(fd);
            h_errno = HOST_NOT_FOUND;
            return -1;
        }
        memset(&dst, 0, sizeof(dst));
        dst.sin_family = AF_INET;
        dst.sin_port = htons(port);
        memcpy(&dst.sin_addr, server, 4);
        if (sendto(fd, query, (size_t)qlen, 0, (const struct sockaddr *)&dst,
            sizeof(dst)) < 0) {
            close(fd);
            h_errno = TRY_AGAIN;
            return -1;
        }
        pfd.fd = fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        r = poll(&pfd, 1, 1500);
        if (r <= 0 || (pfd.revents & POLLIN) == 0)
            continue;
        slen = sizeof(dst);
        r = (int)recvfrom(fd, answer, (size_t)answer_length, 0,
            (struct sockaddr *)&dst, &slen);
        if (r < 12)
            continue;
        if ((((unsigned short)answer[0] << 8) | answer[1]) != id)
            continue;
        if ((answer[2] & 0x02) != 0) {
            int tr = dns_query_tcp(query, qlen, server, port, id, answer,
                answer_length);

            if (tr >= 12) {
                close(fd);
                if ((answer[3] & 0x0f) != 0)
                    h_errno = HOST_NOT_FOUND;
                else
                    h_errno = 0;
                return tr;
            }
            continue;
        }
        close(fd);
        if ((answer[3] & 0x0f) != 0)
            h_errno = HOST_NOT_FOUND;
        else
            h_errno = 0;
        return r;
    }
    close(fd);
    h_errno = TRY_AGAIN;
    return -1;
}

int reunix_dns_resolve(const char *name, unsigned int *addr_be)
{
    unsigned char msg[REUNIX_DNS_MAX_MSG];
    unsigned char addr[4];
    int n;
    int r;

    if (name == NULL || addr_be == NULL)
        return -1;
    n = reunix_dns_query(name, 1, msg, (int)sizeof(msg));
    if (n < 0)
        return h_errno == TRY_AGAIN ? -2 : -1;
    r = reunix_dns_parse_a(msg, n, 0, addr);
    if (r == 0) {
        memcpy(addr_be, addr, 4);
        return 0;
    }
    return -1;
}

static int sync_err(int ret)
{
    if (ret < 0)
        errno = v7_errno;
    return ret;
}

ssize_t read(int fd, void *buf, size_t count)
{
    struct reunix_sock_state *pst = reunix_pair_state(fd);
    int rfd = pst != NULL ? pst->pair_rd : fd;

    if (rfd < 0) {
        errno = EBADF;
        return -1;
    }
    if (reunix_fd_wait(fd, POLLIN) != 0)
        return -1;
    return (ssize_t)sync_err(v7_read(rfd, buf, count));
}

ssize_t write(int fd, const void *buf, size_t count)
{
    struct reunix_sock_state *pst = reunix_pair_state(fd);
    int wfd = pst != NULL ? pst->pair_wr : fd;

    if (wfd < 0) {
        errno = EBADF;
        return -1;
    }
    if (pst == NULL && fd >= 0 && fd < REUNIX_FD_MAX &&
        (reunix_fd_status[fd] & O_APPEND) != 0)
        v7_lseek(fd, 0, SEEK_END);
    if (reunix_fd_wait(fd, POLLOUT) != 0)
        return -1;
    return (ssize_t)sync_err(v7_write(wfd, buf, count));
}

int close(int fd)
{
    struct reunix_sock_state *pst = reunix_pair_state(fd);

#ifdef REUNIX_SVR4
    if (fd >= 0 && fd < REUNIX_SOCK_FD_MAX) {
        struct reunix_sock_state *lst = reunix_sock_state(fd);

        if (lst != NULL && lst->inited && lst->unix_listen) {
            if (lst->listen_q >= 0)
                (void)v7_close(lst->listen_q);
            if (lst->alive_wr >= 0)
                (void)v7_close(lst->alive_wr);
            if (lst->unix_path[0] != '\0')
                (void)v7_unlink(lst->unix_path);
            reunix_sock_reset(fd);
            reunix_fd_forget(fd);
            return sync_err(v7_close(fd));
        }
    }
#endif
    if (pst != NULL) {
        int rd = pst->pair_rd;
        int wr = pst->pair_wr;
        int ph = (pst->placeholder && fd != rd && fd != wr) ? fd : -1;

        pst->pair = 0;
        pst->pair_rd = -1;
        pst->pair_wr = -1;
        reunix_sock_reset(fd);
        reunix_fd_forget(fd);
        if (rd >= 0)
            (void)v7_close(rd);
        if (wr >= 0 && wr != rd)
            (void)v7_close(wr);
        if (ph >= 0)
            (void)v7_close(ph);
        return 0;
    }
    reunix_sock_reset(fd);
    reunix_fd_forget(fd);
    return sync_err(v7_close(fd));
}

off_t lseek(int fd, off_t offset, int whence)
{
    int32_t r;
    if (whence != SEEK_SET && whence != SEEK_CUR && whence != SEEK_END) {
        errno = EINVAL;
        return -1;
    }
    if (whence == SEEK_SET && offset < 0) {
        errno = EINVAL;
        return -1;
    }
    r = v7_lseek(fd, (int32_t)offset, whence);
    if (r < 0)
        errno = v7_errno;
    return (off_t)r;
}

int open(const char *pathname, int flags, ...)
{
    int acc = flags & O_ACCMODE;
    int fd;
    mode_t mode = 0666;

    if (flags & O_CREAT) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, unsigned int);
        va_end(ap);
    }
    if (flags & O_TRUNC) {
        if (flags & O_EXCL) {
            int probe = v7_open(pathname, acc);
            if (probe >= 0) {
                v7_close(probe);
                errno = EEXIST;
                return -1;
            }
            if (v7_errno != ENOENT && !(flags & O_CREAT)) {
                errno = v7_errno;
                return -1;
            }
        } else if (!(flags & O_CREAT)) {
            int probe = v7_open(pathname, acc);
            if (probe < 0)
                return sync_err(probe);
            v7_close(probe);
        }
        fd = v7_creat(pathname, (int)mode);
        if (fd >= 0 && acc != O_WRONLY) {
            v7_close(fd);
            fd = v7_open(pathname, acc);
        }
    } else if (flags & O_CREAT) {
        if (flags & O_EXCL) {
            fd = v7_open(pathname, acc);
            if (fd >= 0) {
                v7_close(fd);
                errno = EEXIST;
                return -1;
            }
        }
        fd = v7_open(pathname, acc);
        if (fd < 0)
            fd = v7_creat(pathname, (int)mode);
        if (fd >= 0 && acc != O_WRONLY) {
            v7_close(fd);
            fd = v7_open(pathname, acc);
        }
    } else {
        fd = v7_open(pathname, acc);
    }
    if (fd >= 0) {
        if (fd < REUNIX_FD_MAX) {
            unsigned int status = 0;
            if (flags & O_APPEND)
                status |= O_APPEND;
            if (flags & O_NONBLOCK)
                status |= O_NONBLOCK;
            reunix_fd_status[fd] = status;
            reunix_fd_cloexec[fd] = (flags & O_CLOEXEC) ? 1 : 0;
            strncpy(reunix_fd_path[fd], pathname, sizeof(reunix_fd_path[fd]) - 1);
            reunix_fd_path[fd][sizeof(reunix_fd_path[fd]) - 1] = 0;
        }
        if (flags & O_APPEND)
            v7_lseek(fd, 0, SEEK_END);
    }
    return sync_err(fd);
}

int creat(const char *pathname, mode_t mode)
{
    return sync_err(v7_creat(pathname, (int)mode));
}

static pid_t reunix_known_ppid = 1;

pid_t fork(void)
{
    pid_t parent = (pid_t)v7_getpid();
    pid_t r = (pid_t)sync_err(v7_fork());
    if (r < 0)
        return r;
#ifdef REUNIX_SVR4
    /* SVR4 fork returns the parent pid in the child; normalize to 0. */
    if ((pid_t)v7_getpid() != parent) {
        reunix_known_ppid = parent;
        return 0;
    }
#else
    if (r == 0)
        reunix_known_ppid = parent;
#endif
    return r;
}

pid_t getppid(void)
{
    return reunix_known_ppid;
}

mode_t umask(mode_t mask)
{
    int r = v7_umask((int)mask);
    if (r < 0) {
        errno = v7_errno;
        return (mode_t)-1;
    }
    return (mode_t)r;
}

pid_t getpid(void)
{
    return (pid_t)v7_getpid();
}

uid_t getuid(void)
{
    return (uid_t)v7_getuid();
}

gid_t getgid(void)
{
    return (gid_t)v7_getgid();
}

int setuid(uid_t uid)
{
    return sync_err(v7_setuid((int)uid));
}

int setgid(gid_t gid)
{
    return sync_err(v7_setgid((int)gid));
}

int setgroups(size_t size, const gid_t *list)
{
    int gids[16];
    size_t i;

    if (size > 16) {
        errno = EINVAL;
        return -1;
    }
    for (i = 0; i < size; i++) {
        gids[i] = (int)list[i];
    }
    return sync_err(v7_setgroups((int)size, gids));
}

int getgroups(int size, gid_t list[])
{
    int gids[16];
    int count = v7_getgroups(size == 0 ? 0 : (size < 16 ? size : 16), gids);
    int i;

    if (count < 0) {
        return sync_err(-1);
    }
    if (size == 0) {
        return count;
    }
    if (size < count) {
        errno = EINVAL;
        return -1;
    }
    for (i = 0; i < count; i++) {
        list[i] = (gid_t)gids[i];
    }
    return count;
}

int pipe(int pipefd[2])
{
    return sync_err(v7_pipe(pipefd));
}

int dup(int oldfd)
{
    return sync_err(v7_dup(oldfd));
}

int chdir(const char *path)
{
    return sync_err(v7_chdir(path));
}

int unlink(const char *pathname)
{
    struct stat st;
    if (pathname == NULL) {
        errno = EFAULT;
        return -1;
    }
    if (stat(pathname, &st) == 0 && S_ISDIR(st.st_mode)) {
        errno = EISDIR;
        return -1;
    }
    return sync_err(v7_unlink(pathname));
}

int execve(const char *pathname, char *const argv[], char *const envp[])
{
    int fd;
    for (fd = 0; fd < REUNIX_FD_MAX; fd++) {
        if (reunix_fd_cloexec[fd]) {
            v7_close(fd);
            reunix_fd_cloexec[fd] = 0;
            reunix_fd_status[fd] = 0;
        }
    }
    return sync_err(v7_execve(pathname, argv, envp));
}

void _exit(int status)
{
    v7_exit(status);
}

void *sbrk(int32_t increment)
{
    return v7_sbrk(increment);
}

pid_t wait(int *wstatus)
{
    return (pid_t)sync_err(v7_wait(wstatus));
}

pid_t waitpid(pid_t pid, int *wstatus, int options)
{
#ifdef REUNIX_SVR4
    /* SVR4.2 has no v7_waitpid syscall; reap via wait(2) like upstream libc. */
    (void)options;
    if (pid <= 0)
        return wait(wstatus);
    for (;;) {
        int st = 0;
        pid_t r = wait(&st);
        if (r < 0)
            return -1;
        if (r == pid) {
            if (wstatus != NULL)
                *wstatus = st;
            return r;
        }
    }
#else
    int st = 0;
    int r = v7_waitpid(pid, wstatus != NULL ? &st : NULL, options);

    if (r < 0)
        return (pid_t)sync_err(r);
    if (r > 0 && wstatus != NULL)
        *wstatus = st;
    return (pid_t)r;
#endif
}

static void copy_stat(struct stat *dst, const struct v7_stat *src)
{
    memset(dst, 0, sizeof(*dst));
    dst->st_dev = (dev_t)src->st_dev;
    dst->st_ino = (ino_t)src->st_ino;
    dst->st_mode = (mode_t)src->st_mode;
    dst->st_nlink = (nlink_t)src->st_nlink;
    dst->st_uid = (uid_t)src->st_uid;
    dst->st_gid = (gid_t)src->st_gid;
    dst->st_rdev = (dev_t)src->st_rdev;
    dst->st_size = (off_t)src->st_size;
    dst->st_atime = (time_t)src->st_atime;
    dst->st_mtime = (time_t)src->st_mtime;
    dst->st_ctime = (time_t)src->st_ctime;
}

int stat(const char *path, struct stat *st)
{
    struct v7_stat vst;
    int r;

    if (st == NULL) {
        errno = EFAULT;
        return -1;
    }
    r = v7_stat(path, &vst);
    if (r < 0) {
        errno = v7_errno;
        return -1;
    }
    copy_stat(st, &vst);
    return 0;
}

int fstat(int fd, struct stat *st)
{
    struct v7_stat vst;
    int r;

    if (st == NULL) {
        errno = EFAULT;
        return -1;
    }
    r = v7_fstat(fd, &vst);
    if (r < 0) {
        errno = v7_errno;
        return -1;
    }
    copy_stat(st, &vst);
    return 0;
}

int chmod(const char *path, mode_t mode)
{
    return sync_err(v7_chmod(path, (int)mode));
}

int fchmod(int fd, mode_t mode)
{
    if (fd < 0 || fd >= REUNIX_FD_MAX || reunix_fd_path[fd][0] == 0) {
        errno = EBADF;
        return -1;
    }
    return sync_err(v7_chmod(reunix_fd_path[fd], (int)mode));
}

int ftruncate(int fd, off_t length)
{
    struct stat st;
    off_t saved;
    char tmpl[] = "/tmp/.ftrXXXXXX";
    int tmp = -1;
    int in;
    int out;
    int created;
    const char *path;
    char buf[512];
    off_t remaining;
    char zero = 0;

    if (length < 0) {
        errno = EINVAL;
        return -1;
    }
    if (fstat(fd, &st) < 0)
        return -1;
    if (length == st.st_size)
        return 0;
    if ((st.st_mode & 0170000) != 0100000) {
        errno = EINVAL;
        return -1;
    }
    saved = lseek(fd, 0, SEEK_CUR);
    if (length > st.st_size) {
        if (v7_lseek(fd, (int32_t)(length - 1), SEEK_SET) != length - 1)
            return -1;
        if (v7_write(fd, &zero, 1) != 1)
            return -1;
        v7_lseek(fd, (int32_t)saved, SEEK_SET);
        return 0;
    }
    if (fd < 0 || fd >= REUNIX_FD_MAX || reunix_fd_path[fd][0] == 0) {
        errno = ENOSYS;
        return -1;
    }
    path = reunix_fd_path[fd];
    in = open(path, O_RDONLY);
    if (in < 0)
        return -1;
    tmp = mkstemp(tmpl);
    if (tmp < 0) {
        close(in);
        return -1;
    }
    remaining = length;
    while (remaining > 0) {
        size_t want = (size_t)(remaining > (off_t)sizeof(buf) ? (off_t)sizeof(buf) : remaining);
        ssize_t n = read(in, buf, want);
        if (n <= 0)
            break;
        if (v7_write(tmp, buf, (size_t)n) != n) {
            close(in);
            close(tmp);
            unlink(tmpl);
            return -1;
        }
        remaining -= n;
    }
    close(in);
    created = v7_creat(path, (int)(st.st_mode & 0777));
    if (created < 0) {
        close(tmp);
        unlink(tmpl);
        errno = v7_errno;
        return -1;
    }
    out = created;
    v7_lseek(tmp, 0, SEEK_SET);
    for (;;) {
        ssize_t n = v7_read(tmp, buf, sizeof(buf));
        if (n <= 0)
            break;
        if (v7_write(out, buf, (size_t)n) != n) {
            close(out);
            close(tmp);
            unlink(tmpl);
            return -1;
        }
    }
    close(out);
    close(tmp);
    unlink(tmpl);
    v7_lseek(fd, (int32_t)saved, SEEK_SET);
    return 0;
}

int ioctl(int fd, unsigned long request, ...)
{
    void *arg = NULL;
    va_list ap;

    va_start(ap, request);
    arg = va_arg(ap, void *);
    va_end(ap);
    return sync_err(v7_ioctl(fd, (int)request, arg));
}

void *mmap(void *addr, size_t len, int prot, int flags, int fd, off_t offset)
{
    struct v7_mmap_req req;
    uint32_t res;

    req.addr = (uint32_t)addr;
    req.len = (uint32_t)len;
    req.prot = (int32_t)prot;
    req.flags = (int32_t)flags;
    req.fd = (int32_t)fd;
    req.offset = (int32_t)offset;
    res = v7_mmap_raw(&req);
    if (res == (uint32_t)-1) {
        errno = v7_errno;
        return MAP_FAILED;
    }
    return (void *)res;
}

int munmap(void *addr, size_t len)
{
    return sync_err(v7_munmap((uint32_t)addr, (uint32_t)len));
}

int mprotect(void *addr, size_t len, int prot)
{
    return sync_err(v7_mprotect((uint32_t)addr, (uint32_t)len, (int32_t)prot));
}


#ifdef REUNIX_SVR4
static void reunix_buf_write(int fd, const char *buf, int len)
{
    int off = 0;

    while (off < len) {
        int n = (int)v7_write(fd, buf + off, (uint32_t)(len - off));
        if (n <= 0)
            break;
        off += n;
    }
}

static int reunix_read_line(int fd, char *line, int maxlen)
{
    int n = 0;

    while (n < maxlen - 1) {
        char c;
        int r = (int)v7_read(fd, &c, 1U);
        if (r <= 0)
            return -1;
        if (c == '\n')
            break;
        line[n++] = c;
    }
    line[n] = '\0';
    return n;
}

static int reunix_parse_pair(char *msg, char **a, char **b)
{
    char *p = msg;

    if (strncmp(p, "OK ", 3) != 0)
        return -1;
    p += 3;
    while (*p == ' ')
        p++;
    *a = p;
    while (*p != '\0' && *p != ' ')
        p++;
    if (*p == '\0')
        return -1;
    *p++ = '\0';
    while (*p == ' ')
        p++;
    *b = p;
    while (*p != '\0' && *p != ' ')
        p++;
    *p = '\0';
    return (**a != '\0' && **b != '\0') ? 0 : -1;
}

static void reunix_broker_handle(char *line, int qwr, int *seq)
{
    char reply[160];
    char c2s[160];
    char s2c[160];
    char msg[512];
    int rf;
    int len;
    int n1;
    int n2;

    if (line[0] != 'R' || line[1] != ' ')
        return;
    strncpy(reply, line + 2, sizeof(reply) - 1U);
    reply[sizeof(reply) - 1U] = '\0';
    n1 = (int)getpid();
    n2 = *seq;
    (*seq)++;
    snprintf(c2s, sizeof(c2s), "/tmp/.ruxc-%d-%d", n1, n2);
    snprintf(s2c, sizeof(s2c), "/tmp/.ruxs-%d-%d", n1, n2);
    (void)v7_unlink(c2s);
    (void)v7_unlink(s2c);
    if (v7_mknod(c2s, V7_S_IFIFO | 0666U, 0) < 0)
        return;
    if (v7_mknod(s2c, V7_S_IFIFO | 0666U, 0) < 0) {
        (void)v7_unlink(c2s);
        return;
    }
    len = snprintf(msg, sizeof(msg), "OK %s %s\n", c2s, s2c);
    rf = v7_open(reply, O_WRONLY);
    if (rf < 0) {
        (void)v7_unlink(c2s);
        (void)v7_unlink(s2c);
        return;
    }
    reunix_buf_write(rf, msg, len);
    (void)v7_close(rf);
    if (v7_write(qwr, msg, (uint32_t)len) != len) {
        (void)v7_unlink(c2s);
        (void)v7_unlink(s2c);
    }
}

static void reunix_broker_loop(const char *listen_path, int qwr, int alive_rd)
{
    char buf[512];
    int blen = 0;
    int seq = 0;
    int lfd = v7_open(listen_path, O_RDWR);

    if (lfd < 0)
        _exit(1);
    for (;;) {
        struct v7_pollfd pf[2];
        int rc;
        int n;

        pf[0].fd = lfd;
        pf[0].events = V7_POLLIN;
        pf[0].revents = 0;
        pf[1].fd = alive_rd;
        pf[1].events = V7_POLLIN;
        pf[1].revents = 0;
        rc = v7_poll(pf, 2U, -1);
        if (rc < 0)
            break;
        if ((pf[1].revents & (V7_POLLIN | V7_POLLHUP | V7_POLLERR)) != 0) {
            char tmp[8];
            if ((int)v7_read(alive_rd, tmp, sizeof(tmp)) <= 0)
                break;
        }
        if ((pf[0].revents & V7_POLLIN) != 0 && blen < (int)sizeof(buf) - 1) {
            n = (int)v7_read(lfd, buf + blen, (uint32_t)(sizeof(buf) - 1U - (uint32_t)blen));
            if (n > 0) {
                char *nl;
                blen += n;
                buf[blen] = '\0';
                while ((nl = strchr(buf, '\n')) != NULL) {
                    int consumed = (int)(nl - buf) + 1;
                    int rest;

                    *nl = '\0';
                    reunix_broker_handle(buf, qwr, &seq);
                    rest = blen - consumed;
                    memmove(buf, nl + 1, (size_t)rest);
                    blen = rest;
                    buf[blen] = '\0';
                }
            }
        }
    }
    (void)v7_close(lfd);
    _exit(0);
}

static int reunix_unix_connect(struct reunix_sock_state *st, const char *path)
{
    char reply[128];
    char msg[256];
    char line[512];
    char *c2s;
    char *s2c;
    static int seq;
    int rfd;
    int lfd;
    int wr;
    int rd;
    int len;
    pid_t pid = getpid();

    snprintf(reply, sizeof(reply), "/tmp/.ruxr-%d-%d", (int)pid, seq++);
    (void)v7_unlink(reply);
    if (v7_mknod(reply, V7_S_IFIFO | 0666U, 0) < 0) {
        errno = EACCES;
        return -1;
    }
    rfd = v7_open(reply, O_RDWR);
    if (rfd < 0) {
        errno = v7_errno;
        (void)v7_unlink(reply);
        return -1;
    }
    lfd = v7_open(path, O_WRONLY);
    if (lfd < 0) {
        errno = ECONNREFUSED;
        (void)v7_close(rfd);
        (void)v7_unlink(reply);
        return -1;
    }
    len = snprintf(msg, sizeof(msg), "R %s\n", reply);
    reunix_buf_write(lfd, msg, len);
    (void)v7_close(lfd);
    if (reunix_read_line(rfd, line, (int)sizeof(line)) < 0) {
        errno = ECONNREFUSED;
        (void)v7_close(rfd);
        (void)v7_unlink(reply);
        return -1;
    }
    (void)v7_close(rfd);
    (void)v7_unlink(reply);
    if (reunix_parse_pair(line, &c2s, &s2c) < 0) {
        errno = ECONNREFUSED;
        return -1;
    }
    wr = v7_open(c2s, O_WRONLY);
    if (wr < 0) {
        errno = ECONNREFUSED;
        return -1;
    }
    rd = v7_open(s2c, O_RDONLY);
    if (rd < 0) {
        errno = ECONNREFUSED;
        (void)v7_close(wr);
        return -1;
    }
    (void)v7_unlink(c2s);
    (void)v7_unlink(s2c);
    st->pair = 1;
    st->connected = 1;
    st->placeholder = 1;
    st->pair_rd = rd;
    st->pair_wr = wr;
    return 0;
}

static int reunix_unix_accept(struct reunix_sock_state *st)
{
    char line[512];
    char *c2s;
    char *s2c;
    int rd;
    int wr;
    struct reunix_sock_state *nst;

    if (st->nonblock) {
        struct pollfd pfd;
        pfd.fd = st->listen_q;
        pfd.events = POLLIN;
        pfd.revents = 0;
        if (poll(&pfd, 1, 0) <= 0) {
            errno = EAGAIN;
            return -1;
        }
    }
    if (reunix_read_line(st->listen_q, line, (int)sizeof(line)) < 0) {
        errno = EINVAL;
        return -1;
    }
    if (reunix_parse_pair(line, &c2s, &s2c) < 0) {
        errno = EINVAL;
        return -1;
    }
    rd = v7_open(c2s, O_RDONLY);
    if (rd < 0) {
        errno = EINVAL;
        return -1;
    }
    wr = v7_open(s2c, O_WRONLY);
    if (wr < 0) {
        errno = EINVAL;
        (void)v7_close(rd);
        return -1;
    }
    (void)v7_unlink(c2s);
    (void)v7_unlink(s2c);
    reunix_sock_reset(rd);
    nst = reunix_sock_state(rd);
    if (nst == NULL) {
        (void)v7_close(rd);
        (void)v7_close(wr);
        errno = EMFILE;
        return -1;
    }
    nst->family = AF_UNIX;
    nst->connected = 1;
    nst->placeholder = 0;
    nst->pair = 1;
    nst->pair_rd = rd;
    nst->pair_wr = wr;
    return rd;
}
#endif

static void init_sock_req(struct v7_sock_req *req, int32_t op)
{
    memset(req, 0, sizeof(*req));
    req->op = op;
}

static int copy_sockaddr_path(struct v7_sock_req *req, const struct sockaddr *addr,
                              socklen_t addrlen)
{
    if (addr == NULL || addrlen < sizeof(sa_family_t))
        return 0;
    if (addr->sa_family == AF_INET) {
        const struct sockaddr_in *in;
        uint32_t ip_h;
        uint16_t port_h;
        if (addrlen < sizeof(struct sockaddr_in)) {
            errno = EINVAL;
            return -1;
        }
        in = (const struct sockaddr_in *)addr;
        ip_h = ntohl(in->sin_addr.s_addr);
        port_h = ntohs(in->sin_port);
        if (ip_h == INADDR_ANY || (ip_h >> 24) == 127) {
            snprintf(req->path, sizeof(req->path), "inet:%u",
                     (unsigned int)port_h);
        } else {
            snprintf(req->path, sizeof(req->path), "net:%u.%u.%u.%u:%u",
                     (unsigned int)((ip_h >> 24) & 0xff),
                     (unsigned int)((ip_h >> 16) & 0xff),
                     (unsigned int)((ip_h >> 8) & 0xff),
                     (unsigned int)(ip_h & 0xff),
                     (unsigned int)port_h);
        }
        return 0;
    }
    if (addr->sa_family == AF_UNIX && addrlen > sizeof(sa_family_t)) {
        const struct sockaddr_un *un = (const struct sockaddr_un *)addr;
        size_t max_copy = addrlen - sizeof(sa_family_t);
        size_t i;
        if (max_copy > sizeof(un->sun_path))
            max_copy = sizeof(un->sun_path);
        if (max_copy > 0 && un->sun_path[0] == '\0') {
            unsigned int h = 5381U;
            for (i = 1; i < max_copy; i++)
                h = ((h << 5) + h) ^ (unsigned char)un->sun_path[i];
            snprintf(req->path, sizeof(req->path), "/tmp/.ruxabs-%08x", h);
            return 0;
        }
        if (max_copy > sizeof(req->path) - 1U)
            max_copy = sizeof(req->path) - 1U;
        for (i = 0; i < max_copy && un->sun_path[i] != '\0'; i++)
            req->path[i] = un->sun_path[i];
        req->path[i] = '\0';
        return 0;
    }
    errno = EAFNOSUPPORT;
    return -1;
}

in_addr_t inet_addr(const char *cp)
{
    uint32_t octets[4];
    int idx = 0;
    uint32_t val = 0;
    int has_digit = 0;
    if (cp == NULL)
        return (in_addr_t)-1;
    while (*cp) {
        if (*cp >= '0' && *cp <= '9') {
            val = val * 10U + (uint32_t)(*cp - '0');
            if (val > 255U)
                return (in_addr_t)-1;
            has_digit = 1;
        } else if (*cp == '.') {
            if (!has_digit || idx >= 3)
                return (in_addr_t)-1;
            octets[idx++] = val;
            val = 0;
            has_digit = 0;
        } else {
            return (in_addr_t)-1;
        }
        cp++;
    }
    if (!has_digit || idx != 3)
        return (in_addr_t)-1;
    octets[3] = val;
    return htonl((octets[0] << 24) | (octets[1] << 16) | (octets[2] << 8) | octets[3]);
}

int socket(int domain, int type, int protocol)
{
    struct v7_sock_req req;
    int fd;
#ifdef SOCK_CLOEXEC
    int cloexec = (type & SOCK_CLOEXEC) != 0;
    type &= ~SOCK_CLOEXEC;
#else
    int cloexec = 0;
#endif
#ifdef SOCK_NONBLOCK
    type &= ~SOCK_NONBLOCK;
#endif

#ifdef REUNIX_SVR4
    if (domain == AF_UNIX && type == SOCK_STREAM) {
        int pp[2];

        if (v7_pipe(pp) < 0) {
            errno = v7_errno;
            return -1;
        }
        (void)v7_close(pp[1]);
        fd = pp[0];
        reunix_sock_reset(fd);
        if (fd >= 0 && fd < REUNIX_SOCK_FD_MAX) {
            struct reunix_sock_state *ust = reunix_sock_state(fd);
            if (ust != NULL) {
                ust->family = AF_UNIX;
                ust->placeholder = 1;
            }
        }
        if (cloexec && fd >= 0 && fd < REUNIX_FD_MAX)
            reunix_fd_cloexec[fd] = 1;
        return fd;
    }
#endif
    init_sock_req(&req, V7_SOCKOP_SOCKET);
    req.a0 = domain;
    req.a1 = type;
    req.a2 = protocol;
    fd = sync_err(v7_socketcall(&req));
    if (fd >= 0) {
        struct reunix_sock_state *st;
        reunix_sock_reset(fd);
        st = reunix_sock_state(fd);
        if (st != NULL)
            st->family = domain;
        if (cloexec && fd < REUNIX_FD_MAX)
            reunix_fd_cloexec[fd] = 1;
    }
    return fd;
}

int socketpair(int domain, int type, int protocol, int sv[2])
{
    struct v7_sock_req req;
    int32_t fds[2] = { -1, -1 };
    int r;
#ifdef SOCK_CLOEXEC
    int cloexec = (type & SOCK_CLOEXEC) != 0;
    type &= ~SOCK_CLOEXEC;
#else
    int cloexec = 0;
#endif
#ifdef SOCK_NONBLOCK
    type &= ~SOCK_NONBLOCK;
#endif

#ifdef REUNIX_SVR4
    if (domain == AF_UNIX && type == SOCK_STREAM) {
        int p1[2], p2[2];
        if (pipe(p1) < 0)
            return -1;
        if (pipe(p2) < 0) {
            v7_close(p1[0]);
            v7_close(p1[1]);
            return -1;
        }
        sv[0] = p1[0];
        sv[1] = p2[0];
        {
            struct reunix_sock_state *st;
            reunix_sock_reset(sv[0]);
            st = reunix_sock_state(sv[0]);
            st->family = domain;
            st->connected = 1;
            st->pair = 1;
            st->pair_rd = p1[0];
            st->pair_wr = p2[1];
            reunix_sock_reset(sv[1]);
            st = reunix_sock_state(sv[1]);
            st->family = domain;
            st->connected = 1;
            st->pair = 1;
            st->pair_rd = p2[0];
            st->pair_wr = p1[1];
        }
        if (p1[1] < REUNIX_FD_MAX)
            reunix_fd_cloexec[p1[1]] = (unsigned char)(cloexec ? 1 : 0);
        if (p2[1] < REUNIX_FD_MAX)
            reunix_fd_cloexec[p2[1]] = (unsigned char)(cloexec ? 1 : 0);
        if (cloexec) {
            if (sv[0] < REUNIX_FD_MAX)
                reunix_fd_cloexec[sv[0]] = 1;
            if (sv[1] < REUNIX_FD_MAX)
                reunix_fd_cloexec[sv[1]] = 1;
        }
        return 0;
    }
#endif
    init_sock_req(&req, V7_SOCKOP_SOCKETPAIR);
    req.a0 = domain;
    req.a1 = type;
    req.a2 = protocol;
    req.out_fds = fds;
    r = sync_err(v7_socketcall(&req));
    if (r == 0 && sv != NULL) {
        int k;
        sv[0] = fds[0];
        sv[1] = fds[1];
        for (k = 0; k < 2; k++) {
            struct reunix_sock_state *st;
            if (cloexec && fds[k] >= 0 && fds[k] < REUNIX_FD_MAX)
                reunix_fd_cloexec[fds[k]] = 1;
            reunix_sock_reset(fds[k]);
            st = reunix_sock_state(fds[k]);
            if (st != NULL) {
                st->family = domain;
                st->connected = 1;
            }
        }
    }
    return r;
}

int bind(int sockfd, const struct sockaddr *addr, socklen_t addrlen)
{
    struct v7_sock_req req;
    init_sock_req(&req, V7_SOCKOP_BIND);
    req.a0 = sockfd;
    if (copy_sockaddr_path(&req, addr, addrlen) < 0)
        return -1;
#ifdef REUNIX_SVR4
    {
        struct reunix_sock_state *st = reunix_sock_state(sockfd);

        if (st != NULL && st->inited && st->family == AF_UNIX && !st->pair) {
            struct v7_stat vst;

            if (req.path[0] == '\0') {
                errno = EINVAL;
                return -1;
            }
            if (strlen(req.path) >= sizeof(st->unix_path)) {
                errno = ENAMETOOLONG;
                return -1;
            }
            if (v7_stat(req.path, &vst) == 0) {
                errno = EADDRINUSE;
                return -1;
            }
            if (v7_mknod(req.path, V7_S_IFIFO | 0666U, 0) < 0) {
                errno = EACCES;
                return -1;
            }
            strcpy(st->unix_path, req.path);
            return 0;
        }
    }
#endif
    {
        int r = sync_err(v7_socketcall(&req));
        if (r < 0 && (errno == EEXIST || errno == EBUSY))
            errno = EADDRINUSE;
        return r;
    }
}

int listen(int sockfd, int backlog)
{
    struct v7_sock_req req;
#ifdef REUNIX_SVR4
    {
        struct reunix_sock_state *st = reunix_sock_state(sockfd);

        if (st != NULL && st->inited && st->family == AF_UNIX &&
            st->unix_path[0] != '\0') {
            int q[2];
            int alive[2];
            pid_t pid;

            if (pipe(q) < 0)
                return -1;
            if (pipe(alive) < 0) {
                (void)v7_close(q[0]);
                (void)v7_close(q[1]);
                return -1;
            }
            pid = fork();
            if (pid < 0) {
                (void)v7_close(q[0]);
                (void)v7_close(q[1]);
                (void)v7_close(alive[0]);
                (void)v7_close(alive[1]);
                return -1;
            }
            if (pid == 0) {
                (void)v7_close(q[0]);
                (void)v7_close(alive[1]);
                reunix_broker_loop(st->unix_path, q[1], alive[0]);
                _exit(0);
            }
            (void)v7_close(q[1]);
            (void)v7_close(alive[0]);
            st->unix_listen = 1;
            st->listen_q = q[0];
            st->alive_wr = alive[1];
            (void)backlog;
            return 0;
        }
    }
#endif
    init_sock_req(&req, V7_SOCKOP_LISTEN);
    req.a0 = sockfd;
    req.a1 = backlog;
    return sync_err(v7_socketcall(&req));
}

int accept(int sockfd, struct sockaddr *addr, socklen_t *addrlen)
{
    struct v7_sock_req req;
    int fd;

    (void)addr;
    (void)addrlen;
#ifdef REUNIX_SVR4
    {
        struct reunix_sock_state *st = reunix_sock_state(sockfd);

        if (st != NULL && st->inited && st->unix_listen)
            return reunix_unix_accept(st);
    }
#endif
    if (reunix_sock_precheck(sockfd, POLLIN) < 0)
        return -1;
    init_sock_req(&req, V7_SOCKOP_ACCEPT);
    req.a0 = sockfd;
    fd = sync_err(v7_socketcall(&req));
    if (fd >= 0) {
        struct reunix_sock_state *st;
        struct reunix_sock_state *src = reunix_sock_state(sockfd);
        reunix_sock_reset(fd);
        st = reunix_sock_state(fd);
        if (st != NULL) {
            st->family = (src != NULL && src->family != 0) ? src->family : AF_UNIX;
            st->connected = 1;
        }
    }
    return fd;
}

int connect(int sockfd, const struct sockaddr *addr, socklen_t addrlen)
{
    struct v7_sock_req req;
    struct reunix_sock_state *st = reunix_sock_state(sockfd);

#ifdef REUNIX_SVR4
    if (st != NULL && st->inited && st->family == AF_UNIX && !st->pair &&
        !st->unix_listen) {
        if (copy_sockaddr_path(&req, addr, addrlen) < 0)
            return -1;
        return reunix_unix_connect(st, req.path);
    }
#endif
    if (st != NULL && st->nonblock) {
        struct v7_sock_req nb;

        init_sock_req(&nb, V7_SOCKOP_NONBLOCK);
        nb.a0 = sockfd;
        nb.a1 = 1;
        if (sync_err(v7_socketcall(&nb)) < 0)
            return -1;
    }
    init_sock_req(&req, V7_SOCKOP_CONNECT);
    req.a0 = sockfd;
    if (copy_sockaddr_path(&req, addr, addrlen) < 0)
        return -1;
    {
        int r = sync_err(v7_socketcall(&req));
        if (r < 0 && (errno == EEXIST || errno == EBUSY))
            errno = EADDRINUSE;
        if (r == 0 && st != NULL)
            st->connected = 1;
        return r;
    }
}

ssize_t send(int sockfd, const void *buf, size_t len, int flags)
{
    struct v7_sock_req req;

    if (reunix_sock_sendprecheck(sockfd) < 0)
        return -1;
    if (reunix_pair_state(sockfd) != NULL) {
        (void)flags;
        return write(sockfd, buf, len);
    }
    init_sock_req(&req, V7_SOCKOP_SEND);
    req.a0 = sockfd;
    req.a1 = (int32_t)len;
    req.a2 = flags;
    req.buf = (void *)buf;
    return (ssize_t)sync_err(v7_socketcall(&req));
}

ssize_t recv(int sockfd, void *buf, size_t len, int flags)
{
    struct v7_sock_req req;

    if (reunix_sock_precheck(sockfd, POLLIN) < 0)
        return -1;
    if (reunix_pair_state(sockfd) != NULL) {
        (void)flags;
        return read(sockfd, buf, len);
    }
    init_sock_req(&req, V7_SOCKOP_RECV);
    req.a0 = sockfd;
    req.a1 = (int32_t)len;
    req.a2 = flags;
    req.buf = buf;
    return (ssize_t)sync_err(v7_socketcall(&req));
}

ssize_t sendto(int sockfd, const void *buf, size_t len, int flags,
               const struct sockaddr *dest_addr, socklen_t addrlen)
{
    struct v7_sock_req req;

    if (reunix_sock_sendprecheck(sockfd) < 0)
        return -1;
    init_sock_req(&req, V7_SOCKOP_SENDTO);
    req.a0 = sockfd;
    req.a1 = (int32_t)len;
    req.a2 = flags;
    req.buf = (void *)buf;
    if (copy_sockaddr_path(&req, dest_addr, addrlen) < 0)
        return -1;
    return (ssize_t)sync_err(v7_socketcall(&req));
}

ssize_t recvfrom(int sockfd, void *buf, size_t len, int flags,
                 struct sockaddr *src_addr, socklen_t *addrlen)
{
    struct v7_sock_req req;
    int r;

    if (reunix_sock_precheck(sockfd, POLLIN) < 0)
        return -1;
    init_sock_req(&req, V7_SOCKOP_RECVFROM);
    req.a0 = sockfd;
    req.a1 = (int32_t)len;
    req.a2 = flags;
    req.buf = buf;
    r = sync_err(v7_socketcall(&req));
    if (r >= 0 && src_addr != NULL && addrlen != NULL &&
        *addrlen >= sizeof(sa_family_t)) {
        if ((strncmp(req.path, "inet:", 5) == 0 ||
             strncmp(req.path, "net:", 4) == 0) &&
            *addrlen >= sizeof(struct sockaddr_in)) {
            struct sockaddr_in *in = (struct sockaddr_in *)src_addr;
            memset(in, 0, sizeof(*in));
            in->sin_family = AF_INET;
            if (strncmp(req.path, "net:", 4) == 0) {
                unsigned int parts[5] = { 0, 0, 0, 0, 0 };
                const char *p = req.path + 4;
                int idx = 0;
                int digits = 0;

                while (*p && idx < 5) {
                    if (*p >= '0' && *p <= '9') {
                        parts[idx] = parts[idx] * 10U + (unsigned int)(*p - '0');
                        digits = 1;
                    } else if (*p == '.' || *p == ':') {
                        if (!digits)
                            break;
                        idx++;
                        digits = 0;
                    } else {
                        break;
                    }
                    p++;
                }
                if (idx == 4 && digits) {
                    in->sin_addr.s_addr = htonl((parts[0] << 24) |
                        (parts[1] << 16) | (parts[2] << 8) | parts[3]);
                    in->sin_port = htons((uint16_t)parts[4]);
                } else {
                    in->sin_addr.s_addr = htonl(INADDR_LOOPBACK);
                }
            } else {
                in->sin_port = htons((uint16_t)atoi(req.path + 5));
                in->sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            }
            *addrlen = sizeof(struct sockaddr_in);
        } else {
            struct sockaddr_un *un = (struct sockaddr_un *)src_addr;
            size_t i;
            un->sun_family = AF_UNIX;
            for (i = 0; i < sizeof(req.path) && i + sizeof(sa_family_t) < *addrlen; i++) {
                un->sun_path[i] = req.path[i];
                if (req.path[i] == '\0')
                    break;
            }
            *addrlen = (socklen_t)(sizeof(sa_family_t) + i + 1U);
        }
    }
    return (ssize_t)r;
}

int setsockopt(int sockfd, int level, int optname, const void *optval, socklen_t optlen)
{
    struct reunix_sock_state *st = reunix_sock_state(sockfd);

    if (level != SOL_SOCKET) {
        errno = ENOPROTOOPT;
        return -1;
    }
    if (optname == SO_RCVTIMEO || optname == SO_SNDTIMEO) {
        const struct timeval *tv = (const struct timeval *)optval;
        int ms;

        if (st == NULL || tv == NULL ||
            optlen < (socklen_t)sizeof(*tv)) {
            errno = EINVAL;
            return -1;
        }
        if (!st->inited)
            reunix_sock_reset(sockfd);
        ms = (int)(tv->tv_sec * 1000 + tv->tv_usec / 1000);
        if (ms <= 0 && (tv->tv_sec > 0 || tv->tv_usec > 0))
            ms = 1;
        if (ms <= 0)
            ms = -1;
        if (optname == SO_RCVTIMEO) {
            st->rcvtimeo_ms = ms;
        } else {
            struct v7_sock_req treq;

            st->sndtimeo_ms = ms;
            init_sock_req(&treq, V7_SOCKOP_SNDTIMEO);
            treq.a0 = sockfd;
            treq.a1 = ms;
            (void)v7_socketcall(&treq);
        }
        return 0;
    }
    switch (optname) {
    case SO_REUSEADDR:
    case SO_BROADCAST:
    case SO_KEEPALIVE:
    case SO_SNDBUF:
    case SO_RCVBUF:
    case SO_REUSEPORT:
    case SO_LINGER:
        return 0;
    default:
        errno = ENOPROTOOPT;
        return -1;
    }
}

int shutdown(int sockfd, int how)
{
    struct v7_sock_req req;
    struct reunix_sock_state *pst = reunix_pair_state(sockfd);

    if (pst != NULL) {
        if (how == SHUT_RD || how == SHUT_RDWR) {
            if (pst->pair_rd >= 0)
                (void)v7_close(pst->pair_rd);
            pst->pair_rd = -1;
        }
        if (how == SHUT_WR || how == SHUT_RDWR) {
            if (pst->pair_wr >= 0)
                (void)v7_close(pst->pair_wr);
            pst->pair_wr = -1;
        }
        return 0;
    }
    init_sock_req(&req, V7_SOCKOP_SHUTDOWN);
    req.a0 = sockfd;
    req.a1 = how;
    return sync_err(v7_socketcall(&req));
}

int getsockopt(int sockfd, int level, int optname, void *optval, socklen_t *optlen)
{
    struct v7_sock_req req;
    struct v7_ucred vcred;
    int r;

    if (reunix_pair_state(sockfd) != NULL && level == SOL_SOCKET &&
        optname == SO_PEERCRED && optval != NULL && optlen != NULL &&
        *optlen >= sizeof(struct ucred)) {
        struct ucred *uc = (struct ucred *)optval;
        uc->pid = getpid();
        uc->uid = getuid();
        uc->gid = getgid();
        *optlen = sizeof(struct ucred);
        return 0;
    }
    if (level != SOL_SOCKET || optname != SO_PEERCRED ||
        optval == NULL || optlen == NULL || *optlen < sizeof(struct ucred)) {
        errno = EINVAL;
        return -1;
    }
    init_sock_req(&req, V7_SOCKOP_GETPEERCRED);
    req.a0 = sockfd;
    req.buf = &vcred;
    r = sync_err(v7_socketcall(&req));
    if (r == 0) {
        struct ucred *uc = (struct ucred *)optval;
        uc->pid = vcred.pid;
        uc->uid = vcred.uid;
        uc->gid = vcred.gid;
        *optlen = sizeof(struct ucred);
    }
    return r;
}

int poll(struct pollfd *fds, nfds_t nfds, int timeout_ms)
{
    struct v7_pollfd kfds[64];
    short map_orig[64];
    unsigned char map_kind[64];
    nfds_t i;
    int nk = 0;
    int r;

    if (nfds > 32U) {
        errno = EINVAL;
        return -1;
    }
    for (i = 0; i < nfds; i++) {
        struct reunix_sock_state *pst = reunix_pair_state(fds[i].fd);
        fds[i].revents = 0;
#ifdef REUNIX_SVR4
        {
            struct reunix_sock_state *lst = reunix_sock_state(fds[i].fd);

            if (lst != NULL && lst->inited && lst->unix_listen &&
                lst->listen_q >= 0) {
                kfds[nk].fd = (int32_t)lst->listen_q;
                kfds[nk].events = (int16_t)(fds[i].events & POLLIN);
                kfds[nk].revents = 0;
                map_orig[nk] = (short)i;
                map_kind[nk] = 1;
                nk++;
                continue;
            }
        }
#endif
        if (pst != NULL) {
            short ev = fds[i].events;
            if ((ev & POLLIN) != 0 || (ev & POLLOUT) == 0) {
                kfds[nk].fd = (int32_t)pst->pair_rd;
                kfds[nk].events = (int16_t)POLLIN;
                kfds[nk].revents = 0;
                map_orig[nk] = (short)i;
                map_kind[nk] = 1;
                nk++;
            }
            if ((ev & POLLOUT) != 0) {
                kfds[nk].fd = (int32_t)pst->pair_wr;
                kfds[nk].events = (int16_t)(ev & POLLOUT);
                kfds[nk].revents = 0;
                map_orig[nk] = (short)i;
                map_kind[nk] = 2;
                nk++;
            }
        } else {
            kfds[nk].fd = (int32_t)fds[i].fd;
            kfds[nk].events = (int16_t)fds[i].events;
            kfds[nk].revents = 0;
            map_orig[nk] = (short)i;
            map_kind[nk] = 0;
            nk++;
        }
    }
#ifdef REUNIX_SVR4
    /*
     * SVR4.2 threads are cooperative user-space threads.  A blocking poll()
     * in one thread would stall every other thread in the process, so polling
     * threads sleep in short kernel slices and yield between slices.
     */
    if (v7_thread_multi() && timeout_ms != 0) {
        long long deadline = 0;

        if (timeout_ms > 0)
            deadline = reunix_poll_now_ms() + (long long)timeout_ms;
        for (;;) {
            int slice = 5;

            if (timeout_ms > 0) {
                long long left = deadline - reunix_poll_now_ms();

                if (left <= 0) {
                    r = 0;
                    break;
                }
                if (left < (long long)slice)
                    slice = (int)left;
            }
            r = sync_err(v7_poll(kfds, (uint32_t)nk, slice));
            if (r > 0 || (r < 0 && errno != EINTR))
                break;
            r = 0;
            v7_thread_yield();
            if (timeout_ms > 0 && reunix_poll_now_ms() >= deadline) {
                r = 0;
                break;
            }
        }
    } else
#endif
    {
        r = sync_err(v7_poll(kfds, (uint32_t)nk, (int32_t)timeout_ms));
    }    if (r >= 0) {
        int k;
        for (k = 0; k < nk; k++) {
            int idx = map_orig[k];
            short rev = (short)kfds[k].revents;
            if (map_kind[k] == 0) {
                fds[idx].revents = rev;
            } else if (map_kind[k] == 1) {
                fds[idx].revents |= (short)(rev & (POLLIN | POLLHUP | POLLERR | POLLNVAL));
            } else {
                fds[idx].revents |= (short)(rev & (POLLOUT | POLLHUP | POLLERR | POLLNVAL));
            }
        }
    }
    return r;
}

static const char *last_dl_err = NULL;

void *dlopen(const char *filename, int flags)
{
    void *h;
    (void)flags;
    h = v7_dlopen(filename);
    last_dl_err = (h == NULL) ? "dlopen failed" : NULL;
    return h;
}

void *dlsym(void *handle, const char *symbol)
{
    void *sym = v7_dlsym(handle, symbol);
    last_dl_err = (sym == NULL) ? "symbol not found" : NULL;
    return sym;
}

int dlclose(void *handle)
{
    int r = v7_dlclose(handle);
    last_dl_err = (r != 0) ? "dlclose failed" : NULL;
    return r;
}

char *dlerror(void)
{
    const char *msg = last_dl_err;
    last_dl_err = NULL;
    return (char *)msg;
}

int pthread_mutex_init(pthread_mutex_t *mutex, const pthread_mutexattr_t *attr)
{
    if (mutex == NULL)
        return EINVAL;
    v7_mutex_init((v7_mutex_t *)mutex);
    mutex->type = attr != NULL ? (uint32_t)attr->flags : 0U;
    mutex->owner = 0U;
    mutex->depth = 0U;
    return 0;
}

int pthread_mutex_destroy(pthread_mutex_t *mutex)
{
    (void)mutex;
    return 0;
}

int pthread_mutex_lock(pthread_mutex_t *mutex)
{
    if (mutex == NULL)
        return EINVAL;
    if (mutex->type == 1U) {
        uint32_t self = v7_thread_self();
        if (mutex->owner == self) {
            mutex->depth++;
            return 0;
        }
        v7_mutex_lock((v7_mutex_t *)mutex);
        mutex->owner = self;
        mutex->depth = 1U;
        return 0;
    }
    v7_mutex_lock((v7_mutex_t *)mutex);
    return 0;
}

int pthread_mutex_unlock(pthread_mutex_t *mutex)
{
    if (mutex == NULL)
        return EINVAL;
    if (mutex->type == 1U) {
        if (mutex->depth > 1U) {
            mutex->depth--;
            return 0;
        }
        mutex->depth = 0U;
        mutex->owner = 0U;
        v7_mutex_unlock((v7_mutex_t *)mutex);
        return 0;
    }
    v7_mutex_unlock((v7_mutex_t *)mutex);
    return 0;
}

int pthread_cond_init(pthread_cond_t *cond, const pthread_condattr_t *attr)
{
    (void)attr;
    if (cond == NULL)
        return EINVAL;
    v7_cond_init((v7_cond_t *)cond);
    return 0;
}

int pthread_cond_destroy(pthread_cond_t *cond)
{
    (void)cond;
    return 0;
}

int pthread_cond_wait(pthread_cond_t *cond, pthread_mutex_t *mutex)
{
    if (cond == NULL || mutex == NULL)
        return EINVAL;
    v7_cond_wait((v7_cond_t *)cond, (v7_mutex_t *)mutex);
    return 0;
}

int pthread_cond_signal(pthread_cond_t *cond)
{
    if (cond == NULL)
        return EINVAL;
    v7_cond_signal((v7_cond_t *)cond);
    return 0;
}

int pthread_cond_broadcast(pthread_cond_t *cond)
{
    if (cond == NULL)
        return EINVAL;
    v7_cond_broadcast((v7_cond_t *)cond);
    return 0;
}

int pthread_key_create(pthread_key_t *key, void (*destructor)(void *))
{
    int slot;

    if (key == NULL)
        return EINVAL;
    slot = v7_tls_create_key_dtor(destructor);
    if (slot < 0)
        return EAGAIN;
    *key = (pthread_key_t)slot;
    return 0;
}

int pthread_setspecific(pthread_key_t key, const void *value)
{
    return (v7_tls_set(key, (void *)value) == 0) ? 0 : EINVAL;
}

void *pthread_getspecific(pthread_key_t key)
{
    return v7_tls_get(key);
}

int killpg(pid_t pgrp, int sig)
{
    if (pgrp <= 0) {
        errno = EINVAL;
        return -1;
    }
    return kill(-pgrp, sig);
}

int kill(pid_t pid, int sig)
{
    return sync_err(v7_kill((int)pid, sig));
}

time_t time(time_t *tloc)
{
    int32_t t = v7_time(NULL);
    if (tloc != NULL)
        *tloc = (time_t)t;
    return (time_t)t;
}

int mkdir(const char *path, mode_t mode)
{
    char parent[256];
    char dotpath[300];
    char dotdot[300];
    size_t len;
    int slash;

    if (path == NULL || path[0] == '\0') {
        errno = ENOENT;
        return -1;
    }
    if (v7_mknod(path, (int)(V7_S_IFDIR | (mode & 07777U)), 0) < 0)
        return sync_err(-1);
    len = strlen(path);
    while (len > 1 && path[len - 1] == '/')
        len--;
    slash = (int)len - 1;
    while (slash >= 0 && path[slash] != '/')
        slash--;
    if (slash < 0) {
        strcpy(parent, ".");
    } else if (slash == 0) {
        strcpy(parent, "/");
    } else {
        size_t i;
        for (i = 0; i < (size_t)slash && i < sizeof(parent) - 1U; i++)
            parent[i] = path[i];
        parent[i] = '\0';
    }
    snprintf(dotpath, sizeof(dotpath), "%s/.", path);
    if (v7_link(path, dotpath) < 0) {
        v7_unlink(path);
        return sync_err(-1);
    }
    snprintf(dotdot, sizeof(dotdot), "%s/..", path);
    if (v7_link(parent, dotdot) < 0) {
        v7_unlink(dotpath);
        v7_unlink(path);
        return sync_err(-1);
    }
    v7_chown(path, (int)v7_getuid(), (int)v7_getgid());
    return 0;
}

int rmdir(const char *path)
{
    struct stat st;
    if (path == NULL) {
        errno = EFAULT;
        return -1;
    }
    if (lstat(path, &st) < 0)
        return -1;
    if (!S_ISDIR(st.st_mode)) {
        errno = ENOTDIR;
        return -1;
    }
    return sync_err(v7_unlink(path));
}

int link(const char *oldpath, const char *newpath)
{
    return sync_err(v7_link(oldpath, newpath));
}

int symlink(const char *target, const char *linkpath)
{
    return sync_err(v7_symlink(target, linkpath));
}

ssize_t readlink(const char *pathname, char *buf, size_t bufsiz)
{
    int r;

    if (buf == NULL || bufsiz == 0) {
        errno = EINVAL;
        return -1;
    }
    r = v7_readlink(pathname, buf, (int)bufsiz);
    if (r < 0)
        return (ssize_t)sync_err(r);
    return (ssize_t)r;
}

int lstat(const char *path, struct stat *st)
{
    struct v7_stat vst;
    int r;

    if (st == NULL) {
        errno = EFAULT;
        return -1;
    }
    r = v7_lstat(path, &vst);
    if (r < 0) {
        errno = v7_errno;
        return -1;
    }
    copy_stat(st, &vst);
    return 0;
}

int mkfifo(const char *path, mode_t mode)
{
    return sync_err(v7_mknod(path, (int)(V7_S_IFIFO | (mode & 07777U)), 0));
}

char *getcwd(char *buf, size_t size)
{
    static char fallback[256];
    char base[384];
    char result[384];
    char parent[400];
    char child[448];
    struct v7_stat cur, up;
    size_t rlen = 0;
    int depth = 0;

    if (buf == NULL || size == 0) {
        buf = fallback;
        size = sizeof(fallback);
    }
    strcpy(base, ".");
    if (v7_stat(base, &cur) < 0) {
        errno = v7_errno;
        return NULL;
    }
    result[0] = '\0';
    for (;;) {
        char found[15];
        DIR *d;
        struct dirent *de;

        if (++depth > 64) {
            errno = ELOOP;
            return NULL;
        }
        snprintf(parent, sizeof(parent), "%s/..", base);
        if (v7_stat(parent, &up) < 0) {
            errno = v7_errno;
            return NULL;
        }
        if (up.st_dev == cur.st_dev && up.st_ino == cur.st_ino)
            break;
        found[0] = '\0';
        d = opendir(parent);
        if (d == NULL) {
            errno = v7_errno;
            return NULL;
        }
        while ((de = readdir(d)) != NULL) {
            struct v7_stat probe;
            if (strcmp(de->d_name, ".") == 0 ||
                strcmp(de->d_name, "..") == 0)
                continue;
            snprintf(child, sizeof(child), "%s/%s", parent, de->d_name);
            if (v7_stat(child, &probe) == 0 &&
                probe.st_ino == cur.st_ino &&
                probe.st_dev == cur.st_dev) {
                strncpy(found, de->d_name, sizeof(found) - 1);
                found[sizeof(found) - 1] = '\0';
                break;
            }
        }
        closedir(d);
        if (found[0] == '\0') {
            errno = ENOENT;
            return NULL;
        }
        if (rlen + strlen(found) + 2 >= sizeof(result)) {
            errno = ERANGE;
            return NULL;
        }
        memmove(result + strlen(found) + 1, result, rlen + 1);
        result[0] = '/';
        memcpy(result + 1, found, strlen(found));
        rlen += strlen(found) + 1;
        strcpy(base, parent);
        cur = up;
    }
    if (rlen == 0) {
        if (size < 2) {
            errno = ERANGE;
            return NULL;
        }
        buf[0] = '/';
        buf[1] = '\0';
        return buf;
    }
    if (rlen + 1 > size) {
        errno = ERANGE;
        return NULL;
    }
    memcpy(buf, result, rlen + 1);
    return buf;
}

int access(const char *pathname, int mode)
{
    struct stat st;

    if (stat(pathname, &st) < 0)
        return -1;
    if (mode == F_OK)
        return 0;
    if ((mode & R_OK) != 0 && (st.st_mode & 0444) == 0)
        return -1;
    if ((mode & W_OK) != 0 && (st.st_mode & 0222) == 0)
        return -1;
    if ((mode & X_OK) != 0 && (st.st_mode & 0111) == 0)
        return -1;
    return 0;
}

int dup2(int oldfd, int newfd)
{
    int r;
    if (newfd < 0) {
        errno = EBADF;
        return -1;
    }
    if (oldfd == newfd)
        return newfd;
    r = sync_err(v7_dup2(oldfd, newfd));
    if (r >= 0 && newfd < REUNIX_FD_MAX && oldfd >= 0 && oldfd < REUNIX_FD_MAX) {
        reunix_fd_status[newfd] = reunix_fd_status[oldfd];
        reunix_fd_cloexec[newfd] = 0;
    }
    return r;
}

int rename(const char *oldpath, const char *newpath)
{
    struct stat st;
    if (oldpath == NULL || newpath == NULL) {
        errno = EFAULT;
        return -1;
    }
    if (lstat(oldpath, &st) < 0)
        return -1;
    if (lstat(newpath, &st) == 0) {
        if (stat(newpath, &st) == 0 && S_ISDIR(st.st_mode)) {
            errno = EISDIR;
            return -1;
        }
        if (v7_unlink(newpath) < 0)
            return sync_err(-1);
    }
    if (v7_link(oldpath, newpath) < 0)
        return sync_err(-1);
    if (v7_unlink(oldpath) < 0)
        return sync_err(-1);
    return 0;
}

/* ---- directory stream (V7 16-byte entries or SVR4 getdents) ---- */

struct __trueunix_dir {
    int fd;
    struct dirent entry;
#ifdef REUNIX_SVR4
    unsigned char buf[4096];
    int buflen;
    int bufpos;
#endif
};

DIR *opendir(const char *name)
{
    int fd;
    DIR *d;

    fd = v7_open(name, O_RDONLY);
    if (fd < 0)
        return NULL;
    d = (DIR *)calloc(1, sizeof(DIR));
    if (d == NULL) {
        v7_close(fd);
        return NULL;
    }
    d->fd = fd;
    return d;
}

struct dirent *readdir(DIR *dirp)
{
    struct v7_direct raw;
    int n;

    if (dirp == NULL)
        return NULL;
#ifdef REUNIX_SVR4
    for (;;) {
        if (dirp->bufpos < dirp->buflen) {
            unsigned char *p = dirp->buf + dirp->bufpos;
            uint32_t ino = 0;
            uint16_t reclen = 0;
            size_t avail;
            size_t namelen;
            memcpy(&ino, p, sizeof(ino));
            memcpy(&reclen, p + 8, sizeof(reclen));
            if (reclen < 10 || dirp->bufpos + (int)reclen > dirp->buflen) {
                dirp->bufpos = dirp->buflen;
                continue;
            }
            dirp->bufpos += (int)reclen;
            if (ino == 0U)
                continue;
            avail = (size_t)reclen - 10U;
            namelen = 0;
            while (namelen < avail && p[10 + namelen] != 0)
                namelen++;
            if (namelen > sizeof(dirp->entry.d_name) - 1U)
                namelen = sizeof(dirp->entry.d_name) - 1U;
            dirp->entry.d_ino = ino;
            memcpy(dirp->entry.d_name, p + 10, namelen);
            dirp->entry.d_name[namelen] = '\0';
            return &dirp->entry;
        }
        n = v7_getdents(dirp->fd, dirp->buf, (int)sizeof(dirp->buf));
        if (n <= 0)
            return NULL;
        dirp->bufpos = 0;
        dirp->buflen = n;
    }
#else
    while ((n = v7_read(dirp->fd, &raw, sizeof(raw))) == (int)sizeof(raw)) {
        if (raw.d_ino == 0)
            continue;
        dirp->entry.d_ino = raw.d_ino;
        memcpy(dirp->entry.d_name, raw.d_name, sizeof(raw.d_name));
        dirp->entry.d_name[sizeof(raw.d_name)] = '\0';
        return &dirp->entry;
    }
    return NULL;
#endif
}

int closedir(DIR *dirp)
{
    if (dirp == NULL)
        return -1;
    v7_close(dirp->fd);
    free(dirp);
    return 0;
}

void rewinddir(DIR *directory)
{
    if (directory == NULL)
        return;
    v7_lseek(directory->fd, 0, SEEK_SET);
}


/* ---- environment mutation ---- */

static char **env_owned = NULL;

int setenv(const char *name, const char *value, int overwrite)
{
    size_t nlen, vlen;
    int count = 0;
    int found = -1;
    char *entry;
    int i;

    if (name == NULL || name[0] == '\0' || strchr(name, '=') != NULL) {
        errno = EINVAL;
        return -1;
    }
    if (value == NULL)
        value = "";
    nlen = strlen(name);
    vlen = strlen(value);
    if (environ != NULL)
        while (environ[count] != NULL) {
            if (strncmp(environ[count], name, nlen) == 0 &&
                environ[count][nlen] == '=') {
                found = count;
                break;
            }
            count++;
        }
    if (found >= 0 && !overwrite)
        return 0;
    entry = (char *)malloc(nlen + vlen + 2);
    if (entry == NULL) {
        errno = ENOMEM;
        return -1;
    }
    memcpy(entry, name, nlen);
    entry[nlen] = '=';
    memcpy(entry + nlen + 1, value, vlen + 1);
    if (found >= 0) {
        environ[found] = entry;
        return 0;
    }
    {
        int total = 0;
        if (environ != NULL)
            while (environ[total] != NULL)
                total++;
        env_owned = (char **)malloc((size_t)(total + 2) * sizeof(char *));
        if (env_owned == NULL) {
            free(entry);
            errno = ENOMEM;
            return -1;
        }
        for (i = 0; i < total; i++)
            env_owned[i] = environ[i];
        env_owned[total] = entry;
        env_owned[total + 1] = NULL;
        environ = env_owned;
    }
    return 0;
}

int unsetenv(const char *name)
{
    size_t nlen;
    int i, j;

    if (name == NULL || name[0] == '\0' || strchr(name, '=') != NULL) {
        errno = EINVAL;
        return -1;
    }
    if (environ == NULL)
        return 0;
    nlen = strlen(name);
    for (i = 0, j = 0; environ[i] != NULL; i++) {
        if (strncmp(environ[i], name, nlen) == 0 && environ[i][nlen] == '=')
            continue;
        environ[j++] = environ[i];
    }
    environ[j] = NULL;
    return 0;
}

int putenv(char *string)
{
    char *eq;
    if (string == NULL) {
        errno = EINVAL;
        return -1;
    }
    eq = strchr(string, '=');
    if (eq == NULL)
        return unsetenv(string);
    *eq = '\0';
    {
        int r = setenv(string, eq + 1, 1);
        *eq = '=';
        return r;
    }
}

/* ---- civil time conversion ---- */

static void civil_from_days(long z, int *year, int *month, int *day)
{
    long era;
    unsigned doe, yoe, doy, mp, y;
    z += 719468;
    era = (z >= 0 ? z : z - 146096) / 146097;
    doe = (unsigned)(z - era * 146097);
    yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    y = (unsigned)yoe + (unsigned)era * 400U;
    doy = doe - (365U * yoe + yoe / 4U - yoe / 100U);
    mp = (5U * doy + 2U) / 153U;
    *day = (int)(doy - (153U * mp + 2U) / 5U + 1U);
    *month = (int)(mp < 10U ? mp + 3U : mp - 9U);
    *year = (int)(y + (*month <= 2));
}

struct tm *localtime(const time_t *timep)
{
    static struct tm out;
    long t = (long)*timep;
    long days = t / 86400L;
    long secs = t % 86400L;
    int y, m, d;

    if (secs < 0) {
        secs += 86400L;
        days--;
    }
    civil_from_days(days, &y, &m, &d);
    out.tm_hour = (int)(secs / 3600L);
    secs %= 3600L;
    out.tm_min = (int)(secs / 60L);
    out.tm_sec = (int)(secs % 60L);
    out.tm_year = y - 1900;
    out.tm_mon = m - 1;
    out.tm_mday = d;
    out.tm_wday = (int)((days + 4) % 7);
    if (out.tm_wday < 0)
        out.tm_wday += 7;
    out.tm_yday = 0;
    out.tm_isdst = 0;
    return &out;
}

struct tm *gmtime(const time_t *timep)
{
    return localtime(timep);
}

time_t mktime(struct tm *tm)
{
    long y = tm->tm_year + 1900L;
    int m = tm->tm_mon + 1;
    long era, yoe, doy, doe, days;

    if (m <= 2)
        y--;
    era = (y >= 0 ? y : y - 399) / 400;
    yoe = y - era * 400;
    doy = (153L * (m + (m > 2 ? -3 : 9)) + 2) / 5 + tm->tm_mday - 1;
    doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    days = era * 146097 + doe - 719468;
    return (time_t)(days * 86400L + tm->tm_hour * 3600L + tm->tm_min * 60L + tm->tm_sec);
}

int abs(int value)
{
    return value < 0 ? -value : value;
}

long labs(long value)
{
    return value < 0 ? -value : value;
}

int alphasort(const struct dirent **a, const struct dirent **b)
{
    return strcmp((*a)->d_name, (*b)->d_name);
}

int scandir(const char *dirp, struct dirent ***namelist,
            int (*filter)(const struct dirent *),
            int (*compar)(const struct dirent **, const struct dirent **))
{
    DIR *dir;
    struct dirent *entry;
    struct dirent **list = NULL;
    int count = 0;
    int cap = 0;

    dir = opendir(dirp);
    if (dir == NULL)
        return -1;
    while ((entry = readdir(dir)) != NULL) {
        struct dirent *copy;
        if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0)
            continue;
        if (filter != NULL && !filter(entry))
            continue;
        if (count == cap) {
            struct dirent **grown;
            cap = cap == 0 ? 16 : cap * 2;
            grown = (struct dirent **)realloc(list, (size_t)cap * sizeof(*list));
            if (grown == NULL) {
                closedir(dir);
                return -1;
            }
            list = grown;
        }
        copy = (struct dirent *)malloc(sizeof(*copy));
        if (copy == NULL) {
            closedir(dir);
            return -1;
        }
        *copy = *entry;
        list[count++] = copy;
    }
    closedir(dir);
    if (compar != NULL && count > 1)
        qsort(list, (size_t)count, sizeof(*list),
              (int (*)(const void *, const void *))compar);
    *namelist = list;
    return count;
}

long strtol(const char *text, char **end, int base)
{
    const char *p = text;
    unsigned long value = 0;
    int neg = 0;
    int digits = 0;

    if (p == NULL)
        return 0;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')
        p++;
    if (*p == '-' || *p == '+') {
        neg = (*p == '-');
        p++;
    }
    if ((base == 0 || base == 16) && p[0] == '0' &&
        (p[1] == 'x' || p[1] == 'X')) {
        p += 2;
        base = 16;
    } else if (base == 0 && p[0] == '0') {
        base = 8;
    }
    if (base < 2 || base > 36)
        base = 10;
    for (;;) {
        int digit;
        if (*p >= '0' && *p <= '9')
            digit = *p - '0';
        else if (*p >= 'a' && *p <= 'z')
            digit = *p - 'a' + 10;
        else if (*p >= 'A' && *p <= 'Z')
            digit = *p - 'A' + 10;
        else
            break;
        if (digit >= base)
            break;
        value = value * (unsigned long)base + (unsigned long)digit;
        digits++;
        p++;
    }
    if (end != NULL)
        *end = (char *)(digits > 0 ? p : text);
    return neg ? -(long)value : (long)value;
}

unsigned long strtoul(const char *text, char **end, int base)
{
    return (unsigned long)strtol(text, end, base);
}

/* ---- POSIX signal API ---- */

int sigemptyset(sigset_t *set)
{
    if (set == NULL)
        return -1;
    *set = 0U;
    return 0;
}

int sigfillset(sigset_t *set)
{
    if (set == NULL)
        return -1;
    *set = 0xFFFFFFFFU;
    return 0;
}

int sigaddset(sigset_t *set, int sig)
{
    if (set == NULL || sig < 1 || sig > 31) {
        errno = EINVAL;
        return -1;
    }
    *set |= (1U << (sig - 1));
    return 0;
}

int sigdelset(sigset_t *set, int sig)
{
    if (set == NULL || sig < 1 || sig > 31) {
        errno = EINVAL;
        return -1;
    }
    *set &= ~(1U << (sig - 1));
    return 0;
}

int sigismember(const sigset_t *set, int sig)
{
    if (set == NULL || sig < 1 || sig > 31)
        return -1;
    return (*set & (1U << (sig - 1))) != 0U;
}

int sigaction(int sig, const struct sigaction *act, struct sigaction *oldact)
{
    static void (*handlers[17])(int);
    static int initialized = 0;
    int old;

    if (sig <= 0 || sig >= 17 || sig == 9) {
        errno = EINVAL;
        return -1;
    }
    if (!initialized) {
        int i;
        for (i = 0; i < 17; i++)
            handlers[i] = SIG_DFL;
        initialized = 1;
    }
    if (oldact != NULL) {
        oldact->sa_handler = handlers[sig];
        oldact->sa_mask = 0U;
        oldact->sa_flags = 0;
        oldact->sa_restorer = NULL;
    }
    if (act != NULL) {
        int r = v7_signal(sig, (int)(act->sa_handler == SIG_IGN ? 1 :
                                     (act->sa_handler == SIG_DFL ? 0 :
                                      (int)(size_t)act->sa_handler)));
        if (r < 0)
            return sync_err(r);
        handlers[sig] = act->sa_handler;
    }
    old = 0;
    (void)old;
    return 0;
}

int raise(int sig)
{
    return kill(getpid(), sig);
}

int sigprocmask(int how, const sigset_t *set, sigset_t *oldset)
{
    /*
     * Keep the syscall buffer at the full kernel width.  Our sigset_t is a
     * 32-bit mask, but the SVR4.2 kernel's signal set is 16 bytes
     * (4 x unsigned long) and writes all of it back to the oldset pointer.
     */
    unsigned int s[4] = { 0U, 0U, 0U, 0U };
    unsigned int old[4] = { 0U, 0U, 0U, 0U };
    int r;

    if (set != NULL)
        s[0] = *set;
    r = v7_sigprocmask(how, set != NULL ? s : NULL,
                       oldset != NULL ? old : NULL);
    if (r < 0)
        return sync_err(r);
    if (oldset != NULL)
        *oldset = old[0];
    return 0;
}

/* ---- select() over the kernel poll() syscall ---- */

int select(int nfds, fd_set *readfds, fd_set *writefds, fd_set *exceptfds,
           struct timeval *timeout)
{
    struct pollfd pfds[32];
    int map[32];
    int count = 0;
    int i;
    int timeout_ms = -1;
    int r;

    if (nfds < 0 || nfds > 256) {
        errno = EINVAL;
        return -1;
    }
    if (timeout != NULL) {
        timeout_ms = (int)(timeout->tv_sec * 1000 + timeout->tv_usec / 1000);
        if (timeout_ms < 0)
            timeout_ms = 0;
    }
    for (i = 0; i < nfds && i < 256; i++) {
        int ev = 0;
        if (readfds != NULL && FD_ISSET(i, readfds))
            ev |= POLLIN;
        if (writefds != NULL && FD_ISSET(i, writefds))
            ev |= POLLOUT;
        if (exceptfds != NULL && FD_ISSET(i, exceptfds))
            ev |= POLLERR;
        if (ev == 0)
            continue;
        if (count >= 32) {
            errno = EINVAL;
            return -1;
        }
        map[count] = i;
        pfds[count].fd = i;
        pfds[count].events = (short)ev;
        pfds[count].revents = 0;
        count++;
    }
    r = poll(pfds, (nfds_t)count, timeout_ms);
    if (r < 0)
        return r;
    if (readfds != NULL)
        FD_ZERO(readfds);
    if (writefds != NULL)
        FD_ZERO(writefds);
    if (exceptfds != NULL)
        FD_ZERO(exceptfds);
    r = 0;
    for (i = 0; i < count; i++) {
        int fd = map[i];
        short rev = pfds[i].revents;
        if ((pfds[i].events & POLLIN) && (rev & (POLLIN | POLLHUP)) != 0) {
            if (readfds != NULL)
                FD_SET(fd, readfds);
            r++;
        }
        if ((pfds[i].events & POLLOUT) && (rev & POLLOUT) != 0) {
            if (writefds != NULL)
                FD_SET(fd, writefds);
            r++;
        }
        if ((pfds[i].events & (POLLERR | POLLNVAL)) &&
            (rev & (POLLERR | POLLNVAL)) != 0) {
            if (exceptfds != NULL)
                FD_SET(fd, exceptfds);
            r++;
        }
    }
    return r;
}

#ifdef REUNIX_SVR4
static long long reunix_poll_now_ms(void)
{
    struct timeval tv;

    gettimeofday(&tv, NULL);
    return (long long)tv.tv_sec * 1000LL + (long long)tv.tv_usec / 1000LL;
}
#endif

int gettimeofday(struct timeval *tv, void *tz)
{
    (void)tz;
    if (tv == NULL)
        return 0;
#ifdef REUNIX_SVR4
    {
        long tms[4];
        long ticks = v7_times(tms);

        if (ticks >= 0) {
            tv->tv_sec = (time_t)v7_time(NULL);
            tv->tv_usec = (int32_t)((ticks % 100L) * 10000L);
            return 0;
        }
    }
#endif
    tv->tv_sec = (time_t)v7_time(NULL);
    tv->tv_usec = 0;
    return 0;
}

/* ---- process groups and sessions ---- */

pid_t getpgrp(void)
{
    return (pid_t)v7_getpgrp();
}

pid_t getpgid(pid_t pid)
{
    if (pid == 0 || pid == getpid())
        return getpgrp();
    errno = ESRCH;
    return -1;
}

int setpgid(pid_t pid, pid_t pgid)
{
    return sync_err(v7_setpgid((int)pid, (int)pgid));
}

pid_t setsid(void)
{
    return (pid_t)sync_err(v7_setsid());
}

/* ---- fcntl ---- */

int fcntl(int fd, int cmd, ...)
{
    va_list ap;
    int arg = 0;
    struct reunix_sock_state *st = reunix_sock_state(fd);
    int r;

    va_start(ap, cmd);
    arg = va_arg(ap, int);
    va_end(ap);
    if (fd < 0 || fd >= REUNIX_FD_MAX) {
        errno = EBADF;
        return -1;
    }
    if (cmd == F_GETFD)
        return reunix_fd_cloexec[fd] ? FD_CLOEXEC : 0;
    if (cmd == F_SETFD) {
        reunix_fd_cloexec[fd] = (arg & FD_CLOEXEC) ? 1 : 0;
        return 0;
    }
    if (cmd == F_GETFL) {
        int fl = (int)reunix_fd_status[fd];
        if (st != NULL && st->inited && st->nonblock)
            fl |= O_NONBLOCK;
        return fl;
    }
    if (cmd == F_SETFL) {
        reunix_fd_status[fd] = (unsigned int)(arg & (O_APPEND | O_NONBLOCK));
        if (st != NULL) {
            if (!st->inited)
                reunix_sock_reset(fd);
            st->nonblock = (arg & O_NONBLOCK) != 0;
        }
        return 0;
    }
    if (cmd == F_DUPFD || cmd == F_DUPFD_CLOEXEC) {
        r = sync_err(v7_fcntl(fd, F_DUPFD, arg));
        if (r >= 0 && r < REUNIX_FD_MAX) {
            reunix_fd_status[r] = reunix_fd_status[fd];
            reunix_fd_cloexec[r] = (cmd == F_DUPFD_CLOEXEC) ? 1 : 0;
        }
        return r;
    }
    r = sync_err(v7_fcntl(fd, cmd, arg));
    return r;
}

/* ---- getaddrinfo ---- */

static int parse_service(const char *service, int *port)
{
    long v;
    char *end;

    if (service == NULL) {
        *port = 0;
        return 0;
    }
    if (strcmp(service, "http") == 0) {
        *port = 80;
        return 0;
    }
    if (strcmp(service, "https") == 0) {
        *port = 443;
        return 0;
    }
    if (strcmp(service, "echo") == 0) {
        *port = 7;
        return 0;
    }
    if (strcmp(service, "domain") == 0) {
        *port = 53;
        return 0;
    }
    if (strcmp(service, "ssh") == 0) {
        *port = 22;
        return 0;
    }
    if (strcmp(service, "smtp") == 0) {
        *port = 25;
        return 0;
    }
    v = strtol(service, &end, 10);
    if (end == service || *end != '\0' || v < 0 || v > 65535)
        return EAI_SERVICE;
    *port = (int)v;
    return 0;
}

static int resolve_host(const char *node, uint32_t *addr)
{
    FILE *fp;
    char line[256];

    if (strcmp(node, "localhost") == 0) {
        *addr = htonl(INADDR_LOOPBACK);
        return 0;
    }
    if (inet_addr(node) != (in_addr_t)-1) {
        *addr = inet_addr(node);
        return 0;
    }
    fp = fopen("/etc/hosts", "r");
    if (fp != NULL) {
        while (fgets(line, sizeof(line), fp) != NULL) {
            char *p = line;
            char *name;
            while (*p == ' ' || *p == '\t')
                p++;
            if (*p == '\0' || *p == '#')
                continue;
            name = p;
            while (*name != '\0' && *name != ' ' && *name != '\t' &&
                   *name != '\n')
                name++;
            *name++ = '\0';
            if (inet_addr(p) == (in_addr_t)-1)
                continue;
            while (*name != '\0') {
                char *tok;
                while (*name == ' ' || *name == '\t')
                    name++;
                if (*name == '\0' || *name == '\n' || *name == '#')
                    break;
                tok = name;
                while (*name != '\0' && *name != ' ' && *name != '\t' &&
                       *name != '\n')
                    name++;
                if (*name != '\0')
                    *name++ = '\0';
                if (strcmp(tok, node) == 0) {
                    *addr = inet_addr(p);
                    fclose(fp);
                    return 0;
                }
            }
        }
        fclose(fp);
    }
    {
        uint32_t be = 0;
        int dns_result = reunix_dns_resolve(node, &be);

        if (dns_result == 0) {
            *addr = be;
            return 0;
        }
        if (dns_result == -2)
            return EAI_AGAIN;
    }
    return EAI_NONAME;
}

int getaddrinfo(const char *node, const char *service,
                const struct addrinfo *hints, struct addrinfo **res)
{
    struct addrinfo *ai;
    struct sockaddr_in *sin;
    uint32_t addr = 0;
    int port = 0;
    int family = AF_INET;
    int socktype = SOCK_STREAM;
    int protocol = 0;
    int r;

    if (res == NULL)
        return EAI_FAIL;
    *res = NULL;
    if (hints != NULL) {
        if (hints->ai_family != 0 && hints->ai_family != AF_INET)
            return EAI_FAMILY;
        if (hints->ai_family != 0)
            family = hints->ai_family;
        if (hints->ai_socktype != 0)
            socktype = hints->ai_socktype;
        if (hints->ai_protocol != 0)
            protocol = hints->ai_protocol;
    }
    (void)family;
    if (node == NULL) {
        if (hints != NULL && (hints->ai_flags & AI_PASSIVE))
            addr = htonl(INADDR_ANY);
        else
            addr = htonl(INADDR_LOOPBACK);
    } else if (hints != NULL && (hints->ai_flags & AI_NUMERICHOST) != 0) {
        if (inet_addr(node) == (in_addr_t)-1)
            return EAI_NONAME;
        addr = inet_addr(node);
    } else {
        r = resolve_host(node, &addr);
        if (r != 0)
            return r;
    }
    r = parse_service(service, &port);
    if (r != 0)
        return r;
    ai = (struct addrinfo *)calloc(1, sizeof(*ai));
    sin = (struct sockaddr_in *)calloc(1, sizeof(*sin));
    if (ai == NULL || sin == NULL) {
        free(ai);
        free(sin);
        return EAI_MEMORY;
    }
    sin->sin_family = AF_INET;
    sin->sin_port = htons((uint16_t)port);
    sin->sin_addr.s_addr = addr;
    ai->ai_family = AF_INET;
    ai->ai_socktype = socktype;
    ai->ai_protocol = protocol;
    ai->ai_addrlen = sizeof(*sin);
    ai->ai_addr = (struct sockaddr *)sin;
    ai->ai_next = NULL;
    *res = ai;
    return 0;
}

void freeaddrinfo(struct addrinfo *res)
{
    while (res != NULL) {
        struct addrinfo *next = res->ai_next;
        free(res->ai_addr);
        free(res->ai_canonname);
        free(res);
        res = next;
    }
}

const char *gai_strerror(int errcode)
{
    switch (errcode) {
    case 0: return "Success";
    case EAI_BADFLAGS: return "Bad flags";
    case EAI_NONAME: return "Name or service not known";
    case EAI_AGAIN: return "Try again";
    case EAI_FAIL: return "Non-recoverable failure";
    case EAI_FAMILY: return "Address family not supported";
    case EAI_SOCKTYPE: return "Socket type not supported";
    case EAI_SERVICE: return "Service not supported";
    case EAI_MEMORY: return "Memory allocation failure";
    case EAI_SYSTEM: return "System error";
    default: return "Unknown error";
    }
}

/* ---- termios over V7 tty ioctls ---- */

#define V7_TIOCGETP  0x7408
#define V7_TIOCSETP  0x7409
#define V7_TIOCSETN  0x740a
#define V7_TIOCFLUSH 0x7410
#define V7_TIOCGPGRP 0x7413
#define V7_TIOCSPGRP 0x7414

#define V7_TTY_ECHO   0010
#define V7_TTY_RAW    0040
#define V7_TTY_CBREAK 0002

struct v7_ttyspeed {
    int ispeed;
    int ospeed;
};

struct v7_iocb {
    char ioc_ispeed;
    char ioc_ospeed;
    char ioc_erase;
    char ioc_kill;
    int ioc_flags;
};


int reunix_sock_anon_connected(int sockfd, int peer)
{
    struct reunix_sock_state *st = reunix_sock_state(sockfd);

    if (st == NULL || !st->inited || st->family != AF_UNIX)
        return 0;
    return !peer || st->connected;
}

int reunix_sockaddr_from_state(int sockfd, struct sockaddr *addr,
    socklen_t *addrlen)
{
    struct reunix_sock_state *st = reunix_sock_state(sockfd);
    struct sockaddr_un un;
    if (st == NULL || !st->inited || st->family == 0)
        return -1;
    if (addr == NULL || addrlen == NULL)
        return -1;
    memset(&un, 0, sizeof(un));
    un.sun_family = (sa_family_t)st->family;
    if ((size_t)*addrlen > sizeof(un))
        *addrlen = (socklen_t)sizeof(un);
    memcpy(addr, &un, (size_t)*addrlen);
    if (*addrlen < (socklen_t)sizeof(sa_family_t))
        *addrlen = (socklen_t)sizeof(sa_family_t);
    return 0;
}

int tcgetattr(int fd, struct termios *termios_p)
{
    struct v7_iocb iocb;

    if (termios_p == NULL) {
        errno = EFAULT;
        return -1;
    }
    memset(&iocb, 0, sizeof(iocb));
    if (ioctl(fd, V7_TIOCGETP, &iocb) < 0)
        return -1;
    memset(termios_p, 0, sizeof(*termios_p));
    if (iocb.ioc_flags & V7_TTY_ECHO)
        termios_p->c_lflag |= ECHO;
    if (!(iocb.ioc_flags & V7_TTY_RAW))
        termios_p->c_lflag |= ICANON | ISIG;
    if (iocb.ioc_flags & V7_TTY_RAW)
        termios_p->c_iflag |= 0;
    termios_p->c_cc[VERASE] = (cc_t)iocb.ioc_erase;
    termios_p->c_cc[VKILL] = (cc_t)iocb.ioc_kill;
    termios_p->c_cc[VEOF] = 4;
    termios_p->c_cc[VINTR] = 0177;
    termios_p->c_cc[VQUIT] = 034;
    termios_p->c_ispeed = (speed_t)(unsigned char)iocb.ioc_ispeed;
    termios_p->c_ospeed = (speed_t)(unsigned char)iocb.ioc_ospeed;
    return 0;
}

int tcsetattr(int fd, int optional_actions, const struct termios *termios_p)
{
    struct v7_iocb iocb;
    int cmd = V7_TIOCSETP;

    if (termios_p == NULL) {
        errno = EFAULT;
        return -1;
    }
    memset(&iocb, 0, sizeof(iocb));
    if (optional_actions == TCSADRAIN)
        cmd = V7_TIOCSETN;
    iocb.ioc_ispeed = (char)termios_p->c_ispeed;
    iocb.ioc_ospeed = (char)termios_p->c_ospeed;
    iocb.ioc_erase = (char)termios_p->c_cc[VERASE];
    iocb.ioc_kill = (char)termios_p->c_cc[VKILL];
    if (termios_p->c_lflag & ECHO)
        iocb.ioc_flags |= V7_TTY_ECHO;
    if (!(termios_p->c_lflag & ICANON))
        iocb.ioc_flags |= V7_TTY_RAW;
    return ioctl(fd, cmd, &iocb);
}

int tcflush(int fd, int queue_selector)
{
    (void)queue_selector;
    return ioctl(fd, V7_TIOCFLUSH, 0);
}

int tcdrain(int fd)
{
    (void)fd;
    return 0;
}

int tcflow(int fd, int action)
{
    (void)fd;
    (void)action;
    return 0;
}

pid_t tcgetpgrp(int fd)
{
    int pgrp = 0;
    if (ioctl(fd, V7_TIOCGPGRP, &pgrp) < 0)
        return -1;
    return (pid_t)pgrp;
}

int tcsetpgrp(int fd, pid_t pgrp)
{
    int p = (int)pgrp;
    return ioctl(fd, V7_TIOCSPGRP, &p);
}

/* ---- pseudo-terminal allocation ---- */

static int pty_master_fds[4] = { -1, -1, -1, -1 };

int posix_openpt(int oflag)
{
    char name[16];
    int i;

    for (i = 0; i < 4; i++) {
        if (pty_master_fds[i] >= 0)
            continue;
        snprintf(name, sizeof(name), "/dev/ptym%d", i);
        {
            int fd = v7_open(name, oflag & 3);
            if (fd < 0)
                return sync_err(fd);
            pty_master_fds[i] = fd;
            return fd;
        }
    }
    errno = EMFILE;
    return -1;
}

int grantpt(int fildes)
{
    (void)fildes;
    return 0;
}

int unlockpt(int fildes)
{
    (void)fildes;
    return 0;
}

char *ptsname(int fildes)
{
    static char name[16];
    int i;

    for (i = 0; i < 4; i++) {
        if (pty_master_fds[i] == fildes) {
            snprintf(name, sizeof(name), "/dev/ptys%d", i);
            return name;
        }
    }
    errno = EBADF;
    return NULL;
}

/* ---- SysV IPC wrappers ---- */

static int ipc_call(struct v7_ipc_req *req)
{
    int r = v7_ipccall(req);
    if (r < 0) {
        errno = v7_errno;
        return -1;
    }
    return 0;
}

int shmget(key_t key, size_t size, int shmflg)
{
    struct v7_ipc_req req;
    memset(&req, 0, sizeof(req));
    req.op = 1;
    req.a0 = (int)key;
    req.a1 = (int)size;
    req.a2 = shmflg;
    if (ipc_call(&req) < 0)
        return -1;
    return req.out[0];
}

void *shmat(int shmid, const void *shmaddr, int shmflg)
{
    struct v7_ipc_req req;
    memset(&req, 0, sizeof(req));
    req.op = 2;
    req.a0 = shmid;
    req.a1 = (int)(size_t)shmaddr;
    req.a2 = shmflg;
    if (ipc_call(&req) < 0)
        return (void *)-1;
    return (void *)(size_t)req.out[0];
}

int shmdt(const void *shmaddr)
{
    struct v7_ipc_req req;
    memset(&req, 0, sizeof(req));
    req.op = 3;
    req.a0 = (int)(size_t)shmaddr;
    return ipc_call(&req);
}

int shmctl(int shmid, int cmd, struct shmid_ds *buf)
{
    struct v7_ipc_req req;
    memset(&req, 0, sizeof(req));
    req.op = 4;
    req.a0 = shmid;
    req.a1 = cmd;
    req.buf = buf;
    return ipc_call(&req);
}

int msgget(key_t key, int msgflg)
{
    struct v7_ipc_req req;
    memset(&req, 0, sizeof(req));
    req.op = 5;
    req.a0 = (int)key;
    req.a1 = msgflg;
    if (ipc_call(&req) < 0)
        return -1;
    return req.out[0];
}

int msgsnd(int msqid, const void *msgp, size_t msgsz, int msgflg)
{
    struct v7_ipc_req req;
    memset(&req, 0, sizeof(req));
    req.op = 6;
    req.a0 = msqid;
    req.buf = (void *)msgp;
    req.a2 = (int)msgsz;
    req.a3 = msgflg;
    return ipc_call(&req);
}

ssize_t msgrcv(int msqid, void *msgp, size_t msgsz, long msgtyp, int msgflg)
{
    struct v7_ipc_req req;
    memset(&req, 0, sizeof(req));
    req.op = 7;
    req.a0 = msqid;
    req.buf = msgp;
    req.a2 = (int)msgsz;
    req.a3 = (int)msgtyp;
    req.a4 = msgflg;
    if (ipc_call(&req) < 0)
        return -1;
    return (ssize_t)req.out[0];
}

int msgctl(int msqid, int cmd, struct msqid_ds *buf)
{
    struct v7_ipc_req req;
    memset(&req, 0, sizeof(req));
    req.op = 8;
    req.a0 = msqid;
    req.a1 = cmd;
    req.buf = buf;
    return ipc_call(&req);
}

int semget(key_t key, int nsems, int semflg)
{
    struct v7_ipc_req req;
    memset(&req, 0, sizeof(req));
    req.op = 9;
    req.a0 = (int)key;
    req.a1 = nsems;
    req.a2 = semflg;
    if (ipc_call(&req) < 0)
        return -1;
    return req.out[0];
}

int semop(int semid, struct sembuf *sops, size_t nsops)
{
    struct v7_ipc_req req;
    memset(&req, 0, sizeof(req));
    req.op = 10;
    req.a0 = semid;
    req.a1 = (int)(size_t)sops;
    req.a2 = (int)nsops;
    return ipc_call(&req);
}

int semctl(int semid, int semnum, int cmd, ...)
{
    va_list ap;
    int arg = 0;
    struct v7_ipc_req req;

    if (cmd == SETVAL || cmd == IPC_SET) {
        va_start(ap, cmd);
        arg = va_arg(ap, int);
        va_end(ap);
    }
    memset(&req, 0, sizeof(req));
    req.op = 11;
    req.a0 = semid;
    req.a1 = semnum;
    req.a2 = cmd;
    req.a3 = arg;
    if (ipc_call(&req) < 0)
        return -1;
    return req.out[0];
}

/* ---- resource limits ---- */

#ifdef REUNIX_SVR4
extern int v7_getrlimit(int resource, void *rlim);
extern int v7_setrlimit(int resource, void *rlim);
#endif

int getrlimit(int resource, struct rlimit *rlim)
{
    struct w5_req req;
    int id;

    if (rlim == NULL) {
        errno = EFAULT;
        return -1;
    }
#ifdef REUNIX_SVR4
    {
        int s4_resource = resource;

        if (resource == RLIMIT_NOFILE)
            s4_resource = 5;
        else if (resource == RLIMIT_NPROC)
            s4_resource = 7;
        if (v7_getrlimit(s4_resource, rlim) < 0) {
            errno = v7_errno != 0 ? v7_errno : EINVAL;
            return -1;
        }
    }
    return 0;
#endif
    switch (resource) {
    case RLIMIT_NOFILE: id = W5_RLIMIT_NOFILE; break;
    case RLIMIT_NPROC:  id = W5_RLIMIT_NPROC; break;
    case RLIMIT_FSIZE:  id = W5_RLIMIT_FSIZE; break;
    default:
        errno = EINVAL;
        return -1;
    }
    memset(&req, 0, sizeof(req));
    req.op = W5_OP_GETRLIMIT;
    req.a0 = (unsigned int)id;
    if (v7_w5sys(&req) < 0) {
        errno = v7_errno != 0 ? v7_errno : EINVAL;
        return -1;
    }
    rlim->rlim_cur = (rlim_t)req.out[0];
    rlim->rlim_max = (rlim_t)req.out[1];
    return 0;
}

int setrlimit(int resource, const struct rlimit *rlim)
{
    struct w5_req req;
    int id;

    if (rlim == NULL) {
        errno = EFAULT;
        return -1;
    }
#ifdef REUNIX_SVR4
    {
        int s4_resource = resource;

        if (resource == RLIMIT_NOFILE)
            s4_resource = 5;
        else if (resource == RLIMIT_NPROC)
            s4_resource = 7;
        if (v7_setrlimit(s4_resource, (void *)rlim) < 0) {
            errno = v7_errno != 0 ? v7_errno : EINVAL;
            return -1;
        }
    }
    return 0;
#endif
    switch (resource) {
    case RLIMIT_NOFILE: id = W5_RLIMIT_NOFILE; break;
    case RLIMIT_NPROC:  id = W5_RLIMIT_NPROC; break;
    case RLIMIT_FSIZE:  id = W5_RLIMIT_FSIZE; break;
    default:
        errno = EINVAL;
        return -1;
    }
    if (rlim->rlim_cur > rlim->rlim_max) {
        errno = EINVAL;
        return -1;
    }
    memset(&req, 0, sizeof(req));
    req.op = W5_OP_SETRLIMIT;
    req.a0 = (unsigned int)id;
    req.a1 = (unsigned int)rlim->rlim_cur;
    req.a2 = (unsigned int)rlim->rlim_max;
    if (v7_w5sys(&req) < 0) {
        errno = v7_errno != 0 ? v7_errno : EINVAL;
        return -1;
    }
    return 0;
}

long ulimit(int cmd, ...)
{
    va_list ap;
    long value = 0;
    long current = 12L * 1024L * 1024L;

    if (cmd == UL_SETFSIZE) {
        va_start(ap, cmd);
        value = va_arg(ap, long);
        va_end(ap);
        return value;
    }
    if (cmd == UL_GETMAXBRK || cmd == UL_GETFSIZE)
        return current;
    errno = EINVAL;
    return -1L;
}

/* ---- wide character helpers ---- */

wchar_t *wcscpy(wchar_t *dest, const wchar_t *src)
{
    wchar_t *out = dest;
    while ((*out++ = *src++) != 0)
        ;
    return dest;
}

wchar_t *wcsncpy(wchar_t *dest, const wchar_t *src, size_t n)
{
    wchar_t *out = dest;
    while (n > 0 && *src != 0) {
        *out++ = *src++;
        n--;
    }
    while (n-- > 0)
        *out++ = 0;
    return dest;
}

size_t wcslen(const wchar_t *s)
{
    size_t n = 0;
    while (s[n] != 0)
        n++;
    return n;
}

int wcscmp(const wchar_t *a, const wchar_t *b)
{
    while (*a != 0 && *a == *b) {
        a++;
        b++;
    }
    return (int)*a - (int)*b;
}

int wcsncmp(const wchar_t *a, const wchar_t *b, size_t n)
{
    while (n-- > 0) {
        if (*a != *b || *a == 0)
            return (int)*a - (int)*b;
        a++;
        b++;
    }
    return 0;
}

wchar_t *wcschr(const wchar_t *s, wchar_t c)
{
    while (*s != 0) {
        if (*s == c)
            return (wchar_t *)s;
        s++;
    }
    return c == 0 ? (wchar_t *)s : NULL;
}

wchar_t *wcscat(wchar_t *dest, const wchar_t *src)
{
    wcscpy(dest + wcslen(dest), src);
    return dest;
}

int wctomb(char *s, wchar_t wc)
{
    if (s == NULL)
        return 0;
    if ((unsigned int)wc < 0x80U) {
        s[0] = (char)wc;
        return 1;
    }
    return -1;
}

size_t wcstombs(char *dest, const wchar_t *src, size_t n)
{
    size_t count = 0;
    while (*src != 0 && count + 1 < n) {
        if ((unsigned int)*src >= 0x80U)
            return (size_t)-1;
        dest[count++] = (char)*src++;
    }
    if (n > 0)
        dest[count] = '\0';
    return count;
}

size_t mbstowcs(wchar_t *dest, const char *src, size_t n)
{
    size_t count = 0;
    while (*src != '\0' && count < n) {
        dest[count++] = (wchar_t)(unsigned char)*src++;
    }
    return count;
}

int iswalpha(wint_t wc)
{
    return reunix_ctype_test((int)wc, REUNIX_CT_ALPHA);
}

int iswdigit(wint_t wc)
{
    return reunix_ctype_test((int)wc, REUNIX_CT_DIGIT);
}

int iswalnum(wint_t wc)
{
    return reunix_ctype_test((int)wc, REUNIX_CT_ALNUM);
}

int iswspace(wint_t wc)
{
    return reunix_ctype_test((int)wc, REUNIX_CT_SPACE);
}

int iswupper(wint_t wc)
{
    return reunix_ctype_test((int)wc, REUNIX_CT_UPPER);
}

int iswlower(wint_t wc)
{
    return reunix_ctype_test((int)wc, REUNIX_CT_LOWER);
}

/* ---- pthread rwlock over the shared futex mutex ---- */

int pthread_rwlock_init(pthread_rwlock_t *rwlock, const void *attr)
{
    (void)attr;
    if (rwlock == NULL)
        return EINVAL;
    rwlock->state = 0U;
    rwlock->readers = 0;
    rwlock->writer = 0;
    rwlock->seq = 0U;
    return 0;
}

int pthread_rwlock_destroy(pthread_rwlock_t *rwlock)
{
    (void)rwlock;
    return 0;
}

int pthread_rwlock_rdlock(pthread_rwlock_t *rwlock)
{
    if (rwlock == NULL)
        return EINVAL;
    v7_mutex_lock((v7_mutex_t *)&rwlock->state);
    while (rwlock->writer != 0 || rwlock->seq != 0U) {
        uint32_t seq = rwlock->seq;
        v7_mutex_unlock((v7_mutex_t *)&rwlock->state);
        if (v7_thread_multi())
            v7_thread_yield();
        else
            v7_futex(&rwlock->seq, V7_FUTEX_WAIT, seq);
        v7_mutex_lock((v7_mutex_t *)&rwlock->state);
    }
    rwlock->readers++;
    v7_mutex_unlock((v7_mutex_t *)&rwlock->state);
    return 0;
}

int pthread_rwlock_wrlock(pthread_rwlock_t *rwlock)
{
    if (rwlock == NULL)
        return EINVAL;
    v7_mutex_lock((v7_mutex_t *)&rwlock->state);
    while (rwlock->writer != 0 || rwlock->readers > 0) {
        rwlock->seq = 1U;
        v7_mutex_unlock((v7_mutex_t *)&rwlock->state);
        if (v7_thread_multi())
            v7_thread_yield();
        else
            v7_futex(&rwlock->seq, V7_FUTEX_WAIT, 1U);
        v7_mutex_lock((v7_mutex_t *)&rwlock->state);
    }
    rwlock->seq = 0U;
    rwlock->writer = 1;
    v7_mutex_unlock((v7_mutex_t *)&rwlock->state);
    return 0;
}

int pthread_rwlock_unlock(pthread_rwlock_t *rwlock)
{
    if (rwlock == NULL)
        return EINVAL;
    v7_mutex_lock((v7_mutex_t *)&rwlock->state);
    if (rwlock->writer != 0)
        rwlock->writer = 0;
    else if (rwlock->readers > 0)
        rwlock->readers--;
    rwlock->seq = 0U;
    v7_mutex_unlock((v7_mutex_t *)&rwlock->state);
    v7_futex(&rwlock->seq, V7_FUTEX_WAKE, 1U);
    return 0;
}

const char *strerror(int error_number)
{
    switch (error_number) {
    case 0: return "No error";
    case EPERM: return "Operation not permitted";
    case ENOENT: return "No such file or directory";
    case ESRCH: return "No such process";
    case EINTR: return "Interrupted system call";
    case EIO: return "Input/output error";
    case ENXIO: return "No such device or address";
    case E2BIG: return "Argument list too long";
    case ENOEXEC: return "Exec format error";
    case EBADF: return "Bad file descriptor";
    case ECHILD: return "No child processes";
    case EAGAIN: return "Resource temporarily unavailable";
    case ENOMEM: return "Cannot allocate memory";
    case EACCES: return "Permission denied";
    case EFAULT: return "Bad address";
    case EBUSY: return "Device or resource busy";
    case EEXIST: return "File exists";
    case EXDEV: return "Invalid cross-device link";
    case ENODEV: return "No such device";
    case ENOTDIR: return "Not a directory";
    case EISDIR: return "Is a directory";
    case EINVAL: return "Invalid argument";
    case ENFILE: return "Too many open files in system";
    case EMFILE: return "Too many open files";
    case ENOTTY: return "Inappropriate ioctl for device";
    case EFBIG: return "File too large";
    case ENOSPC: return "No space left on device";
    case ESPIPE: return "Illegal seek";
    case EROFS: return "Read-only file system";
    case EPIPE: return "Broken pipe";
    case EDOM: return "Numerical argument out of domain";
    case ERANGE: return "Numerical result out of range";
    case ENAMETOOLONG: return "File name too long";
    case ENOLCK: return "No locks available";
    case ENOSYS: return "Function not implemented";
    case ELOOP: return "Too many levels of symbolic links";
    case ENOMSG: return "No message of desired type";
    case EAFNOSUPPORT: return "Address family not supported by protocol";
    case EADDRINUSE: return "Address already in use";
    case ECONNREFUSED: return "Connection refused";
    case ETIMEDOUT: return "Connection timed out";
    default: return "Unknown error";
    }
}

void *memchr(const void *memory, int character, size_t count)
{
    const unsigned char *bytes = (const unsigned char *)memory;
    unsigned char wanted = (unsigned char)character;

    for (size_t index = 0; index < count; index++) {
        if (bytes[index] == wanted)
            return (void *)(bytes + index);
    }
    return NULL;
}

int res_init(void)
{
    return 0;
}

int res_query(const char *name, int class_number, int type, unsigned char *answer, int answer_length)
{
    int result;

    if (class_number != 1 && class_number != 255) {
        errno = EINVAL;
        return -1;
    }
    result = reunix_dns_query(name, type, answer, answer_length);
    if (result < 0)
        errno = EIO;
    return result;
}

int res_search(const char *name, int class_number, int type, unsigned char *answer, int answer_length)
{
    return res_query(name, class_number, type, answer, answer_length);
}

int res_nquery(struct __res_state *state, const char *name, int class_number, int type,
               unsigned char *answer, int answer_length)
{
    (void)state;
    return res_query(name, class_number, type, answer, answer_length);
}

const char *hstrerror(int error_number)
{
    (void)error_number;
    return "Resolver error";
}

void setbuf(FILE *stream, char *buffer)
{
    (void)stream;
    (void)buffer;
}

DIR *fdopendir(int fd)
{
    (void)fd;
    return NULL;
}

int dirfd(DIR *directory)
{
    return directory != NULL ? directory->fd : -1;
}

char *strdup(const char *text)
{
    size_t length;
    char *copy;

    if (text == NULL)
        return NULL;
    length = strlen(text) + 1;
    copy = (char *)malloc(length);
    if (copy != NULL)
        memcpy(copy, text, length);
    return copy;
}

int res_ninit(struct __res_state *state)
{
    if (state != NULL) {
        state->retrans = 5;
        state->retry = 2;
        state->options = 0;
        state->nscount = 0;
    }
    return 0;
}

void res_nclose(struct __res_state *state)
{
    (void)state;
}

void setpwent(void) {}
void endpwent(void) {}
struct passwd *getpwent(void) { return NULL; }
void setgrent(void) {}
void endgrent(void) {}
struct group *getgrent(void) { return NULL; }

unsigned long __stack_chk_guard = 0x5a5a5a5aUL;
void __stack_chk_fail(void) {}
