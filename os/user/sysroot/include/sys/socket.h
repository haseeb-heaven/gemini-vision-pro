/* ReUnix project code; not part of original Research Unix V7. */
#ifndef _TRUEUNIX_SYS_SOCKET_H
#define _TRUEUNIX_SYS_SOCKET_H

#include <sys/types.h>
#include <limits.h>

#define AF_UNIX      1
#define AF_LOCAL     AF_UNIX
#define AF_INET      2
#define AF_INET6     10
#define PF_INET6     AF_INET6

#define MSG_OOB      0x0001
#define MSG_PEEK     0x0002
#define MSG_DONTROUTE 0x0004
#define PF_UNIX      AF_UNIX
#define PF_LOCAL     AF_UNIX
#define PF_INET      AF_INET

#define SOCK_STREAM  1
#define SOCK_DGRAM   2
#define SOCK_RAW     3

#define SHUT_RD      0
#define SHUT_WR      1
#define SHUT_RDWR    2

#define SOL_SOCKET   1
#define SO_PEERCRED  17

typedef uint16_t sa_family_t;

struct sockaddr {
    sa_family_t sa_family;
    char        sa_data[14];
};

struct ucred {
    pid_t pid;
    uid_t uid;
    gid_t gid;
};

int socket(int domain, int type, int protocol);
int socketpair(int domain, int type, int protocol, int sv[2]);
int bind(int sockfd, const struct sockaddr *addr, socklen_t addrlen);
int listen(int sockfd, int backlog);
int accept(int sockfd, struct sockaddr *addr, socklen_t *addrlen);
int connect(int sockfd, const struct sockaddr *addr, socklen_t addrlen);
ssize_t send(int sockfd, const void *buf, size_t len, int flags);
ssize_t recv(int sockfd, void *buf, size_t len, int flags);
ssize_t sendto(int sockfd, const void *buf, size_t len, int flags,
               const struct sockaddr *dest_addr, socklen_t addrlen);
ssize_t recvfrom(int sockfd, void *buf, size_t len, int flags,
                 struct sockaddr *src_addr, socklen_t *addrlen);
int shutdown(int sockfd, int how);
int getsockopt(int sockfd, int level, int optname, void *optval, socklen_t *optlen);

#define SCM_RIGHTS 1
#define SCM_CREDENTIALS 2
struct cmsghdr {
    size_t cmsg_len;
    int cmsg_level;
    int cmsg_type;
};
#define CMSG_DATA(c) ((unsigned char *)(c) + sizeof(struct cmsghdr))
#define CMSG_SPACE(l) (sizeof(struct cmsghdr) + (l))
#define CMSG_LEN(l) (sizeof(struct cmsghdr) + (l))
struct msghdr {
    void *msg_name;
    socklen_t msg_namelen;
    struct iovec *msg_iov;
    size_t msg_iovlen;
    void *msg_control;
    size_t msg_controllen;
    int msg_flags;
};
ssize_t sendmsg(int sockfd, const struct msghdr *msg, int flags);
ssize_t recvmsg(int sockfd, struct msghdr *msg, int flags);
ssize_t sendfile(int out_fd, int in_fd, long *offset, size_t count);
#define SOCK_SEQPACKET 5
#define SOCK_CLOEXEC 0x80000
#define SO_REUSEADDR 2
#define SO_BROADCAST 6
#define SO_SNDBUF 7
#define SO_RCVBUF 8
#define SO_KEEPALIVE 9
#define SO_LINGER 13
#define SO_REUSEPORT 15
#define SO_ERROR 4
#define SO_TYPE 3
#define SO_DOMAIN 39
#define SO_PROTOCOL 38
#define SO_PASSCRED 16
#define SO_RCVTIMEO 20
#define SO_SNDTIMEO 21
#define SO_BINDTODEVICE 25
#define SO_ACCEPTCONN 30
#define SO_NO_CHECK 11
#define SO_PRIORITY 12
#define SO_DONTROUTE 5
#define SO_OOBINLINE 10
#define MSG_NOSIGNAL 0x4000
#define MSG_WAITALL 0x100
#define MSG_TRUNC 0x20
#define MSG_EOR 0x80
#define MSG_CTRUNC 0x08
#define MSG_CMSG_CLOEXEC 0x40000000
#define SOMAXCONN 128
#define S_IFSOCK 0140000
struct sockaddr_storage {
    sa_family_t ss_family;
    char ss_padding[126];
};
int setsockopt(int sockfd, int level, int optname, const void *optval, socklen_t optlen);
int getsockname(int sockfd, struct sockaddr *addr, socklen_t *addrlen);
int getpeername(int sockfd, struct sockaddr *addr, socklen_t *addrlen);
int accept4(int sockfd, struct sockaddr *addr, socklen_t *addrlen, int flags);
int socketpair_child_placeholder(void);
#define CMSG_FIRSTHDR(msg) ((msg)->msg_controllen >= sizeof(struct cmsghdr) ? (struct cmsghdr *)(msg)->msg_control : (struct cmsghdr *)0)
#define CMSG_NXTHDR(msg, cmsg) ((cmsg) == (struct cmsghdr *)0 ? (struct cmsghdr *)0 : (struct cmsghdr *)0)
#define CMSG_ALIGN(len) (((len) + sizeof(size_t) - 1) & ~(sizeof(size_t) - 1))
#endif
