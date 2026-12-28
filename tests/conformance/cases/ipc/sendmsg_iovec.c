/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <sys/socket.h>
#include <sys/uio.h>

int main(void)
{
    int sv[2];
    struct iovec iov[2];
    struct msghdr msg;
    char buf[16];
    ssize_t n;

    CONF_CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0) {
        iov[0].iov_base = (void *)"ab";
        iov[0].iov_len = 2;
        iov[1].iov_base = (void *)"cd";
        iov[1].iov_len = 2;
        memset(&msg, 0, sizeof(msg));
        msg.msg_iov = iov;
        msg.msg_iovlen = 2;
        n = sendmsg(sv[0], &msg, 0);
        CONF_CHECK(n == 4, "sendmsg two iovecs");
        memset(buf, 0, sizeof(buf));
        memset(&msg, 0, sizeof(msg));
        iov[0].iov_base = buf;
        iov[0].iov_len = sizeof(buf) - 1;
        msg.msg_iov = iov;
        msg.msg_iovlen = 1;
        n = recvmsg(sv[1], &msg, 0);
        CONF_CHECK(n == 4 && strcmp(buf, "abcd") == 0, "recvmsg joined payload");
        close(sv[0]);
        close(sv[1]);
    }
    return conf_finish();
}
