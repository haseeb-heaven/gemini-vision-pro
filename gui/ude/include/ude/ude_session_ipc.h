/* ReUnix project code; not part of original AT&T Bell Labs Unix V7.
 * Session-manager to user-session authentication request protocol.
 * The root greeter process owns cleartext password verification against
 * /etc/shadow; the unprivileged desktop session never reads the shadow file. */

#ifndef REUNIX_UDE_SESSION_IPC_H
#define REUNIX_UDE_SESSION_IPC_H

#define UDE_SESSION_MSG_VERIFY 1
#define UDE_SESSION_USER_MAX 32
#define UDE_SESSION_PASSWORD_MAX 64

struct ude_session_auth_message {
    int kind;
    int reserved;
    char username[UDE_SESSION_USER_MAX];
    char password[UDE_SESSION_PASSWORD_MAX];
};

extern int reunix_session_auth_fd;
extern int reunix_session_reply_fd;

#endif
