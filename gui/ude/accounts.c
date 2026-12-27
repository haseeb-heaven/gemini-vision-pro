/* ReUnix project code; not part of original AT&T Bell Labs Unix V7. */
/* UDE account authentication through the platform passwd/shadow database. */

#include "ude/ude_platform.h"

#ifdef REUNIX_V7_TARGET
#include <v7_sys.h>
#endif

#include <stdio.h>
#include <string.h>

#include <v7_auth.h>

#include <ude/ude_session_ipc.h>

int reunix_session_auth_fd = -1;
int reunix_session_reply_fd = -1;

#ifdef REUNIX_V7_TARGET
static bool session_request_authenticate(const char *username, const char *password)
{
    struct ude_session_auth_message message;
    long reply = 0;
    int written = 0;

    memset(&message, 0, sizeof(message));
    message.kind = UDE_SESSION_MSG_VERIFY;
    snprintf(message.username, sizeof(message.username), "%s", username);
    snprintf(message.password, sizeof(message.password), "%s", password);
    while (written < (int)sizeof(message)) {
        int chunk = v7_write(reunix_session_auth_fd,
                             (const char *)&message + written,
                             sizeof(message) - (size_t)written);
        if (chunk <= 0) {
            memset(&message, 0, sizeof(message));
            return false;
        }
        written += chunk;
    }
    memset(&message, 0, sizeof(message));
    if (v7_read(reunix_session_reply_fd, &reply, sizeof(reply)) != (int)sizeof(reply)) {
        return false;
    }
    return reply == 1;
}
#endif

bool ude_platform_authenticate(const char *username, const char *password)
{
    if (username == NULL || username[0] == '\0' || password == NULL) {
        return false;
    }
#ifdef REUNIX_V7_TARGET
    if (reunix_session_auth_fd >= 0) {
        return session_request_authenticate(username, password);
    }
#endif
    return reunix_check_login(username, password) == 1;
}

int ude_platform_list_accounts(ude_account_entry *accounts, int max_accounts)
{
    struct reunix_account stored[UDE_PLATFORM_MAX_ACCOUNTS];
    int limit = max_accounts;
    int count;

    if (accounts == NULL || max_accounts <= 0) {
        return 0;
    }
    if (limit > UDE_PLATFORM_MAX_ACCOUNTS) {
        limit = UDE_PLATFORM_MAX_ACCOUNTS;
    }
    count = reunix_list_accounts(stored, limit);
    for (int index = 0; index < count; index++) {
        snprintf(accounts[index].username, sizeof(accounts[index].username), "%s",
                 stored[index].name);
        accounts[index].is_admin = stored[index].uid == 0;
    }
    return count;
}

bool ude_platform_set_password(const char *username, const char *password)
{
    if (username == NULL || username[0] == '\0' || password == NULL ||
        password[0] == '\0') {
        return false;
    }
    return reunix_set_password(username, password) == 0;
}

bool ude_platform_create_account(const char *username, const char *password,
                                 bool is_admin)
{
    struct reunix_account stored[UDE_PLATFORM_MAX_ACCOUNTS];
    char home[UDE_PATH_CAPACITY];
    int count;
    int uid = 1000;

    if (username == NULL || username[0] == '\0' || password == NULL ||
        password[0] == '\0') {
        return false;
    }
    if (strchr(username, ':') != NULL || strchr(username, '/') != NULL) {
        return false;
    }
    count = reunix_list_accounts(stored, UDE_PLATFORM_MAX_ACCOUNTS);
    for (int index = 0; index < count; index++) {
        if (strcmp(stored[index].name, username) == 0) {
            return reunix_set_password(username, password) == 0;
        }
        if (stored[index].uid >= uid) {
            uid = stored[index].uid + 1;
        }
    }
    if (is_admin) {
        uid = 0;
    }
    if (uid == 0) {
        snprintf(home, sizeof(home), "%s", "/root");
    } else {
        snprintf(home, sizeof(home), "/home/%s", username);
    }
    if (reunix_add_account(username, uid, uid, home, "/bin/sh") != 0) {
        return false;
    }
    return reunix_set_password(username, password) == 0;
}
