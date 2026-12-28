/* ReUnix project code; not part of original Research Unix V7. */
/* Authenticated console login for ReUnix V7 userland. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__STDC_HOSTED__) && __STDC_HOSTED__ == 0
#include <v7_sys.h>
#define platform_write(fd, buf, len) v7_write((fd), (buf), (len))
#define platform_read(fd, buf, len) v7_read((fd), (buf), (len))
#define platform_ioctl(fd, req, arg) v7_ioctl((fd), (req), (arg))
#define platform_setgid(gid) v7_setgid(gid)
#define platform_setuid(uid) v7_setuid(uid)
#define platform_setgroups(count, list) v7_setgroups((count), (list))
#define platform_getuid() v7_getuid()
#define platform_getgid() v7_getgid()
#define platform_getpid() v7_getpid()
#define platform_creat(path, mode) v7_creat((path), (mode))
#define platform_chdir(path) v7_chdir(path)
#define platform_exec(path, argv, envp) v7_execve((path), (argv), (envp))
#define platform_exit(status) v7_exit(status)
#define platform_now() ((int)v7_time(NULL))
#else
#include <fcntl.h>
#include <grp.h>
#include <time.h>
#include <unistd.h>
#define platform_write(fd, buf, len) ((int)write((fd), (buf), (len)))
#define platform_read(fd, buf, len) ((int)read((fd), (buf), (len)))
#define platform_ioctl(fd, req, arg) ioctl((fd), (req), (arg))
#define platform_setgid(gid) setgid((gid_t)(gid))
#define platform_setuid(uid) setuid((uid_t)(uid))
#define platform_setgroups(count, list) setgroups((size_t)(count), (const gid_t *)(list))
#define platform_getuid() ((int)getuid())
#define platform_getgid() ((int)getgid())
#define platform_getpid() ((int)getpid())
#define platform_creat(path, mode) creat((path), (mode_t)(mode))
#define platform_chdir(path) chdir(path)
#define platform_exec(path, argv, envp) execve((path), (argv), (envp))
#define platform_exit(status) _exit(status)
#define platform_now() ((int)time(NULL))
#endif

#include <v7_auth.h>

#define LOGIN_MAX_ATTEMPTS 3
#define LOGIN_GROUP_MAX 16
#define LOGIN_NAME_MAX 32
#define LOGIN_PASSWORD_MAX 64

/* V7 tty ioctl interface (kernel/h/tty.h: struct ttiocb). */
struct v7_ttiocb {
    char ispeed;
    char ospeed;
    char erase;
    char kill;
    int flags;
};

#define V7_TIOCGETP (('t' << 8) | 8)
#define V7_TIOCSETN (('t' << 8) | 10)
#define V7_ECHO 010

static void write_text(const char *text)
{
    (void)platform_write(1, text, strlen(text));
}

static int read_line(char *buffer, size_t capacity)
{
    size_t length = 0;
    char ch;

    while (platform_read(0, &ch, 1) == 1) {
        if (ch == '\r') {
            continue;
        }
        if (ch == '\n') {
            break;
        }
        if (length + 1 < capacity) {
            buffer[length++] = ch;
        }
    }
    buffer[length] = '\0';
    return (int)length;
}

static int read_password(char *buffer, size_t capacity)
{
    struct v7_ttiocb modes;
    int have_modes = platform_ioctl(0, V7_TIOCGETP, &modes) == 0;
    int length;

    if (have_modes) {
        modes.flags &= ~V7_ECHO;
        (void)platform_ioctl(0, V7_TIOCSETN, &modes);
    }
    length = read_line(buffer, capacity);
    if (have_modes) {
        modes.flags |= V7_ECHO;
        (void)platform_ioctl(0, V7_TIOCSETN, &modes);
    }
    write_text("\n");
    return length;
}

static void show_motd(void)
{
    FILE *motd = fopen("/etc/motd", "r");
    int ch;

    if (motd == NULL) {
        return;
    }
    while ((ch = fgetc(motd)) != EOF) {
        char c = (char)ch;
        (void)platform_write(1, &c, 1);
    }
    fclose(motd);
}

static const char *shell_basename(const char *path)
{
    const char *slash = strrchr(path, '/');

    return slash != NULL ? slash + 1 : path;
}

static void start_session(const char *username, const struct reunix_account *account)
{
    static char home_env[REUNIX_ACCOUNT_PATH_MAX + 8];
    static char user_env[REUNIX_ACCOUNT_NAME_MAX + 8];
    static char shell_env[REUNIX_ACCOUNT_PATH_MAX + 8];
    static char login_name[REUNIX_ACCOUNT_NAME_MAX + 2];
    static char path_env[] = "PATH=/bin:/usr/bin";
    static char term_env[] = "TERM=vt100";
    char *environment[7];
    char *arguments[3];
    const char *shell = account->shell[0] != '\0' ? account->shell : "/bin/sh";
    int supplementary[LOGIN_GROUP_MAX];
    int group_count;
    int have_home;

    group_count = reunix_group_membership(username, supplementary, LOGIN_GROUP_MAX);
    if (platform_setgroups(group_count, supplementary) != 0 ||
        platform_setgid(account->gid) != 0 ||
        platform_setuid(account->uid) != 0 ||
        platform_getuid() != account->uid ||
        platform_getgid() != account->gid) {
        write_text("login: cannot change user identity\n");
        platform_exit(1);
    }
    have_home = platform_chdir(account->home) == 0;
    if (!have_home) {
        (void)platform_chdir("/");
    }

    {
        char pid_text[24];
        int fd;
        int written = snprintf(pid_text, sizeof(pid_text), "%d\n", platform_getpid());
        if (written > 0) {
#if defined(__STDC_HOSTED__) && __STDC_HOSTED__ == 0
            (void)v7_unlink("/tmp/.reunix-session");
#else
            (void)unlink("/tmp/.reunix-session");
#endif
            fd = platform_creat("/tmp/.reunix-session", 0600);
            if (fd >= 0) {
                (void)platform_write(fd, pid_text, (size_t)written);
                /* No close helper is shared across hosted/freestanding here;
                 * closing avoids leaking the descriptor into the shell. */
#if defined(__STDC_HOSTED__) && __STDC_HOSTED__ == 0
                v7_close(fd);
#else
                close(fd);
#endif
            }
        }
    }

    snprintf(home_env, sizeof(home_env), "HOME=%s", account->home);
    snprintf(user_env, sizeof(user_env), "USER=%s", username);
    snprintf(shell_env, sizeof(shell_env), "SHELL=%s", shell);
    snprintf(login_name, sizeof(login_name), "%s%s",
             have_home ? "-" : "", shell_basename(shell));

    environment[0] = home_env;
    environment[1] = path_env;
    environment[2] = user_env;
    environment[3] = shell_env;
    environment[4] = term_env;
    environment[5] = NULL;
    arguments[0] = login_name;
    arguments[1] = NULL;
    arguments[2] = NULL;

    show_motd();
    (void)platform_exec(shell, arguments, environment);
    write_text("login: cannot execute shell\n");
    platform_exit(1);
}

static int change_expired_password(const char *username)
{
    static char first[LOGIN_PASSWORD_MAX];
    static char second[LOGIN_PASSWORD_MAX];
    int ok;

    write_text("Your password has expired.\n");
    write_text("New password: ");
    first[0] = '\0';
    (void)read_password(first, sizeof(first));
    if (first[0] == '\0') {
        write_text("login: empty password rejected\n");
        return 0;
    }
    write_text("Retype new password: ");
    second[0] = '\0';
    (void)read_password(second, sizeof(second));
    ok = strcmp(first, second) == 0 &&
         reunix_set_password(username, first) == 0;
    memset(first, 0, sizeof(first));
    memset(second, 0, sizeof(second));
    if (!ok) {
        write_text("login: password change failed\n");
        return 0;
    }
    write_text("login: password changed\n");
    return 1;
}

int main(int argc, char **argv)
{
    static char username[LOGIN_NAME_MAX];
    static char password[LOGIN_PASSWORD_MAX];
    struct reunix_account account;
    int attempts;

    (void)argc;
    (void)argv;

    if (platform_getuid() != 0) {
        write_text("login: must be started by root\n");
        return 1;
    }

    for (attempts = 0; attempts < LOGIN_MAX_ATTEMPTS; attempts++) {
        int retry_after = 0;
        int locked = 0;
        int now;

        username[0] = '\0';
        while (username[0] == '\0') {
            write_text("ReUnix login: ");
            if (read_line(username, sizeof(username)) == 0) {
                write_text("\n");
                return 1;
            }
        }
        write_text("Password: ");
        password[0] = '\0';
        (void)read_password(password, sizeof(password));

        now = platform_now();
        if (reunix_login_is_locked(username, now, &retry_after)) {
            char message[80];
            memset(password, 0, sizeof(password));
            snprintf(message, sizeof(message),
                     "login: account locked, try again in %d seconds\n",
                     retry_after);
            write_text(message);
            continue;
        }
        if (reunix_check_login(username, password) &&
            reunix_find_account(username, &account)) {
            memset(password, 0, sizeof(password));
            (void)reunix_login_clear_failures(username);
            if (reunix_password_expired(username, now)) {
                if (!change_expired_password(username)) {
                    write_text("Login incorrect\n");
                    continue;
                }
            }
            start_session(username, &account);
            return 0;
        }
        memset(password, 0, sizeof(password));
        if (reunix_find_account(username, &account) &&
            reunix_login_record_failure(username, now, &locked)) {
            if (locked) {
                char message[96];
                snprintf(message, sizeof(message),
                         "login: account locked for %d seconds\n",
                         REUNIX_AUTH_LOCK_SECONDS);
                write_text(message);
            }
        }
        write_text("Login incorrect\n");
    }
    return 1;
}
