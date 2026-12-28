/* ReUnix project code; not part of original Research Unix V7. */
/* passwd(1): change own password, or another account's as root. */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__STDC_HOSTED__) && __STDC_HOSTED__ == 0
#include <v7_sys.h>
#define platform_write(fd, buf, len) v7_write((fd), (buf), (len))
#define platform_read(fd, buf, len) v7_read((fd), (buf), (len))
#define platform_ioctl(fd, req, arg) v7_ioctl((fd), (req), (arg))
#define platform_getuid() v7_getuid()
#define platform_time() v7_time(NULL)
#define platform_getpid() v7_getpid()
#define platform_now() ((int)v7_time(NULL))
#else
#include <unistd.h>
#include <time.h>
#define platform_write(fd, buf, len) ((int)write((fd), (buf), (len)))
#define platform_read(fd, buf, len) ((int)read((fd), (buf), (len)))
#define platform_ioctl(fd, req, arg) ioctl((fd), (req), (arg))
#define platform_getuid() ((int)getuid())
#define platform_time() ((int32_t)time(NULL))
#define platform_getpid() ((int)getpid())
#define platform_now() ((int)time(NULL))
#endif

#include <v7_auth.h>

#define PASSWD_MAX_LENGTH 64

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

static void prompt_text(const char *prompt)
{
    write_text(prompt);
}

static void generate_salt(unsigned char salt[REUNIX_AUTH_SALT_BYTES])
{
    uint32_t state = (uint32_t)platform_time();
    uint32_t pid = (uint32_t)platform_getpid();
    size_t i;

    state ^= (uint32_t)((uintptr_t)&state);
    state ^= pid << 16;
    state += 0x9e3779b9U;
    for (i = 0; i < REUNIX_AUTH_SALT_BYTES; i++) {
        state = state * 1664525U + 1013904223U;
        salt[i] = (unsigned char)(state >> 24);
    }
}

static void usage(void)
{
    fprintf(stderr, "usage: passwd [-u] [-e] [-m days] [-M days] [name]\n");
}

int main(int argc, char **argv)
{
    struct reunix_account account;
    char username[REUNIX_ACCOUNT_NAME_MAX];
    char old_password[PASSWD_MAX_LENGTH + 1];
    char new_password[PASSWD_MAX_LENGTH + 1];
    char repeat_password[PASSWD_MAX_LENGTH + 1];
    char stored_hash[256];
    char new_hash[160];
    unsigned char salt[REUNIX_AUTH_SALT_BYTES];
    const char *target;
    int real_uid = platform_getuid();
    int is_root = real_uid == 0;
    int unlock = 0;
    int expire = 0;
    int min_days = -1;
    int max_days = -1;
    int argi = 1;
    int admin_only;

    while (argi < argc && argv[argi][0] == '-') {
        if (strcmp(argv[argi], "-u") == 0) {
            unlock = 1;
        } else if (strcmp(argv[argi], "-e") == 0) {
            expire = 1;
        } else if (strcmp(argv[argi], "-m") == 0 && argi + 1 < argc) {
            min_days = atoi(argv[++argi]);
        } else if (strcmp(argv[argi], "-M") == 0 && argi + 1 < argc) {
            max_days = atoi(argv[++argi]);
        } else {
            usage();
            return 1;
        }
        argi++;
    }
    if (argc - argi > 1) {
        usage();
        return 1;
    }
    admin_only = unlock || expire || min_days >= 0 || max_days >= 0;
    if (admin_only && !is_root) {
        fprintf(stderr, "passwd: only root may change account status\n");
        return 1;
    }
    if (min_days > REUNIX_AUTH_MAX_DAYS || max_days > REUNIX_AUTH_MAX_DAYS ||
        (min_days >= 0 && max_days >= 0 && max_days != 0 &&
         min_days > max_days)) {
        fprintf(stderr, "passwd: invalid aging days\n");
        return 1;
    }
    if (argi < argc) {
        if (!is_root) {
            fprintf(stderr, "passwd: only root may change another user's password\n");
            return 1;
        }
        target = argv[argi];
    } else if (is_root) {
        target = "root";
    } else {
        if (!reunix_find_account_uid(real_uid, &account)) {
            fprintf(stderr, "passwd: no account for uid %d\n", real_uid);
            return 1;
        }
        snprintf(username, sizeof(username), "%s", account.name);
        target = username;
    }
    if (!reunix_find_account(target, &account)) {
        fprintf(stderr, "passwd: user %s does not exist\n", target);
        return 1;
    }
    if (unlock) {
        (void)reunix_login_clear_failures(target);
        fprintf(stderr, "passwd: account unlocked for %s\n", target);
        return 0;
    }
    if (expire) {
        if (reunix_shadow_expire(target) != 0) {
            fprintf(stderr, "passwd: cannot update /etc/shadow\n");
            return 1;
        }
        fprintf(stderr, "passwd: password expired for %s\n", target);
        return 0;
    }
    if (min_days >= 0 || max_days >= 0) {
        struct reunix_shadow_status status;
        int new_min = min_days >= 0 ? min_days : 0;
        int new_max = max_days >= 0 ? max_days : REUNIX_AUTH_MAX_DAYS;

        if (reunix_shadow_status(target, &status)) {
            if (min_days < 0) {
                new_min = status.min_days;
            }
            if (max_days < 0) {
                new_max = status.max_days;
            }
        }
        if (reunix_shadow_set_aging(target, new_min, new_max) != 0) {
            fprintf(stderr, "passwd: invalid aging policy or shadow entry\n");
            return 1;
        }
        fprintf(stderr, "passwd: aging set for %s (min %d, max %d)\n",
                target, new_min, new_max);
        return 0;
    }
    if (!is_root) {
        if (!reunix_get_shadow_hash(target, stored_hash, sizeof(stored_hash))) {
            fprintf(stderr, "passwd: account %s has no shadow entry\n", target);
            return 1;
        }
        prompt_text("Current password: ");
        old_password[0] = '\0';
        (void)read_password(old_password, sizeof(old_password));
        if (!reunix_verify_password(old_password, stored_hash)) {
            memset(old_password, 0, sizeof(old_password));
            fprintf(stderr, "passwd: incorrect current password\n");
            return 1;
        }
        memset(old_password, 0, sizeof(old_password));
        if (!reunix_password_change_allowed(target, platform_now())) {
            fprintf(stderr, "passwd: password was changed too recently\n");
            return 1;
        }
    }
    prompt_text("New password: ");
    new_password[0] = '\0';
    (void)read_password(new_password, sizeof(new_password));
    if (new_password[0] == '\0') {
        fprintf(stderr, "passwd: empty password rejected\n");
        return 1;
    }
    if (strlen(new_password) > PASSWD_MAX_LENGTH) {
        fprintf(stderr, "passwd: password too long\n");
        return 1;
    }
    prompt_text("Retype new password: ");
    repeat_password[0] = '\0';
    (void)read_password(repeat_password, sizeof(repeat_password));
    if (strcmp(new_password, repeat_password) != 0) {
        memset(new_password, 0, sizeof(new_password));
        memset(repeat_password, 0, sizeof(repeat_password));
        fprintf(stderr, "passwd: passwords do not match\n");
        return 1;
    }
    generate_salt(salt);
    if (reunix_make_password_hash(new_password, salt, new_hash,
                                  sizeof(new_hash)) != 0) {
        memset(new_password, 0, sizeof(new_password));
        fprintf(stderr, "passwd: cannot compute password hash\n");
        return 1;
    }
    memset(new_password, 0, sizeof(new_password));
    memset(repeat_password, 0, sizeof(repeat_password));
    if (reunix_set_shadow_hash(target, new_hash) != 0) {
        fprintf(stderr, "passwd: cannot update /etc/shadow\n");
        return 1;
    }
    fprintf(stderr, "passwd: password updated for %s\n", target);
    return 0;
}
