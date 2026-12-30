/* ReUnix project code; not part of original Research Unix V7. */
#ifndef _TRUEUNIX_PWD_H
#define _TRUEUNIX_PWD_H

#include <sys/types.h>
#include <stddef.h>

struct passwd {
    char *pw_name;
    char *pw_passwd;
    uid_t pw_uid;
    gid_t pw_gid;
    char *pw_gecos;
    char *pw_dir;
    char *pw_shell;
};

struct passwd *getpwnam(const char *name);
struct passwd *getpwuid(uid_t uid);
int getpwuid_r(uid_t uid, struct passwd *entry, char *buffer, size_t buffer_size, struct passwd **result);
char *getlogin(void);
void setpwent(void);
void endpwent(void);
struct passwd *getpwent(void);

int getpwnam_r(const char *name, struct passwd *entry, char *buffer, size_t buffer_size, struct passwd **result);
#endif
