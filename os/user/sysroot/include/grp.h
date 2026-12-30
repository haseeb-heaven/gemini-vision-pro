/* ReUnix project code; not part of original Research Unix V7. */
#ifndef _TRUEUNIX_GRP_H
#define _TRUEUNIX_GRP_H

#include <sys/types.h>

struct group {
    char *gr_name;
    char *gr_passwd;
    gid_t gr_gid;
    char **gr_mem;
};

struct group *getgrgid(gid_t gid);
struct group *getgrnam(const char *name);
int getgrgid_r(gid_t gid, struct group *entry, char *buffer, size_t buffer_size, struct group **result);
int getgrnam_r(const char *name, struct group *entry, char *buffer, size_t buffer_size, struct group **result);
int setgroups(size_t size, const gid_t *list);
int initgroups(const char *user, gid_t group);
void setgrent(void);
void endgrent(void);
struct group *getgrent(void);

int getgroups(int size, gid_t list[]);
#endif
