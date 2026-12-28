/* ReUnix project code; not part of original Research Unix V7. */
#ifndef _TRUEUNIX_DIRENT_H
#define _TRUEUNIX_DIRENT_H

#include <sys/types.h>

typedef struct __trueunix_dir DIR;

struct dirent {
    ino_t d_ino;
    char d_name[256];
};

DIR *opendir(const char *name);
struct dirent *readdir(DIR *dirp);
int closedir(DIR *dirp);
int scandir(const char *dirp, struct dirent ***namelist,
            int (*filter)(const struct dirent *),
            int (*compar)(const struct dirent **, const struct dirent **));
int alphasort(const struct dirent **a, const struct dirent **b);

void rewinddir(DIR *directory);
long telldir(DIR *directory);
void seekdir(DIR *directory, long offset);
DIR *fdopendir(int fd);
int dirfd(DIR *directory);
#endif
