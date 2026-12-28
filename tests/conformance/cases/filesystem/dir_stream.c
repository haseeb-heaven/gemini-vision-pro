/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>

static int count_named(const char *dir)
{
    DIR *d = opendir(dir);
    struct dirent *de;
    int count = 0;
    if (d == NULL) return -1;
    while ((de = readdir(d)) != NULL) {
        if (strcmp(de->d_name, ".") != 0 && strcmp(de->d_name, "..") != 0)
            count++;
    }
    closedir(d);
    return count;
}

int main(void)
{
    DIR *d;
    struct dirent *de;
    int i;
    int seen = 0;
    int fd;

    mkdir("/tmp/cf_dirst", 0755);
    for (i = 0; i < 3; i++) {
        char path[32];
        snprintf(path, sizeof(path), "/tmp/cf_dirst/f%d", i);
        unlink(path);
        fd = open(path, O_CREAT | O_RDWR, 0644);
        if (fd >= 0) close(fd);
    }
    d = opendir("/tmp/cf_dirst");
    CONF_CHECK(d != NULL, "opendir");
    if (d != NULL) {
        while ((de = readdir(d)) != NULL)
            seen++;
        rewinddir(d);
        while ((de = readdir(d)) != NULL) {
            if (strcmp(de->d_name, "f1") == 0)
                break;
        }
        CONF_CHECK(de != NULL, "rewinddir rereads entries");
        closedir(d);
    }
    CONF_CHECK(count_named("/tmp/cf_dirst") == 3, "three files visible");
    for (i = 0; i < 3; i++) {
        char path[32];
        snprintf(path, sizeof(path), "/tmp/cf_dirst/f%d", i);
        unlink(path);
    }
    rmdir("/tmp/cf_dirst");
    return conf_finish();
}
