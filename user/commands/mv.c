/* ReUnix project code; not part of original Research Unix V7. */
/* Clean-room C11 implementation of mv(1) with the POSIX -f option. */

#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static const char *path_basename(const char *path)
{
    const char *base = path;
    size_t len = strlen(path);

    while (len > 1 && path[len - 1] == '/') {
        len--;
    }
    for (size_t i = 0; i < len; i++) {
        if (path[i] == '/') {
            base = path + i + 1;
        }
    }
    return base;
}

static int copy_and_remove(const char *src, const char *dst, int force)
{
    struct stat src_st;
    char buffer[4096];
    int in;
    int out;
    ssize_t got;
    int status = 0;

    if (stat(src, &src_st) != 0) {
        fprintf(stderr, "mv: cannot stat %s\n", src);
        return 1;
    }
    if (S_ISDIR(src_st.st_mode)) {
        fprintf(stderr, "mv: cannot move directory %s\n", src);
        return 1;
    }
    in = open(src, O_RDONLY);
    if (in < 0) {
        fprintf(stderr, "mv: cannot open %s\n", src);
        return 1;
    }
    out = open(dst, O_WRONLY | O_CREAT | O_TRUNC, 0666);
    if (out < 0 && force) {
        (void)unlink(dst);
        out = open(dst, O_WRONLY | O_CREAT | O_TRUNC, 0666);
    }
    if (out < 0) {
        fprintf(stderr, "mv: cannot create %s\n", dst);
        close(in);
        return 1;
    }
    while ((got = read(in, buffer, sizeof(buffer))) > 0) {
        ssize_t written = 0;
        while (written < got) {
            ssize_t n = write(out, buffer + written, (size_t)(got - written));
            if (n <= 0) {
                fprintf(stderr, "mv: write error on %s\n", dst);
                status = 1;
                break;
            }
            written += n;
        }
        if (status != 0) {
            break;
        }
    }
    if (got < 0) {
        fprintf(stderr, "mv: read error on %s\n", src);
        status = 1;
    }
    close(in);
    if (close(out) != 0) {
        status = 1;
    }
    if (status == 0) {
        (void)chmod(dst, src_st.st_mode & 07777);
        if (unlink(src) != 0) {
            fprintf(stderr, "mv: cannot remove %s\n", src);
            status = 1;
        }
    }
    return status;
}

static int move_one(const char *src, const char *dst, int force)
{
    struct stat src_st;
    struct stat dst_st;

    if (stat(src, &src_st) != 0) {
        fprintf(stderr, "mv: cannot stat %s\n", src);
        return 1;
    }
    if (stat(dst, &dst_st) == 0) {
        if (dst_st.st_dev == src_st.st_dev && dst_st.st_ino == src_st.st_ino) {
            return 0;
        }
        /* The guest rename() shim is link + unlink, which cannot replace an
         * existing target, so remove it first as POSIX mv overwrites by default. */
        if (!S_ISDIR(dst_st.st_mode)) {
            if (unlink(dst) != 0 && !force) {
                fprintf(stderr, "mv: cannot remove %s\n", dst);
                return 1;
            }
        }
    }
    if (rename(src, dst) == 0) {
        return 0;
    }
    return copy_and_remove(src, dst, force);
}

int main(int argc, char **argv)
{
    int force = 0;
    int argi = 1;
    int source_count;
    struct stat dst_st;
    int dst_is_dir = 0;
    int status = 0;

    while (argi < argc && argv[argi][0] == '-' && argv[argi][1] != '\0') {
        if (strcmp(argv[argi], "--") == 0) {
            argi++;
            break;
        }
        if (strcmp(argv[argi], "-f") == 0) {
            force = 1;
            argi++;
            continue;
        }
        fprintf(stderr, "mv: invalid option %s\n", argv[argi]);
        return 1;
    }

    source_count = argc - argi - 1;
    if (source_count < 1) {
        fprintf(stderr, "usage: mv [-f] source ... target\n");
        return 1;
    }
    if (stat(argv[argc - 1], &dst_st) == 0 && S_ISDIR(dst_st.st_mode)) {
        dst_is_dir = 1;
    }
    if (source_count > 1 && !dst_is_dir) {
        fprintf(stderr, "mv: target %s is not a directory\n", argv[argc - 1]);
        return 1;
    }

    for (int i = argi; i < argc - 1; i++) {
        char target[512];
        const char *dst;

        if (dst_is_dir) {
            const char *base = path_basename(argv[i]);
            size_t dlen = strlen(argv[argc - 1]);
            size_t blen = strlen(base);
            if (dlen + 1 + blen + 1 > sizeof(target)) {
                fprintf(stderr, "mv: path too long\n");
                status = 1;
                continue;
            }
            memcpy(target, argv[argc - 1], dlen);
            target[dlen] = '/';
            memcpy(target + dlen + 1, base, blen + 1);
            dst = target;
        } else {
            dst = argv[argc - 1];
        }
        if (move_one(argv[i], dst, force) != 0) {
            status = 1;
        }
    }
    return status;
}
