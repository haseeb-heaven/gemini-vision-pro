/* ReUnix project code; not part of original Research Unix V7. */
/* Clean-room C11 implementation of rmdir(1) with V7 unlink semantics. */

#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <v7_sys.h>

static const char *rmdir_error_text(int error_number)
{
    switch (error_number) {
    case EEXIST:
        return "Directory not empty";
    case ENOENT:
        return "No such file or directory";
    case ENOTDIR:
        return "Not a directory";
    case EACCES:
        return "Permission denied";
    case EBUSY:
        return "Directory busy";
    case EPERM:
        return "Operation not permitted";
    default:
        return "cannot remove";
    }
}

int main(int argc, char **argv)
{
    int status = 0;
    int i;

    if (argc < 2) {
        fprintf(stderr, "rmdir: missing operand\n");
        return 1;
    }
    for (i = 1; i < argc; i++) {
        if (v7_unlink(argv[i]) < 0) {
            fprintf(stderr, "rmdir: %s: %s\n", argv[i], rmdir_error_text(v7_errno));
            status = 1;
        }
    }
    return status;
}
