/* ReUnix project code; not part of original AT&T Unix.
 * Raise RLIMIT_FSIZE and concatenate files. UnixWare 1.0 login shells default
 * to an 8 MiB file limit (16384 blocks), which the static marco binary
 * exceeds; this helper lifts the limit before writing the reassembled binary. */

#include <stdio.h>
#include <sys/resource.h>

int main(int argc, char **argv)
{
    struct rlimit rl;
    FILE *out;
    int i;

    if (argc < 3)
        return 2;
    rl.rlim_cur = 0x40000000U;
    rl.rlim_max = 0x40000000U;
    if (setrlimit(RLIMIT_FSIZE, &rl) != 0)
        return 3;
    out = fopen(argv[1], "wb");
    if (out == NULL)
        return 4;
    for (i = 2; i < argc; i++) {
        FILE *in = fopen(argv[i], "rb");
        char buf[8192];
        size_t n;

        if (in == NULL) {
            fclose(out);
            return 5;
        }
        while ((n = fread(buf, 1, sizeof(buf), in)) > 0) {
            if (fwrite(buf, 1, n, out) != n) {
                fclose(in);
                fclose(out);
                return 6;
            }
        }
        fclose(in);
    }
    if (fclose(out) != 0)
        return 7;
    return 0;
}
