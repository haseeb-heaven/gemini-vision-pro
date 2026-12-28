/* ReUnix project code; not part of original Research Unix V7.
 * Small IA-32 guest probe used by tests/security/sec_issue574 to check
 * setuid/setgid exec semantics and supplementary group inheritance.
 * V7 getuid()/getgid() return the real id in the primary return register and
 * the effective id in the secondary register; an inline syscall reads both. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <v7_sys.h>

static void raw_ids(int syscall_number, int *primary, int *secondary)
{
    int first;
    int second;

    __asm__ volatile("int $0x30"
                     : "=a"(first), "=d"(second)
                     : "a"(syscall_number));
    *primary = first;
    *secondary = second;
}

int main(int argc, char **argv)
{
    int gids[16];
    int count = v7_getgroups(16, gids);
    int ruid = 0, euid = 0, rgid = 0, egid = 0;
    int i;

    raw_ids(24, &ruid, &euid);
    raw_ids(47, &rgid, &egid);
    printf("SEC_PROBE uid=%d euid=%d gid=%d egid=%d ngroups=%d",
           ruid, euid, rgid, egid, count);
    for (i = 0; i < count; i++) {
        printf(" g=%d", gids[i]);
    }
    printf("\n");
    if (argc >= 4 && strcmp(argv[1], "ids") == 0) {
        int expect_euid = atoi(argv[2]);
        int expect_egid = atoi(argv[3]);
        if (euid == expect_euid && egid == expect_egid) {
            return 0;
        }
        printf("SEC_PROBE mismatch expected euid=%d egid=%d\n", expect_euid, expect_egid);
        return 7;
    }
    if (argc >= 3 && strcmp(argv[1], "groups") == 0) {
        int expect_group = atoi(argv[2]);
        for (i = 0; i < count; i++) {
            if (gids[i] == expect_group) {
                return 0;
            }
        }
        printf("SEC_PROBE missing group %d\n", expect_group);
        return 8;
    }
    return 0;
}
