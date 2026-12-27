/* ReUnix project code; not part of original Research Unix V7.
 * Guest test for the memory-disk (/dev/rmd0, char major 6) and ATA hard disk
 * (/dev/hd0, char major 4) drivers: successful reads/writes and EIO on
 * out-of-range block requests. */

#include "v7_sys.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define V7_EIO 5

static int failures = 0;

static void check(int cond, const char *what)
{
    if (cond) {
        printf("ok   %s\n", what);
    } else {
        printf("FAIL %s\n", what);
        failures++;
    }
}

int main(void)
{
    unsigned char pattern[512];
    unsigned char buffer[512];
    int fd;
    int n;
    int rc;
    int i;

    for (i = 0; i < 512; i++) {
        pattern[i] = (unsigned char)((i * 7) & 0xff);
    }
    memset(buffer, 0, sizeof(buffer));

    fd = v7_open("/dev/rmd0", V7_O_RDWR);
    check(fd >= 0, "open /dev/rmd0");
    if (fd >= 0) {
        n = (int)v7_write(fd, pattern, sizeof(pattern));
        printf("MDWRITE n=%d\n", n);
        check(n == 512, "write 512 bytes to /dev/rmd0");

        v7_lseek(fd, 0, 0);
        n = (int)v7_read(fd, buffer, sizeof(buffer));
        printf("MDREAD n=%d\n", n);
        check(n == 512, "read 512 bytes from /dev/rmd0");
        check(memcmp(pattern, buffer, sizeof(pattern)) == 0,
              "md0 write/read roundtrip matches");

        v7_errno = 0;
        v7_lseek(fd, 4096 * 512, 0);
        n = (int)v7_read(fd, buffer, sizeof(buffer));
        printf("MDOOR t n=%d errno=%d\n", n, v7_errno);
        check(n < 0 && v7_errno == V7_EIO, "md0 read past end returns EIO");
        v7_close(fd);
    }

    memset(buffer, 0, sizeof(buffer));
    fd = v7_open("/dev/hd0", V7_O_RDONLY);
    check(fd >= 0, "open /dev/hd0");
    if (fd >= 0) {
        n = (int)v7_read(fd, buffer, sizeof(buffer));
        printf("HDREAD n=%d first=%02x\n", n, buffer[0]);
        check(n == 512, "read 512 bytes from /dev/hd0");
        v7_close(fd);
    }

    memset(buffer, 0, sizeof(buffer));
    fd = v7_open("/dev/rhd0a", V7_O_RDONLY);
    check(fd >= 0, "open /dev/rhd0a");
    if (fd >= 0) {
        n = (int)v7_read(fd, buffer, sizeof(buffer));
        printf("HDAREAD n=%d first=%02x\n", n, buffer[0]);
        check(n == 512, "read 512 bytes from /dev/rhd0a");

        v7_errno = 0;
        v7_lseek(fd, 10000 * 512, 0);
        n = (int)v7_read(fd, buffer, sizeof(buffer));
        printf("HDA_OOR n=%d errno=%d\n", n, v7_errno);
        check(n < 0 && v7_errno == V7_EIO, "hd0a read past pseudo-partition returns EIO");
        v7_close(fd);
    }

    /* Boundary and error-injection coverage. */
    {
        unsigned char small[102];
        int i;

        for (i = 0; i < 102; i++) {
            small[i] = (unsigned char)(0x40 + (i & 0x1f));
        }

        fd = v7_open("/dev/rmd0", V7_O_RDWR);
        check(fd >= 0, "reopen /dev/rmd0 for boundary tests");
        if (fd >= 0) {
            /* Truncated read returns only the requested bytes. */
            v7_lseek(fd, 0, 0);
            memset(buffer, 0, sizeof(buffer));
            n = (int)v7_read(fd, buffer, 100);
            printf("MD_TRUNC_READ n=%d\n", n);
            check(n == 100 && buffer[0] == pattern[0] && buffer[99] == pattern[99],
                  "truncated 100-byte read matches pattern");

            /* Partial block write: raw V7 block devices address whole
             * blocks, so a 100-byte write at offset 0 updates only the first
             * 100 bytes of block 0 and leaves byte 100 intact. */
            v7_lseek(fd, 0, 0);
            n = (int)v7_write(fd, small, 100);
            printf("MD_PARTIAL_WRITE n=%d\n", n);
            check(n == 100, "partial 100-byte write succeeds");
            memset(buffer, 0, sizeof(buffer));
            v7_lseek(fd, 0, 0);
            n = (int)v7_read(fd, buffer, 100);
            check(n == 100 && memcmp(buffer, small, 100) == 0,
                  "partial write roundtrip matches");
            memset(buffer, 0, sizeof(buffer));
            v7_lseek(fd, 0, 0);
            n = (int)v7_read(fd, buffer, 100);
            check(n == 100 && buffer[99] == small[99],
                  "partial readback matches written bytes");

            /* Write the final block, then attempt a write crossing the end. */
            v7_lseek(fd, 4095 * 512, 0);
            n = (int)v7_write(fd, pattern, 512);
            printf("MD_LAST_BLOCK n=%d\n", n);
            check(n == 512, "write to the final md0 block succeeds");
            v7_errno = 0;
            v7_lseek(fd, 4095 * 512, 0);
            n = (int)v7_write(fd, pattern, 1024);
            printf("MD_WRITE_CROSS n=%d errno=%d\n", n, v7_errno);
            check(n < 0 && v7_errno == V7_EIO, "write crossing md0 end returns EIO");
            memset(buffer, 0, sizeof(buffer));
            v7_lseek(fd, 4095 * 512, 0);
            n = (int)v7_read(fd, buffer, 512);
            check(n == 512 && memcmp(buffer, pattern, 512) == 0,
                  "failed crossing write leaves final block intact");

            /* Read at exactly the end and at the max seek offset. */
            v7_errno = 0;
            v7_lseek(fd, 4096 * 512, 0);
            n = (int)v7_read(fd, buffer, 512);
            printf("MD_READ_END n=%d errno=%d\n", n, v7_errno);
            check(n < 0 && v7_errno == V7_EIO, "read at md0 end returns EIO");

            v7_errno = 0;
            v7_lseek(fd, 0x7fffffff, 0);
            n = (int)v7_read(fd, buffer, 512);
            printf("MD_READ_FAR n=%d errno=%d\n", n, v7_errno);
            check(n < 0 && v7_errno == V7_EIO, "read at max offset returns EIO");
            v7_close(fd);
        }

        /* Missing partition entry: char major 4, unused partition slot 5. */
        v7_unlink("/tmp_misspart");
        rc = v7_mknod("/tmp_misspart", 020666, (4 << 8) | 050);
        printf("MKNOD miss rc=%d errno=%d\n", rc, v7_errno);
        check(rc == 0, "mknod missing-partition device node");
        if (rc == 0) {
            fd = v7_open("/tmp_misspart", V7_O_RDONLY);
            check(fd >= 0, "open missing partition succeeds");
            if (fd >= 0) {
                v7_errno = 0;
                n = (int)v7_read(fd, buffer, 512);
                printf("MISS_PART n=%d errno=%d\n", n, v7_errno);
                check(n < 0 && v7_errno == V7_EIO,
                      "read from missing partition returns EIO");
                v7_close(fd);
            }
            v7_unlink("/tmp_misspart");
        }

        /* Write crossing the end of partition a is rejected before I/O. */
        fd = v7_open("/dev/rhd0a", V7_O_RDWR);
        check(fd >= 0, "open /dev/rhd0a read-write");
        if (fd >= 0) {
            v7_errno = 0;
            v7_lseek(fd, 9999 * 512, 0);
            n = (int)v7_write(fd, pattern, 1024);
            printf("HDA_WRITE_CROSS n=%d errno=%d\n", n, v7_errno);
            check(n < 0 && v7_errno == V7_EIO,
                  "write crossing hd0a end returns EIO");
            v7_close(fd);
        }
    }

    if (failures == 0) {
        printf("REUNIX_DRV_DISK_OK\n");
        return 0;
    }
    printf("REUNIX_DRV_DISK_FAIL failures=%d\n", failures);
    return 1;
}
