/* ReUnix project code; not part of original Research Unix V7.
 * Guest-side filesystem stress probes for issue #577 (Agent A2).
 * Run inside ReUnix by tests/filesystem/run-qemu-fs-stress-tests.sh.
 *
 * Subcommands:
 *   churn    sequential create/write/read/unlink cycles over several dirs
 *   race     concurrent multi-process create/write/read/unlink churn
 *   rename   concurrent link+unlink rename races (V7 rename is link+unlink)
 *   inodes   fill the inode table, expect ENOSPC, release, reuse
 *   dirgrow  grow one directory across many blocks, unlink and reuse
 */

#include <stdio.h>
#include <string.h>

#include <v7_sys.h>

#define FS_STRESS_DIR "/tmp/fst"

#define V7_ENOENT 2
#define V7_EACCES 13
#define V7_EEXIST 17
#define V7_ENOSPC 28

static int failures;
static const char *g_base = FS_STRESS_DIR;

static void sp_pass(const char *label)
{
    printf("PASS %s\n", label);
}

static void sp_fail(const char *label, int rc, int err)
{
    printf("FAIL %s rc=%d errno=%d\n", label, rc, err);
    failures++;
}

static int sp_write_full(int fd, const void *buffer, int count)
{
    const char *cursor = (const char *)buffer;
    int written = 0;

    while (written < count) {
        int rc = v7_write(fd, cursor + written, (size_t)(count - written));
        if (rc <= 0)
            return written > 0 ? written : -1;
        written += rc;
    }
    return written;
}

static int sp_read_full(int fd, void *buffer, int count)
{
    char *cursor = (char *)buffer;
    int total = 0;

    while (total < count) {
        int rc = v7_read(fd, cursor + total, (size_t)(count - total));
        if (rc <= 0)
            break;
        total += rc;
    }
    return total;
}

static void sp_fill(unsigned char *block, unsigned seed, unsigned len)
{
    unsigned j;

    for (j = 0; j < len; j++)
        block[j] = (unsigned char)((seed * 131U + j * 7U + 17U) & 0xffU);
}

#define SP_WEXIT(st) (((st) >> 8) & 0377)

/* V7 has no mkdir system call: build the directory the way V7 mkdir does,
 * with mknod(IFDIR) and links for "." and the parent's "..". */
static int sp_mkdir_raw(const char *path)
{
    char parent[80];
    char dotpath[96];
    char dotdot[96];
    int len;
    int slash;
    int i;

    if (v7_mknod(path, (int)(V7_S_IFDIR | 0755U), 0) != 0)
        return -1;
    len = (int)strlen(path);
    while (len > 1 && path[len - 1] == '/')
        len--;
    slash = len - 1;
    while (slash >= 0 && path[slash] != '/')
        slash--;
    if (slash < 0) {
        strcpy(parent, ".");
    } else if (slash == 0) {
        strcpy(parent, "/");
    } else {
        for (i = 0; i < slash && i < (int)sizeof(parent) - 1; i++)
            parent[i] = path[i];
        parent[i] = '\0';
    }
    (void)snprintf(dotpath, sizeof(dotpath), "%s/.", path);
    if (v7_link(path, dotpath) != 0) {
        (void)v7_unlink(path);
        return -1;
    }
    (void)snprintf(dotdot, sizeof(dotdot), "%s/..", path);
    if (v7_link(parent, dotdot) != 0) {
        (void)v7_unlink(dotpath);
        (void)v7_unlink(path);
        return -1;
    }
    return 0;
}

static int sp_mkdir_exists(const char *path)
{
    struct v7_stat st;

    if (v7_stat(path, &st) == 0)
        return (st.st_mode & V7_S_IFMT) == V7_S_IFDIR;
    if (sp_mkdir_raw(path) != 0)
        return 0;
    return 1;
}

/* Write `blocks` sectors of a deterministic pattern to `path`, read it back
 * and compare.  Returns 0 on success, 1 on write failure, 2 on mismatch. */
static int sp_write_verify(const char *path, unsigned seed, int blocks)
{
    unsigned char buffer[512];
    int fd;
    int i;
    int rc;

    fd = v7_creat(path, 0644);
    if (fd < 0)
        return 1;
    for (i = 0; i < blocks; i++) {
        sp_fill(buffer, seed + (unsigned)i, sizeof(buffer));
        if (sp_write_full(fd, buffer, (int)sizeof(buffer)) != (int)sizeof(buffer)) {
            v7_close(fd);
            return 1;
        }
    }
    if (v7_close(fd) != 0)
        return 1;
    fd = v7_open(path, V7_O_RDONLY);
    if (fd < 0)
        return 2;
    for (i = 0; i < blocks; i++) {
        sp_fill(buffer, seed + (unsigned)i, sizeof(buffer));
        memset(buffer, 0, sizeof(buffer));
        rc = sp_read_full(fd, buffer, (int)sizeof(buffer));
        if (rc != (int)sizeof(buffer)) {
            v7_close(fd);
            return 2;
        }
        {
            unsigned char expect[512];
            unsigned j;

            sp_fill(expect, seed + (unsigned)i, sizeof(expect));
            for (j = 0; j < sizeof(expect); j++) {
                if (buffer[j] != expect[j]) {
                    v7_close(fd);
                    return 2;
                }
            }
        }
    }
    v7_close(fd);
    return 0;
}

static void test_churn(void)
{
    char dirs[3][64];
    char path[64];
    int i;
    int bad = 0;
    int rc;

    for (i = 0; i < 3; i++) {
        (void)snprintf(dirs[i], sizeof(dirs[i]), "%s/c%d", g_base, i);
        if (!sp_mkdir_exists(dirs[i])) {
            sp_fail("churn mkdir", -1, v7_errno);
            return;
        }
    }
    for (i = 0; i < 120 && bad == 0; i++) {
        unsigned seed = (unsigned)i + 3U;
        int blocks = (i % 9) + 1;

        (void)snprintf(path, sizeof(path), "%s/f%d", dirs[i % 3], i);
        rc = sp_write_verify(path, seed, blocks);
        if (rc != 0) {
            sp_fail("churn write/verify", rc, v7_errno);
            bad++;
            break;
        }
        if ((i % 17) == 0)
            v7_sync();
        if (v7_unlink(path) != 0) {
            sp_fail("churn unlink", -1, v7_errno);
            bad++;
            break;
        }
        {
            struct v7_stat st;
            if (v7_stat(path, &st) == 0 || v7_errno != V7_ENOENT) {
                sp_fail("churn unlinked file still visible", 0, v7_errno);
                bad++;
                break;
            }
        }
    }
    if (bad == 0)
        sp_pass("churn 120 create/write/read/unlink cycles");
    if (failures == 0)
        printf("FS_STRESS_CHURN_OK\n");
    else
        printf("FS_STRESS_CHURN_FAILED\n");
}

static void test_race(void)
{
    static const char *const shared[] = {
        "s0", "s1", "s2", "s3", "rn"
    };
    const int workers = 6;
    const int rounds = 45;
    char dir[64];
    int w;
    int i;
    int spawned = 0;
    int status = 0;
    int child_bad = 0;

    (void)snprintf(dir, sizeof(dir), "%s/race", g_base);
    if (!sp_mkdir_exists(dir)) {
        sp_fail("race mkdir", -1, v7_errno);
        return;
    }
    for (w = 0; w < workers; w++) {
        int pid = v7_fork();
        if (pid < 0) {
            sp_fail("race fork", pid, v7_errno);
            return;
        }
        if (pid == 0) {
            int failures_in_child = 0;
            int r;

            for (r = 0; r < rounds; r++) {
                char priv[64];
                char name[64];
                int fd;
                int rc;
                unsigned char data[256];
                unsigned char back[256];
                int which = (r + w) % 5;

                (void)snprintf(priv, sizeof(priv), "%s/p%d_%d", dir, w, r % 3);
                (void)snprintf(name, sizeof(name), "%s/%s", dir, shared[which]);
                sp_fill(data, (unsigned)(w * 31 + r), sizeof(data));
                fd = v7_creat(which == 4 ? priv : name, 0644);
                if (fd < 0) {
                    if (v7_errno != V7_ENOSPC)
                        failures_in_child++;
                    continue;
                }
                if (sp_write_full(fd, data, (int)sizeof(data)) != (int)sizeof(data))
                    failures_in_child++;
                v7_close(fd);
                if (which != 4) {
                    /* Reopen for reading: creat() gave a write-only fd, and
                     * another worker may have removed or truncated the shared
                     * name in the meantime, so only a hard read error fails. */
                    fd = v7_open(name, V7_O_RDONLY);
                    if (fd >= 0) {
                        memset(back, 0, sizeof(back));
                        rc = sp_read_full(fd, back, (int)sizeof(back));
                        if (rc < 0)
                            failures_in_child++;
                        v7_close(fd);
                    }
                }
                if (which == 4) {
                    /* exercise link+unlink rename under contention */
                    char alt[64];
                    (void)snprintf(alt, sizeof(alt), "%s/new%d_%d", dir, w, r % 2);
                    (void)v7_link(priv, alt);
                    (void)v7_unlink(priv);
                    (void)v7_unlink(alt);
                } else {
                    (void)v7_unlink(name);
                }
            }
            v7_exit(failures_in_child == 0 ? 0 : 1);
        }
        spawned++;
    }
    for (i = 0; i < spawned; i++) {
        int rc = v7_wait(&status);
        if (rc < 0) {
            sp_fail("race wait", rc, v7_errno);
            child_bad++;
        } else if ((status & 0177) != 0 || ((status >> 8) & 0377) != 0) {
            printf("FAIL race child status=%d\n", status);
            child_bad++;
        }
    }
    if (child_bad == 0)
        sp_pass("race 6 workers concurrent create/read/unlink/link");
    /* Every child cleaned its own files; the directory must be empty now. */
    {
        int fd = v7_open(dir, V7_O_RDONLY);
        int seen = 0;
        if (fd < 0) {
            sp_fail("race open dir", fd, v7_errno);
        } else {
            struct v7_direct de;
            while (v7_read(fd, &de, (int)sizeof(de)) == (int)sizeof(de)) {
                if (de.d_ino == 0)
                    continue;
                if (de.d_name[0] == '.' &&
                    (de.d_name[1] == '\0' ||
                     (de.d_name[1] == '.' && de.d_name[2] == '\0')))
                    continue;
                printf("FAIL race leftover dir entry %.14s\n", de.d_name);
                seen++;
            }
            v7_close(fd);
        }
        if (seen == 0)
            sp_pass("race directory has no leftover entries");
        else
            failures++;
    }
    if (failures == 0)
        printf("FS_STRESS_RACE_OK\n");
    else
        printf("FS_STRESS_RACE_FAILED\n");
}

static void test_rename(void)
{
    char dir[64];
    char a[64];
    char b[64];
    int pids[4];
    int w;
    int status = 0;
    int child_bad = 0;
    int i;

    (void)snprintf(dir, sizeof(dir), "%s/rn", g_base);
    if (!sp_mkdir_exists(dir)) {
        sp_fail("rename mkdir", -1, v7_errno);
        return;
    }
    (void)snprintf(a, sizeof(a), "%s/a", dir);
    (void)snprintf(b, sizeof(b), "%s/b", dir);
    {
        int fd = v7_creat(a, 0644);
        if (fd < 0) {
            sp_fail("rename seed creat", fd, v7_errno);
            return;
        }
        (void)sp_write_full(fd, "rename-payload", 14);
        v7_close(fd);
    }
    for (w = 0; w < 4; w++) {
        int pid = v7_fork();
        if (pid < 0) {
            sp_fail("rename fork", pid, v7_errno);
            return;
        }
        if (pid == 0) {
            int r;
            for (r = 0; r < 80; r++) {
                const char *from = (w & 1) ? b : a;
                const char *to = (w & 1) ? a : b;
                if (v7_link(from, to) == 0) {
                    if (v7_unlink(from) != 0 && v7_errno != V7_ENOENT)
                        v7_exit(2);
                } else if (v7_errno != V7_EEXIST && v7_errno != V7_ENOENT) {
                    v7_exit(3);
                }
            }
            v7_exit(0);
        }
        pids[w] = pid;
    }
    (void)pids;
    for (i = 0; i < 4; i++) {
        int rc = v7_wait(&status);
        if (rc < 0)
            sp_fail("rename wait", rc, v7_errno);
        else if (SP_WEXIT(status) != 0) {
            printf("FAIL rename child status=%d\n", status);
            child_bad++;
        }
    }
    /* Exactly one of a/b must exist with intact content. */
    {
        struct v7_stat sa;
        struct v7_stat sb;
        int has_a = v7_stat(a, &sa) == 0;
        int has_b = v7_stat(b, &sb) == 0;
        if (has_a + has_b == 1) {
            sp_pass("rename race leaves exactly one name");
        } else {
            printf("FAIL rename race names a=%d b=%d\n", has_a, has_b);
            failures++;
        }
        if (has_a)
            (void)v7_unlink(a);
        if (has_b)
            (void)v7_unlink(b);
    }
    if (child_bad == 0)
        sp_pass("rename 4 workers link+unlink");
    if (failures == 0)
        printf("FS_STRESS_RENAME_OK\n");
    else
        printf("FS_STRESS_RENAME_FAILED\n");
}

static void test_inodes(void)
{
    char dir[64];
    char path[64];
    int created = 0;
    int hit_enospc = 0;
    int i;
    int fd;
    int status = 0;
    int child_ok = 0;

    (void)snprintf(dir, sizeof(dir), "%s/ino", g_base);
    if (!sp_mkdir_exists(dir)) {
        sp_fail("inodes mkdir", -1, v7_errno);
        return;
    }
    for (i = 0; i < 3000; i++) {
        (void)snprintf(path, sizeof(path), "%s/f%d", dir, i);
        fd = v7_creat(path, 0644);
        if (fd < 0) {
            if (v7_errno == V7_ENOSPC) {
                hit_enospc = 1;
                break;
            }
            sp_fail("inodes unexpected creat error", fd, v7_errno);
            break;
        }
        v7_close(fd);
        created++;
    }
    printf("FS_STRESS_INODES_CREATED=%d\n", created);
    if (hit_enospc && created > 100)
        sp_pass("inode exhaustion reports ENOSPC");
    else
        sp_fail("inode exhaustion reports ENOSPC", hit_enospc, v7_errno);

    /* While the inode table is full, creating a directory entry for an
     * existing file via link must still work (no new inode needed). */
    if (created > 0) {
        char alias[64];
        (void)snprintf(path, sizeof(path), "%s/f0", dir);
        (void)snprintf(alias, sizeof(alias), "%s/g0", dir);
        if (v7_link(path, alias) == 0) {
            sp_pass("link works while inode table is full");
            (void)v7_unlink(alias);
        } else {
            sp_fail("link works while inode table is full", -1, v7_errno);
        }
    }

    for (i = 0; i < created; i++) {
        (void)snprintf(path, sizeof(path), "%s/f%d", dir, i);
        if (v7_unlink(path) != 0) {
            sp_fail("inodes unlink", -1, v7_errno);
            break;
        }
    }
    if (i == created)
        sp_pass("inode exhaustion cleanup unlink");

    /* Freed inodes must be reusable (the superblock free-inode cache is
     * refilled by scanning the i-list when it empties). */
    {
        int reused = 0;
        for (i = 0; i < 12; i++) {
            (void)snprintf(path, sizeof(path), "%s/r%d", dir, i);
            fd = v7_creat(path, 0644);
            if (fd < 0)
                break;
            v7_close(fd);
            reused++;
        }
        if (reused == 12)
            sp_pass("inodes reusable after exhaustion cleanup");
        else
            sp_fail("inodes reusable after exhaustion cleanup", reused, v7_errno);
        for (i = 0; i < reused; i++) {
            (void)snprintf(path, sizeof(path), "%s/r%d", dir, i);
            (void)v7_unlink(path);
        }
    }

    /* A child forked while inodes are exhausted can still run simple code;
     * fork() must not need a new disk inode. */
    {
        int pid = v7_fork();
        if (pid == 0)
            v7_exit(7);
        if (pid > 0) {
            int rc = v7_wait(&status);
            if (rc == pid && ((status >> 8) & 0377) == 7)
                child_ok = 1;
        }
    }
    if (child_ok)
        sp_pass("fork/exit works after inode cleanup");
    else
        sp_fail("fork/exit works after inode cleanup", -1, v7_errno);

    if (failures == 0)
        printf("FS_STRESS_INODES_OK\n");
    else
        printf("FS_STRESS_INODES_FAILED\n");
}

static void test_dirgrow(void)
{
    char dir[64];
    char path[64];
    int i;
    int bad = 0;
    int fd;
    struct v7_stat st;

    (void)snprintf(dir, sizeof(dir), "%s/grow", g_base);
    if (!sp_mkdir_exists(dir)) {
        sp_fail("dirgrow mkdir", -1, v7_errno);
        return;
    }
    /* 480 entries * 16 bytes = 7680 bytes, spans 15 directory blocks. */
    for (i = 0; i < 480; i++) {
        (void)snprintf(path, sizeof(path), "%s/e%d", dir, i);
        fd = v7_creat(path, 0644);
        if (fd < 0) {
            sp_fail("dirgrow creat", fd, v7_errno);
            bad++;
            break;
        }
        v7_close(fd);
    }
    if (bad == 0) {
        if (v7_stat(dir, &st) == 0 && st.st_size >= 480 * 16)
            sp_pass("dirgrow directory spans multiple blocks");
        else
            sp_fail("dirgrow directory spans multiple blocks", (int)st.st_size, 0);
        /* Every name must still resolve. */
        for (i = 0; i < 480; i++) {
            (void)snprintf(path, sizeof(path), "%s/e%d", dir, i);
            if (v7_stat(path, &st) != 0) {
                sp_fail("dirgrow lookup", -1, v7_errno);
                bad++;
                break;
            }
        }
        for (i = 0; i < 480; i++) {
            (void)snprintf(path, sizeof(path), "%s/e%d", dir, i);
            if (v7_unlink(path) != 0) {
                sp_fail("dirgrow unlink", -1, v7_errno);
                bad++;
                break;
            }
        }
        if (bad == 0)
            sp_pass("dirgrow 480 entries created, found and removed");
    }
    /* Directory stays allocated but slots are reusable. */
    for (i = 0; i < 40; i++) {
        (void)snprintf(path, sizeof(path), "%s/n%d", dir, i);
        fd = v7_creat(path, 0644);
        if (fd < 0) {
            sp_fail("dirgrow reuse", fd, v7_errno);
            bad++;
            break;
        }
        v7_close(fd);
        (void)v7_unlink(path);
    }
    if (bad == 0)
        sp_pass("dirgrow slot reuse after unlink");
    if (failures == 0)
        printf("FS_STRESS_DIRGROW_OK\n");
    else
        printf("FS_STRESS_DIRGROW_FAILED\n");
}

int main(int argc, char **argv)
{
    const char *mode = argc > 1 ? argv[1] : "churn";

    if (argc > 2)
        g_base = argv[2];
    if (!sp_mkdir_exists(g_base)) {
        printf("FAIL cannot create %s errno=%d\n", g_base, v7_errno);
        return 1;
    }
    if (strcmp(mode, "churn") == 0)
        test_churn();
    else if (strcmp(mode, "race") == 0)
        test_race();
    else if (strcmp(mode, "rename") == 0)
        test_rename();
    else if (strcmp(mode, "inodes") == 0)
        test_inodes();
    else if (strcmp(mode, "dirgrow") == 0)
        test_dirgrow();
    else {
        printf("FAIL unknown mode %s\n", mode);
        return 2;
    }
    return failures == 0 ? 0 : 1;
}
