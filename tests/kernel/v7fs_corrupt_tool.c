/* ReUnix project code; not part of original Research Unix V7.
 * Test-only host tool that corrupts selected V7 filesystem structures
 * inside a copy of a disk image so the guest kernel fault handling can be
 * exercised.  It never touches an image unless the caller passes one. */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define V7_BSIZE 512U
#define V7_INOPB 8U
#define V7_NINDIR (V7_BSIZE / 4U)
#define V7_DIRSIZ 14U
#define V7_ROOTINO 2U
#define V7_SUPERB 1U
#define V7_NADDR 13U
#define V7_MBR_PTOFF 0x1beU
#define V7_MBR_PTID 0x72U
#define V7_MBR_MAGIC 0xaa55U
#define V7_PART_A_OFFSET 0U
#define V7_PART_E_OFFSET 42000U
#define V7_IFMT 0170000U
#define V7_IFDIR 0040000U

struct v7_filsys {
    uint16_t s_isize;
    uint16_t s_pad0;
    int32_t s_fsize;
    int16_t s_nfree;
    uint16_t s_pad1;
    int32_t s_free[50];
    int16_t s_ninode;
    uint16_t s_inode[100];
    int8_t s_flock;
    int8_t s_ilock;
    int8_t s_fmod;
    int8_t s_ronly;
    uint16_t s_pad2;
    int32_t s_time;
    int32_t s_tfree;
    uint16_t s_tinode;
    int16_t s_m;
    int16_t s_n;
    char s_fname[6];
    char s_fpack[6];
};

struct v7_dinode {
    uint16_t di_mode;
    int16_t di_nlink;
    int16_t di_uid;
    int16_t di_gid;
    int32_t di_size;
    uint8_t di_addr[40];
    int32_t di_atime;
    int32_t di_mtime;
    int32_t di_ctime;
};

struct v7_direct {
    uint16_t d_ino;
    char d_name[V7_DIRSIZ];
};

_Static_assert(sizeof(struct v7_dinode) == 64U, "dinode size");
_Static_assert(sizeof(struct v7_direct) == 16U, "direct size");

struct fs {
    FILE *f;
    uint32_t base_sector;
    struct v7_filsys sb;
};

static uint16_t rd16(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t rd32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void l3tol(int32_t *dst, const uint8_t *src, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        dst[i] = (int32_t)((uint32_t)src[i * 3U] |
                           ((uint32_t)src[i * 3U + 1U] << 8) |
                           ((uint32_t)src[i * 3U + 2U] << 16));
    }
}

static void ltol3(uint8_t *dst, const int32_t *src, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        uint32_t v = (uint32_t)src[i];
        dst[i * 3U] = (uint8_t)(v & 0xffU);
        dst[i * 3U + 1U] = (uint8_t)((v >> 8) & 0xffU);
        dst[i * 3U + 2U] = (uint8_t)((v >> 16) & 0xffU);
    }
}

static int read_block(const struct fs *fs, uint32_t blk, void *buf)
{
    uint64_t off = (uint64_t)(fs->base_sector + blk) * V7_BSIZE;

    if (fseeko(fs->f, (off_t)off, SEEK_SET) != 0)
        return -1;
    if (fread(buf, 1U, V7_BSIZE, fs->f) != V7_BSIZE)
        return -1;
    return 0;
}

static int write_block(struct fs *fs, uint32_t blk, const void *buf)
{
    uint64_t off = (uint64_t)(fs->base_sector + blk) * V7_BSIZE;

    if (fseeko(fs->f, (off_t)off, SEEK_SET) != 0)
        return -1;
    if (fwrite(buf, 1U, V7_BSIZE, fs->f) != V7_BSIZE)
        return -1;
    return 0;
}

static int open_fs(const char *path, const char *part, struct fs *fs)
{
    uint8_t mbr[V7_BSIZE];
    uint8_t sb[V7_BSIZE];
    uint32_t mbr_base = 0U;
    uint32_t pseudo_offset;

    if (strcmp(part, "a") == 0)
        pseudo_offset = V7_PART_A_OFFSET;
    else if (strcmp(part, "e") == 0)
        pseudo_offset = V7_PART_E_OFFSET;
    else {
        fprintf(stderr, "unknown partition '%s'\n", part);
        return -1;
    }

    memset(fs, 0, sizeof(*fs));
    fs->f = fopen(path, "r+b");
    if (fs->f == NULL) {
        fprintf(stderr, "cannot open %s: %s\n", path, strerror(errno));
        return -1;
    }
    if (fread(mbr, 1U, V7_BSIZE, fs->f) != V7_BSIZE) {
        fclose(fs->f);
        return -1;
    }
    if (rd16(mbr + 510U) == V7_MBR_MAGIC) {
        for (uint32_t i = 0U; i < 4U; i++) {
            const uint8_t *e = mbr + V7_MBR_PTOFF + i * 16U;
            if (e[4] == V7_MBR_PTID) {
                mbr_base = rd32(e + 8U);
                break;
            }
        }
    }
    fs->base_sector = mbr_base + pseudo_offset;
    if (read_block(fs, V7_SUPERB, sb) != 0) {
        fclose(fs->f);
        return -1;
    }
    memcpy(&fs->sb, sb, sizeof(fs->sb));
    return 0;
}

static void close_fs(struct fs *fs)
{
    if (fs->f != NULL)
        fclose(fs->f);
}

static int read_inode(const struct fs *fs, uint16_t ino, struct v7_dinode *out)
{
    uint8_t block[V7_BSIZE];
    uint32_t blk;
    uint32_t slot;

    if (ino < 1U)
        return -1;
    blk = (uint32_t)((ino + 15U) >> 3);
    slot = (uint32_t)((ino + 15U) & 7U);
    if (read_block(fs, blk, block) != 0)
        return -1;
    memcpy(out, block + slot * sizeof(struct v7_dinode), sizeof(*out));
    return 0;
}

static int write_inode(struct fs *fs, uint16_t ino, const struct v7_dinode *in)
{
    uint8_t block[V7_BSIZE];
    uint32_t blk;
    uint32_t slot;

    if (ino < 1U)
        return -1;
    blk = (uint32_t)((ino + 15U) >> 3);
    slot = (uint32_t)((ino + 15U) & 7U);
    if (read_block(fs, blk, block) != 0)
        return -1;
    memcpy(block + slot * sizeof(struct v7_dinode), in, sizeof(*in));
    return write_block(fs, blk, block);
}

static int32_t bmap(const struct fs *fs, const struct v7_dinode *din, uint32_t lbn)
{
    int32_t addrs[V7_NADDR];
    uint8_t buf[V7_BSIZE];
    int32_t entries[V7_NINDIR];

    l3tol(addrs, din->di_addr, V7_NADDR);
    if (lbn < 10U)
        return addrs[lbn];
    lbn -= 10U;
    if (lbn >= V7_NINDIR || addrs[10] <= 0)
        return 0;
    if (read_block(fs, (uint32_t)addrs[10], buf) != 0)
        return -1;
    memcpy(entries, buf, sizeof(entries));
    return entries[lbn];
}

static int find_entry(const struct fs *fs, uint16_t dirino, const char *name,
                      struct v7_direct *out_entry, uint32_t *out_block,
                      uint32_t *out_offset)
{
    struct v7_dinode din;
    uint32_t entries;
    char want[V7_DIRSIZ];

    if (read_inode(fs, dirino, &din) != 0)
        return -1;
    if ((din.di_mode & V7_IFMT) != V7_IFDIR)
        return -1;
    memset(want, 0, sizeof(want));
    strncpy(want, name, V7_DIRSIZ - 1U);
    entries = (uint32_t)din.di_size / sizeof(struct v7_direct);
    for (uint32_t idx = 0U; idx < entries; idx++) {
        uint32_t blk = idx / (V7_BSIZE / sizeof(struct v7_direct));
        uint32_t slot = idx % (V7_BSIZE / sizeof(struct v7_direct));
        uint8_t buf[V7_BSIZE];
        struct v7_direct ent;
        int32_t phys = bmap(fs, &din, blk);

        if (phys <= 0 || read_block(fs, (uint32_t)phys, buf) != 0)
            return -1;
        memcpy(&ent, buf + slot * sizeof(struct v7_direct), sizeof(ent));
        if (ent.d_ino != 0U && memcmp(ent.d_name, want, V7_DIRSIZ) == 0) {
            if (out_entry != NULL)
                *out_entry = ent;
            if (out_block != NULL)
                *out_block = (uint32_t)phys;
            if (out_offset != NULL)
                *out_offset = slot * (uint32_t)sizeof(struct v7_direct);
            return 0;
        }
    }
    return -1;
}

static int lookup_path(const struct fs *fs, const char *path, uint16_t *out_ino)
{
    char copy[512];
    char *cursor;
    uint16_t cur = V7_ROOTINO;

    if (path[0] != '/')
        return -1;
    if (strcmp(path, "/") == 0) {
        *out_ino = V7_ROOTINO;
        return 0;
    }
    if (strlen(path) >= sizeof(copy))
        return -1;
    strcpy(copy, path);
    cursor = copy + 1;
    while (*cursor != '\0') {
        char *slash = strchr(cursor, '/');
        struct v7_direct ent;
        if (slash != NULL)
            *slash = '\0';
        if (*cursor != '\0') {
            if (find_entry(fs, cur, cursor, &ent, NULL, NULL) != 0)
                return -1;
            cur = ent.d_ino;
        }
        if (slash == NULL)
            break;
        cursor = slash + 1;
    }
    *out_ino = cur;
    return 0;
}

static int cmd_badino(const char *img, const char *part, const char *dir,
                      const char *name, unsigned new_ino)
{
    struct fs fs;
    uint16_t dirino;
    struct v7_direct ent;
    uint32_t blk;
    uint32_t off;
    uint8_t buf[V7_BSIZE];

    if (open_fs(img, part, &fs) != 0)
        return 1;
    if (lookup_path(&fs, dir, &dirino) != 0 ||
        find_entry(&fs, dirino, name, &ent, &blk, &off) != 0) {
        fprintf(stderr, "entry %s/%s not found\n", dir, name);
        close_fs(&fs);
        return 1;
    }
    ent.d_ino = (uint16_t)new_ino;
    if (read_block(&fs, blk, buf) != 0) {
        close_fs(&fs);
        return 1;
    }
    memcpy(buf + off, &ent, sizeof(ent));
    if (write_block(&fs, blk, buf) != 0) {
        close_fs(&fs);
        return 1;
    }
    printf("corrupted %s/%s d_ino=%u at block %u slot %u\n",
           dir, name, new_ino, blk, off / (unsigned)sizeof(struct v7_direct));
    close_fs(&fs);
    return 0;
}

static int cmd_zerodir(const char *img, const char *part, const char *dir)
{
    struct fs fs;
    uint16_t ino;
    struct v7_dinode din;
    int32_t addrs[V7_NADDR];

    if (open_fs(img, part, &fs) != 0)
        return 1;
    if (lookup_path(&fs, dir, &ino) != 0 || read_inode(&fs, ino, &din) != 0 ||
        (din.di_mode & V7_IFMT) != V7_IFDIR) {
        fprintf(stderr, "directory %s not found\n", dir);
        close_fs(&fs);
        return 1;
    }
    l3tol(addrs, din.di_addr, V7_NADDR);
    printf("zeroing %s inode %u first block %d (size %d)\n",
           dir, (unsigned)ino, (int)addrs[0], (int)din.di_size);
    addrs[0] = 0;
    ltol3(din.di_addr, addrs, V7_NADDR);
    if (write_inode(&fs, ino, &din) != 0) {
        close_fs(&fs);
        return 1;
    }
    close_fs(&fs);
    return 0;
}

static int cmd_badblock(const char *img, const char *part, const char *file, int32_t bad)
{
    struct fs fs;
    uint16_t ino;
    struct v7_dinode din;
    int32_t addrs[V7_NADDR];

    if (open_fs(img, part, &fs) != 0)
        return 1;
    if (lookup_path(&fs, file, &ino) != 0 || read_inode(&fs, ino, &din) != 0) {
        fprintf(stderr, "file %s not found\n", file);
        close_fs(&fs);
        return 1;
    }
    l3tol(addrs, din.di_addr, V7_NADDR);
    addrs[0] = bad;
    ltol3(din.di_addr, addrs, V7_NADDR);
    if (write_inode(&fs, ino, &din) != 0) {
        close_fs(&fs);
        return 1;
    }
    printf("corrupted %s first block -> %d\n", file, (int)bad);
    close_fs(&fs);
    return 0;
}


static int find_free_inode(const struct fs *fs, uint16_t max_ino, uint16_t *out_ino)
{
    uint16_t ino;

    for (ino = V7_ROOTINO + 1U; ino <= max_ino; ino++) {
        struct v7_dinode din;
        if (read_inode(fs, ino, &din) != 0)
            return -1;
        if (din.di_mode == 0) {
            *out_ino = ino;
            return 0;
        }
    }
    return -1;
}

static int cmd_baddirsize(const char *img, const char *part, const char *dir,
                          int32_t new_size)
{
    struct fs fs;
    uint16_t ino;
    struct v7_dinode din;

    if (open_fs(img, part, &fs) != 0)
        return 1;
    if (lookup_path(&fs, dir, &ino) != 0 || read_inode(&fs, ino, &din) != 0 ||
        (din.di_mode & V7_IFMT) != V7_IFDIR) {
        fprintf(stderr, "directory %s not found\n", dir);
        close_fs(&fs);
        return 1;
    }
    din.di_size = new_size;
    if (write_inode(&fs, ino, &din) != 0) {
        close_fs(&fs);
        return 1;
    }
    printf("corrupted %s inode %u size -> %d\n", dir, (unsigned)ino,
           (int)new_size);
    close_fs(&fs);
    return 0;
}

static int cmd_freeino(const char *img, const char *part, const char *dir,
                       const char *name)
{
    struct fs fs;
    uint16_t dirino;
    uint16_t free_ino;
    uint16_t max_ino;
    struct v7_direct ent;
    uint32_t blk;
    uint32_t off;
    uint8_t buf[V7_BSIZE];

    if (open_fs(img, part, &fs) != 0)
        return 1;
    max_ino = (uint16_t)(((uint32_t)fs.sb.s_isize - 2U) * V7_INOPB);
    if (find_free_inode(&fs, max_ino, &free_ino) != 0) {
        fprintf(stderr, "no free inode found\n");
        close_fs(&fs);
        return 1;
    }
    if (lookup_path(&fs, dir, &dirino) != 0 ||
        find_entry(&fs, dirino, name, &ent, &blk, &off) != 0) {
        fprintf(stderr, "entry %s/%s not found\n", dir, name);
        close_fs(&fs);
        return 1;
    }
    ent.d_ino = free_ino;
    if (read_block(&fs, blk, buf) != 0) {
        close_fs(&fs);
        return 1;
    }
    memcpy(buf + off, &ent, sizeof(ent));
    if (write_block(&fs, blk, buf) != 0) {
        close_fs(&fs);
        return 1;
    }
    printf("corrupted %s/%s d_ino=%u (free inode) at block %u\n",
           dir, name, (unsigned)free_ino, blk);
    close_fs(&fs);
    return 0;
}

static int cmd_badsb(const char *img, const char *part, const char *kind)
{
    struct fs fs;
    uint8_t buf[V7_BSIZE];

    if (open_fs(img, part, &fs) != 0)
        return 1;
    if (read_block(&fs, V7_SUPERB, buf) != 0) {
        close_fs(&fs);
        return 1;
    }
    if (strcmp(kind, "counts") == 0) {
        int16_t bad = 32767;
        memcpy(buf + 8, &bad, 2U);
        memcpy(buf + 212, &bad, 2U);
    } else if (strcmp(kind, "geometry") == 0) {
        uint16_t isize = 1U;
        int32_t fsize = 0;
        memcpy(buf + 0, &isize, 2U);
        memcpy(buf + 4, &fsize, 4U);
    } else if (strcmp(kind, "badfree") == 0) {
        int32_t bad = 0x3fffffff;
        memcpy(buf + 12, &bad, 4U);
    } else if (strcmp(kind, "huge") == 0) {
        int32_t fsize = 400000;
        memcpy(buf + 4, &fsize, 4U);
    } else {
        fprintf(stderr, "unknown superblock corruption '%s'\n", kind);
        close_fs(&fs);
        return 2;
    }
    if (write_block(&fs, V7_SUPERB, buf) != 0) {
        close_fs(&fs);
        return 1;
    }
    printf("corrupted %s superblock: %s\n", part, kind);
    close_fs(&fs);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc >= 6 && strcmp(argv[1], "badino") == 0)
        return cmd_badino(argv[2], argv[3], argv[4], argv[5],
                          argc >= 7 ? (unsigned)strtoul(argv[6], NULL, 10) : 60000U);
    if (argc == 5 && strcmp(argv[1], "zerodir") == 0)
        return cmd_zerodir(argv[2], argv[3], argv[4]);
    if (argc == 6 && strcmp(argv[1], "badblock") == 0)
        return cmd_badblock(argv[2], argv[3], argv[4], (int32_t)strtol(argv[5], NULL, 0));
    if (argc == 5 && strcmp(argv[1], "badsb") == 0)
        return cmd_badsb(argv[2], argv[3], argv[4]);
    if ((argc == 5 || argc == 6) && strcmp(argv[1], "baddirsize") == 0)
        return cmd_baddirsize(argv[2], argv[3], argv[4],
                              argc == 6 ? (int32_t)strtol(argv[5], NULL, 0) : 17);
    if (argc == 6 && strcmp(argv[1], "freeino") == 0)
        return cmd_freeino(argv[2], argv[3], argv[4], argv[5]);
    fprintf(stderr,
            "usage:\n"
            "  v7fs_corrupt_tool badino <img> <a|e> <dir> <name> [ino]\n"
            "  v7fs_corrupt_tool zerodir <img> <a|e> <dir>\n"
            "  v7fs_corrupt_tool badblock <img> <a|e> <file> <block>\n"
            "  v7fs_corrupt_tool badsb <img> <a|e> <counts|geometry|badfree|huge>\n"
            "  v7fs_corrupt_tool baddirsize <img> <a|e> <dir> [size]\n"
            "  v7fs_corrupt_tool freeino <img> <a|e> <dir> <name>\n");
    return 2;
}
