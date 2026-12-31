/* ReUnix project code; not part of original Research Unix V7.
 * Host utility for inspecting and updating Research Unix V7 / V7x86
 * filesystems inside an MBR-partitioned disk image. */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif

#include <errno.h>
#include <stdbool.h>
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
#define V7_NICINOD 100U
#define V7_NICFREE 50U
#define V7_NADDR 13U

#define V7_MBR_PTOFF 0x1beU
#define V7_MBR_PTID 0x72U
#define V7_MBR_MAGIC 0xaa55U

#define V7_PART_A_OFFSET 0U
#define V7_PART_A_SIZE 10000U
#define V7_PART_E_OFFSET 42000U
#define V7_PART_E_SIZE 255000U

#define V7_IFMT 0170000U
#define V7_IFDIR 0040000U
#define V7_IFCHR 0020000U
#define V7_IFBLK 0060000U
#define V7_IFREG 0100000U

struct v7_filsys {
    uint16_t s_isize;
    uint16_t s_pad0;
    int32_t s_fsize;
    int16_t s_nfree;
    uint16_t s_pad1;
    int32_t s_free[V7_NICFREE];
    int16_t s_ninode;
    uint16_t s_inode[V7_NICINOD];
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

struct v7_fblk {
    int16_t df_nfree;
    uint16_t df_pad0;
    int32_t df_free[V7_NICFREE];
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

_Static_assert(sizeof(struct v7_dinode) == 64U, "V7 dinode must be 64 bytes");
_Static_assert(sizeof(struct v7_direct) == 16U, "V7 direct must be 16 bytes");
_Static_assert(sizeof(struct v7_filsys) == 448U, "V7 filsys must be 448 bytes");

struct v7_fs_handle {
    FILE *image_file;
    uint32_t base_sector;
    uint32_t part_sectors;
    struct v7_filsys superblock;
};

static uint16_t read_u16_le(const uint8_t *buffer)
{
    return (uint16_t)((uint16_t)buffer[0] | ((uint16_t)buffer[1] << 8));
}

static uint32_t read_u32_le(const uint8_t *buffer)
{
    return (uint32_t)buffer[0] | ((uint32_t)buffer[1] << 8) |
           ((uint32_t)buffer[2] << 16) | ((uint32_t)buffer[3] << 24);
}

static void v7_l3tol(int32_t *dest, const uint8_t *src, size_t count)
{
    for (size_t index = 0; index < count; index++) {
        uint32_t b0 = src[index * 3U + 0U];
        uint32_t b1 = src[index * 3U + 1U];
        uint32_t b2 = src[index * 3U + 2U];
        dest[index] = (int32_t)(b0 | (b1 << 8) | (b2 << 16));
    }
}

static void v7_ltol3(uint8_t *dest, const int32_t *src, size_t count)
{
    for (size_t index = 0; index < count; index++) {
        uint32_t val = (uint32_t)src[index];
        dest[index * 3U + 0U] = (uint8_t)(val & 0xffU);
        dest[index * 3U + 1U] = (uint8_t)((val >> 8) & 0xffU);
        dest[index * 3U + 2U] = (uint8_t)((val >> 16) & 0xffU);
    }
}

static int read_block(const struct v7_fs_handle *fs, uint32_t block_num, void *out_buf)
{
    uint64_t byte_offset = (uint64_t)(fs->base_sector + block_num) * V7_BSIZE;

    if (fseeko(fs->image_file, (off_t)byte_offset, SEEK_SET) != 0) {
        return -1;
    }
    if (fread(out_buf, 1U, V7_BSIZE, fs->image_file) != V7_BSIZE) {
        return -1;
    }
    return 0;
}

static int write_block(struct v7_fs_handle *fs, uint32_t block_num, const void *in_buf)
{
    uint64_t byte_offset = (uint64_t)(fs->base_sector + block_num) * V7_BSIZE;

    if (fseeko(fs->image_file, (off_t)byte_offset, SEEK_SET) != 0) {
        return -1;
    }
    if (fwrite(in_buf, 1U, V7_BSIZE, fs->image_file) != V7_BSIZE) {
        return -1;
    }
    return 0;
}

static int flush_superblock(struct v7_fs_handle *fs)
{
    uint8_t sector_buf[V7_BSIZE];
    memset(sector_buf, 0, sizeof(sector_buf));
    memcpy(sector_buf, &fs->superblock, sizeof(fs->superblock));
    return write_block(fs, V7_SUPERB, sector_buf);
}

static int open_v7_fs(const char *image_path, const char *partition_name, bool writable,
                      struct v7_fs_handle *fs)
{
    uint8_t mbr[V7_BSIZE];
    uint8_t sb_block[V7_BSIZE];
    uint32_t mbr_base = 0U;
    bool found_part = false;
    uint32_t pseudo_offset = 0U;
    uint32_t pseudo_size = 0U;

    memset(fs, 0, sizeof(*fs));
    if (strcmp(partition_name, "a") == 0) {
        pseudo_offset = V7_PART_A_OFFSET;
        pseudo_size = V7_PART_A_SIZE;
    } else if (strcmp(partition_name, "e") == 0) {
        pseudo_offset = V7_PART_E_OFFSET;
        pseudo_size = V7_PART_E_SIZE;
    } else {
        fprintf(stderr, "v7fs_tool: unknown partition '%s' (expected 'a' or 'e')\n", partition_name);
        return -1;
    }

    fs->image_file = fopen(image_path, writable ? "r+b" : "rb");
    if (fs->image_file == NULL) {
        fprintf(stderr, "v7fs_tool: cannot open '%s': %s\n", image_path, strerror(errno));
        return -1;
    }

    if (fread(mbr, 1U, V7_BSIZE, fs->image_file) != V7_BSIZE) {
        fprintf(stderr, "v7fs_tool: cannot read MBR\n");
        fclose(fs->image_file);
        return -1;
    }

    if (read_u16_le(mbr + 510U) == V7_MBR_MAGIC) {
        for (uint32_t idx = 0U; idx < 4U; idx++) {
            const uint8_t *entry = mbr + V7_MBR_PTOFF + idx * 16U;
            if (entry[4] == V7_MBR_PTID) {
                mbr_base = read_u32_le(entry + 8U);
                found_part = true;
                break;
            }
        }
    }

    if (!found_part) {
        /* Fallback for raw partition images without an MBR. */
        mbr_base = 0U;
    }

    fs->base_sector = mbr_base + pseudo_offset;
    fs->part_sectors = pseudo_size;

    if (read_block(fs, V7_SUPERB, sb_block) != 0) {
        fprintf(stderr, "v7fs_tool: cannot read superblock\n");
        fclose(fs->image_file);
        return -1;
    }
    memcpy(&fs->superblock, sb_block, sizeof(fs->superblock));
    return 0;
}

static void close_v7_fs(struct v7_fs_handle *fs)
{
    if (fs->image_file != NULL) {
        fclose(fs->image_file);
        fs->image_file = NULL;
    }
}

static int read_dinode(const struct v7_fs_handle *fs, uint16_t ino, struct v7_dinode *out_inode)
{
    uint8_t block_buf[V7_BSIZE];
    uint32_t block_num;
    uint32_t slot;

    if (ino < 1U) {
        return -1;
    }
    block_num = (uint32_t)((ino + 15U) >> 3);
    slot = (uint32_t)((ino + 15U) & 7U);
    if (read_block(fs, block_num, block_buf) != 0) {
        return -1;
    }
    memcpy(out_inode, block_buf + slot * sizeof(struct v7_dinode), sizeof(struct v7_dinode));
    return 0;
}

static int write_dinode(struct v7_fs_handle *fs, uint16_t ino, const struct v7_dinode *in_inode)
{
    uint8_t block_buf[V7_BSIZE];
    uint32_t block_num;
    uint32_t slot;

    if (ino < 1U) {
        return -1;
    }
    block_num = (uint32_t)((ino + 15U) >> 3);
    slot = (uint32_t)((ino + 15U) & 7U);
    if (read_block(fs, block_num, block_buf) != 0) {
        return -1;
    }
    memcpy(block_buf + slot * sizeof(struct v7_dinode), in_inode, sizeof(struct v7_dinode));
    return write_block(fs, block_num, block_buf);
}

static int32_t alloc_block(struct v7_fs_handle *fs)
{
    int32_t bno;
    uint8_t block_buf[V7_BSIZE];

    if (fs->superblock.s_nfree <= 0 || fs->superblock.s_nfree > (int16_t)V7_NICFREE) {
        return -1;
    }
    bno = fs->superblock.s_free[--fs->superblock.s_nfree];
    if (bno == 0) {
        return -1;
    }
    if (bno < (int32_t)fs->superblock.s_isize || bno >= fs->superblock.s_fsize) {
        return -1;
    }
    if (fs->superblock.s_nfree <= 0) {
        struct v7_fblk fblk;
        if (read_block(fs, (uint32_t)bno, block_buf) != 0) {
            return -1;
        }
        memcpy(&fblk, block_buf, sizeof(fblk));
        if (fblk.df_nfree <= 0 || fblk.df_nfree > (int16_t)V7_NICFREE) {
            return -1;
        }
        fs->superblock.s_nfree = fblk.df_nfree;
        memcpy(fs->superblock.s_free, fblk.df_free, sizeof(fs->superblock.s_free));
    }
    if (fs->superblock.s_tfree > 0) {
        fs->superblock.s_tfree--;
    }
    memset(block_buf, 0, sizeof(block_buf));
    if (write_block(fs, (uint32_t)bno, block_buf) != 0) {
        return -1;
    }
    fs->superblock.s_fmod = 1;
    return bno;
}

static int free_block(struct v7_fs_handle *fs, int32_t bno)
{
    uint8_t block_buf[V7_BSIZE];

    if (bno < (int32_t)fs->superblock.s_isize || bno >= fs->superblock.s_fsize) {
        return 0;
    }
    if (fs->superblock.s_nfree <= 0) {
        /* Keep the V7 sentinel entry so a drained list stops at zero. */
        fs->superblock.s_nfree = 1;
        fs->superblock.s_free[0] = 0;
    }
    if (fs->superblock.s_nfree >= (int16_t)V7_NICFREE) {
        struct v7_fblk fblk;
        memset(&fblk, 0, sizeof(fblk));
        fblk.df_nfree = fs->superblock.s_nfree;
        memcpy(fblk.df_free, fs->superblock.s_free, sizeof(fblk.df_free));
        memset(block_buf, 0, sizeof(block_buf));
        memcpy(block_buf, &fblk, sizeof(fblk));
        if (write_block(fs, (uint32_t)bno, block_buf) != 0) {
            return -1;
        }
        fs->superblock.s_nfree = 0;
    }
    fs->superblock.s_free[fs->superblock.s_nfree++] = bno;
    fs->superblock.s_tfree++;
    fs->superblock.s_fmod = 1;
    return 0;
}

static uint16_t alloc_inode(struct v7_fs_handle *fs)
{
    uint16_t max_ino = (uint16_t)((fs->superblock.s_isize - 2U) * V7_INOPB);

    if (fs->superblock.s_ninode > 0) {
        uint16_t ino = fs->superblock.s_inode[--fs->superblock.s_ninode];
        struct v7_dinode din;
        if (ino >= 1U && ino <= max_ino && read_dinode(fs, ino, &din) == 0 && din.di_mode == 0U) {
            if (fs->superblock.s_tinode > 0U) {
                fs->superblock.s_tinode--;
            }
            return ino;
        }
    }

    for (uint16_t ino = V7_ROOTINO + 1U; ino <= max_ino; ino++) {
        struct v7_dinode din;
        if (read_dinode(fs, ino, &din) == 0 && din.di_mode == 0U) {
            if (fs->superblock.s_tinode > 0U) {
                fs->superblock.s_tinode--;
            }
            return ino;
        }
    }
    return 0U;
}

static int32_t bmap_inode(const struct v7_fs_handle *fs, const struct v7_dinode *din,
                          uint32_t logical_block)
{
    int32_t addrs[V7_NADDR];
    uint8_t indir_buf[V7_BSIZE];
    int32_t indir_entries[V7_NINDIR];

    v7_l3tol(addrs, din->di_addr, V7_NADDR);
    if (logical_block < 10U) {
        return addrs[logical_block];
    }
    logical_block -= 10U;
    if (logical_block < V7_NINDIR) {
        if (addrs[10] <= 0) {
            return 0;
        }
        if (read_block(fs, (uint32_t)addrs[10], indir_buf) != 0) {
            return -1;
        }
        memcpy(indir_entries, indir_buf, sizeof(indir_entries));
        return indir_entries[logical_block];
    }
    logical_block -= V7_NINDIR;
    if (logical_block < V7_NINDIR * V7_NINDIR) {
        uint32_t outer_idx = logical_block / V7_NINDIR;
        uint32_t inner_idx = logical_block % V7_NINDIR;
        int32_t inner_block;

        if (addrs[11] <= 0) {
            return 0;
        }
        if (read_block(fs, (uint32_t)addrs[11], indir_buf) != 0) {
            return -1;
        }
        memcpy(indir_entries, indir_buf, sizeof(indir_entries));
        inner_block = indir_entries[outer_idx];
        if (inner_block <= 0) {
            return 0;
        }
        if (read_block(fs, (uint32_t)inner_block, indir_buf) != 0) {
            return -1;
        }
        memcpy(indir_entries, indir_buf, sizeof(indir_entries));
        return indir_entries[inner_idx];
    }
    return -1;
}

static int free_inode_blocks(struct v7_fs_handle *fs, struct v7_dinode *din)
{
    int32_t addrs[V7_NADDR];
    uint8_t indir_buf[V7_BSIZE];
    int32_t indir_entries[V7_NINDIR];

    if ((din->di_mode & V7_IFMT) == V7_IFCHR || (din->di_mode & V7_IFMT) == V7_IFBLK) {
        return 0;
    }

    v7_l3tol(addrs, din->di_addr, V7_NADDR);
    for (uint32_t idx = 0U; idx < 10U; idx++) {
        if (addrs[idx] > 0) {
            free_block(fs, addrs[idx]);
        }
    }
    if (addrs[10] > 0) {
        if (read_block(fs, (uint32_t)addrs[10], indir_buf) == 0) {
            memcpy(indir_entries, indir_buf, sizeof(indir_entries));
            for (uint32_t idx = 0U; idx < V7_NINDIR; idx++) {
                if (indir_entries[idx] > 0) {
                    free_block(fs, indir_entries[idx]);
                }
            }
        }
        free_block(fs, addrs[10]);
    }
    if (addrs[11] > 0) {
        if (read_block(fs, (uint32_t)addrs[11], indir_buf) == 0) {
            memcpy(indir_entries, indir_buf, sizeof(indir_entries));
            for (uint32_t outer = 0U; outer < V7_NINDIR; outer++) {
                if (indir_entries[outer] > 0) {
                    uint8_t inner_buf[V7_BSIZE];
                    int32_t inner_entries[V7_NINDIR];
                    if (read_block(fs, (uint32_t)indir_entries[outer], inner_buf) == 0) {
                        memcpy(inner_entries, inner_buf, sizeof(inner_entries));
                        for (uint32_t inner = 0U; inner < V7_NINDIR; inner++) {
                            if (inner_entries[inner] > 0) {
                                free_block(fs, inner_entries[inner]);
                            }
                        }
                    }
                    free_block(fs, indir_entries[outer]);
                }
            }
        }
        free_block(fs, addrs[11]);
    }
    memset(addrs, 0, sizeof(addrs));
    v7_ltol3(din->di_addr, addrs, V7_NADDR);
    din->di_size = 0;
    return 0;
}

static int lookup_in_dir(const struct v7_fs_handle *fs, uint16_t dir_ino, const char *name,
                         uint16_t *out_ino)
{
    struct v7_dinode dir_inode;
    uint32_t num_entries;
    uint32_t num_blocks;

    if (read_dinode(fs, dir_ino, &dir_inode) != 0) {
        return -1;
    }
    if ((dir_inode.di_mode & V7_IFMT) != V7_IFDIR) {
        return -1;
    }

    num_entries = (uint32_t)dir_inode.di_size / sizeof(struct v7_direct);
    num_blocks = ((uint32_t)dir_inode.di_size + V7_BSIZE - 1U) / V7_BSIZE;

    for (uint32_t b = 0U; b < num_blocks; b++) {
        uint8_t block_buf[V7_BSIZE];
        int32_t phys_blk = bmap_inode(fs, &dir_inode, b);
        struct v7_direct *entries = (struct v7_direct *)block_buf;

        if (phys_blk <= 0 || read_block(fs, (uint32_t)phys_blk, block_buf) != 0) {
            return -1;
        }
        for (uint32_t slot = 0U; slot < V7_BSIZE / sizeof(struct v7_direct); slot++) {
            uint32_t global_idx = b * (V7_BSIZE / sizeof(struct v7_direct)) + slot;
            if (global_idx >= num_entries) {
                break;
            }
            if (entries[slot].d_ino != 0U) {
                char entry_name[V7_DIRSIZ + 1U];
                memcpy(entry_name, entries[slot].d_name, V7_DIRSIZ);
                entry_name[V7_DIRSIZ] = '\0';
                if (strcmp(entry_name, name) == 0) {
                    *out_ino = entries[slot].d_ino;
                    return 0;
                }
            }
        }
    }
    return -1;
}

static int resolve_path(const struct v7_fs_handle *fs, const char *path, uint16_t *out_ino)
{
    char copy[512];
    char *cursor;
    uint16_t current_ino = V7_ROOTINO;

    if (path[0] != '/') {
        return -1;
    }
    if (strcmp(path, "/") == 0) {
        *out_ino = V7_ROOTINO;
        return 0;
    }
    if (strlen(path) >= sizeof(copy)) {
        return -1;
    }
    strcpy(copy, path);
    cursor = copy + 1;
    while (*cursor != '\0') {
        char *slash = strchr(cursor, '/');
        if (slash != NULL) {
            *slash = '\0';
        }
        if (*cursor != '\0') {
            if (lookup_in_dir(fs, current_ino, cursor, &current_ino) != 0) {
                return -1;
            }
        }
        if (slash == NULL) {
            break;
        }
        cursor = slash + 1;
    }
    *out_ino = current_ino;
    return 0;
}

static int add_dir_entry(struct v7_fs_handle *fs, uint16_t dir_ino, const char *name,
                         uint16_t target_ino)
{
    struct v7_dinode dir_inode;
    uint32_t num_entries;
    uint32_t entries_per_block = V7_BSIZE / sizeof(struct v7_direct);
    uint32_t num_blocks;

    if (strlen(name) == 0U || strlen(name) > V7_DIRSIZ) {
        fprintf(stderr, "v7fs_tool: invalid V7 filename '%s'\n", name);
        return -1;
    }
    if (read_dinode(fs, dir_ino, &dir_inode) != 0) {
        return -1;
    }
    num_entries = (uint32_t)dir_inode.di_size / sizeof(struct v7_direct);
    num_blocks = ((uint32_t)dir_inode.di_size + V7_BSIZE - 1U) / V7_BSIZE;

    for (uint32_t b = 0U; b < num_blocks; b++) {
        uint8_t block_buf[V7_BSIZE];
        int32_t phys_blk = bmap_inode(fs, &dir_inode, b);
        struct v7_direct *entries = (struct v7_direct *)block_buf;

        if (phys_blk <= 0 || read_block(fs, (uint32_t)phys_blk, block_buf) != 0) {
            return -1;
        }
        for (uint32_t slot = 0U; slot < entries_per_block; slot++) {
            uint32_t global_idx = b * entries_per_block + slot;
            if (global_idx >= num_entries || entries[slot].d_ino == 0U) {
                entries[slot].d_ino = target_ino;
                memset(entries[slot].d_name, 0, V7_DIRSIZ);
                memcpy(entries[slot].d_name, name, strlen(name));
                if (write_block(fs, (uint32_t)phys_blk, block_buf) != 0) {
                    return -1;
                }
                if (global_idx >= num_entries) {
                    dir_inode.di_size = (int32_t)((global_idx + 1U) * sizeof(struct v7_direct));
                    if (write_dinode(fs, dir_ino, &dir_inode) != 0) {
                        return -1;
                    }
                }
                return 0;
            }
        }
    }

    /* Need to allocate a new directory block (direct blocks only for simplicity). */
    if (num_blocks >= 10U) {
        fprintf(stderr, "v7fs_tool: directory exceeds direct block limit\n");
        return -1;
    }
    {
        int32_t addrs[V7_NADDR];
        int32_t new_blk = alloc_block(fs);
        uint8_t block_buf[V7_BSIZE];
        struct v7_direct *entries = (struct v7_direct *)block_buf;

        if (new_blk <= 0) {
            return -1;
        }
        v7_l3tol(addrs, dir_inode.di_addr, V7_NADDR);
        addrs[num_blocks] = new_blk;
        v7_ltol3(dir_inode.di_addr, addrs, V7_NADDR);

        memset(block_buf, 0, sizeof(block_buf));
        entries[0].d_ino = target_ino;
        memcpy(entries[0].d_name, name, strlen(name));
        if (write_block(fs, (uint32_t)new_blk, block_buf) != 0) {
            return -1;
        }
        dir_inode.di_size += (int32_t)sizeof(struct v7_direct);
        return write_dinode(fs, dir_ino, &dir_inode);
    }
}


struct v7_check_ctx {
    struct v7_fs_handle *fs;
    uint8_t *used_blocks;
    uint8_t *used_inodes;
    uint32_t max_ino;
    uint32_t used_block_count;
    uint32_t used_inode_count;
    uint32_t errors;
};

static void check_mark_block(struct v7_check_ctx *ctx, int32_t bno, uint16_t owner)
{
    if (bno == 0) {
        return;
    }
    if (bno < (int32_t)ctx->fs->superblock.s_isize || bno >= ctx->fs->superblock.s_fsize) {
        fprintf(stderr, "check: inode %u references out-of-range block %d\n",
                (unsigned)owner, (int)bno);
        ctx->errors++;
        return;
    }
    if (ctx->used_blocks[bno] != 0U) {
        fprintf(stderr, "check: block %d referenced by multiple inodes (inode %u)\n",
                (int)bno, (unsigned)owner);
        ctx->errors++;
        return;
    }
    ctx->used_blocks[bno] = 1U;
    ctx->used_block_count++;
}

static void check_walk_tree(struct v7_check_ctx *ctx, int32_t bno, int depth, uint16_t owner)
{
    uint8_t block_buf[V7_BSIZE];
    int32_t entries[V7_NINDIR];
    uint32_t i;

    if (bno == 0) {
        return;
    }
    check_mark_block(ctx, bno, owner);
    if (depth <= 0) {
        return;
    }
    if (bno < (int32_t)ctx->fs->superblock.s_isize || bno >= ctx->fs->superblock.s_fsize) {
        return;
    }
    if (read_block(ctx->fs, (uint32_t)bno, block_buf) != 0) {
        fprintf(stderr, "check: cannot read indirect block %d for inode %u\n",
                (int)bno, (unsigned)owner);
        ctx->errors++;
        return;
    }
    memcpy(entries, block_buf, sizeof(entries));
    for (i = 0U; i < V7_NINDIR; i++) {
        if (entries[i] != 0) {
            check_walk_tree(ctx, entries[i], depth - 1, owner);
        }
    }
}

static void check_validate_dir(struct v7_check_ctx *ctx, uint16_t ino, const struct v7_dinode *din)
{
    uint32_t num_blocks;
    uint32_t b;

    if (din->di_size < 0 ||
        ((uint32_t)din->di_size % sizeof(struct v7_direct)) != 0U) {
        fprintf(stderr, "check: directory %u has invalid size %d\n",
                (unsigned)ino, (int)din->di_size);
        ctx->errors++;
        return;
    }
    num_blocks = ((uint32_t)din->di_size + V7_BSIZE - 1U) / V7_BSIZE;

    for (b = 0U; b < num_blocks; b++) {
        uint8_t block_buf[V7_BSIZE];
        int32_t phys = bmap_inode(ctx->fs, din, b);
        const struct v7_direct *entries = (const struct v7_direct *)block_buf;
        uint32_t slot;

        if (phys <= 0) {
            continue;
        }
        if (read_block(ctx->fs, (uint32_t)phys, block_buf) != 0) {
            fprintf(stderr, "check: cannot read directory %u block %u\n", (unsigned)ino, b);
            ctx->errors++;
            continue;
        }
        for (slot = 0U; slot < V7_BSIZE / sizeof(struct v7_direct); slot++) {
            uint32_t global = b * (V7_BSIZE / sizeof(struct v7_direct)) + slot;
            if (global * sizeof(struct v7_direct) >= (uint32_t)din->di_size) {
                break;
            }
            if (entries[slot].d_ino == 0U) {
                continue;
            }
            if (entries[slot].d_ino > ctx->max_ino ||
                ctx->used_inodes[entries[slot].d_ino] == 0U) {
                fprintf(stderr, "check: directory %u entry references invalid inode %u\n",
                        (unsigned)ino, (unsigned)entries[slot].d_ino);
                ctx->errors++;
            }
            if (entries[slot].d_name[0] == '\0') {
                fprintf(stderr, "check: directory %u has an empty name for inode %u\n",
                        (unsigned)ino, (unsigned)entries[slot].d_ino);
                ctx->errors++;
            }
        }
    }
}

static int cmd_check(const char *image_path, const char *part)
{
    struct v7_fs_handle fs;
    struct v7_check_ctx ctx;
    uint32_t ino;
    int32_t nfree;
    int32_t free_list[V7_NICFREE];
    uint8_t *free_seen = NULL;
    uint32_t free_count = 0U;
    struct v7_dinode *inode_copy = NULL;
    uint8_t *inode_dir = NULL;
    int32_t isize;
    int32_t fsize;
    uint32_t expected_blocks;

    if (open_v7_fs(image_path, part, false, &fs) != 0) {
        return 1;
    }
    memset(&ctx, 0, sizeof(ctx));
    ctx.fs = &fs;
    isize = fs.superblock.s_isize;
    fsize = fs.superblock.s_fsize;
    if (isize < 2 || fsize <= isize || (uint32_t)fsize > fs.part_sectors) {
        fprintf(stderr, "check: invalid geometry isize=%d fsize=%d part_sectors=%u\n",
                (int)isize, (int)fsize, fs.part_sectors);
        close_v7_fs(&fs);
        return 1;
    }
    if (fs.superblock.s_nfree < 0 || fs.superblock.s_nfree > (int16_t)V7_NICFREE ||
        fs.superblock.s_ninode < 0 || fs.superblock.s_ninode > (int16_t)V7_NICINOD) {
        fprintf(stderr, "check: invalid superblock free/ninode counts nfree=%d ninode=%d\n",
                (int)fs.superblock.s_nfree, (int)fs.superblock.s_ninode);
        close_v7_fs(&fs);
        return 1;
    }
    ctx.max_ino = (uint32_t)((isize - 2) * (int32_t)V7_INOPB);
    ctx.used_blocks = calloc((size_t)fsize, 1U);
    ctx.used_inodes = calloc((size_t)ctx.max_ino + 1U, 1U);
    free_seen = calloc((size_t)fsize, 1U);
    inode_copy = calloc((size_t)ctx.max_ino + 1U, sizeof(struct v7_dinode));
    inode_dir = calloc((size_t)ctx.max_ino + 1U, 1U);
    if (ctx.used_blocks == NULL || ctx.used_inodes == NULL || free_seen == NULL ||
        inode_copy == NULL || inode_dir == NULL) {
        fprintf(stderr, "check: out of memory\n");
        free(ctx.used_blocks);
        free(ctx.used_inodes);
        free(free_seen);
        free(inode_copy);
        free(inode_dir);
        close_v7_fs(&fs);
        return 1;
    }

    for (ino = 1U; ino <= ctx.max_ino; ino++) {
        struct v7_dinode din;
        int32_t addrs[V7_NADDR];
        int i;

        if (read_dinode(&fs, (uint16_t)ino, &din) != 0) {
            fprintf(stderr, "check: cannot read inode %u\n", (unsigned)ino);
            ctx.errors++;
            continue;
        }
        if (din.di_mode == 0U) {
            continue;
        }
        ctx.used_inodes[ino] = 1U;
        ctx.used_inode_count++;
        inode_copy[ino] = din;
        v7_l3tol(addrs, din.di_addr, V7_NADDR);
        if ((din.di_mode & V7_IFMT) == V7_IFREG || (din.di_mode & V7_IFMT) == V7_IFDIR) {
            if ((din.di_mode & V7_IFMT) == V7_IFDIR) {
                inode_dir[ino] = 1U;
            }
            for (i = 0; i < 10; i++) {
                check_walk_tree(&ctx, addrs[i], 0, (uint16_t)ino);
            }
            check_walk_tree(&ctx, addrs[10], 1, (uint16_t)ino);
            check_walk_tree(&ctx, addrs[11], 2, (uint16_t)ino);
            check_walk_tree(&ctx, addrs[12], 3, (uint16_t)ino);
        }
    }
    for (ino = 1U; ino <= ctx.max_ino; ino++) {
        if (inode_dir[ino] != 0U) {
            check_validate_dir(&ctx, (uint16_t)ino, &inode_copy[ino]);
        }
    }

    nfree = fs.superblock.s_nfree;
    memcpy(free_list, fs.superblock.s_free, sizeof(free_list));
    while (nfree > 0) {
        int32_t bno;
        nfree--;
        if (nfree < 0 || nfree >= (int32_t)V7_NICFREE) {
            fprintf(stderr, "check: bad free-list count %d\n", (int)nfree);
            ctx.errors++;
            break;
        }
        bno = free_list[nfree];
        if (bno == 0) {
            break;
        }
        if (bno < isize || bno >= fsize) {
            fprintf(stderr, "check: out-of-range free block %d\n", (int)bno);
            ctx.errors++;
            break;
        }
        if (free_seen[bno] != 0U) {
            fprintf(stderr, "check: duplicate free block %d\n", (int)bno);
            ctx.errors++;
            break;
        }
        if (ctx.used_blocks[bno] != 0U) {
            fprintf(stderr, "check: free block %d is also referenced by an inode\n", (int)bno);
            ctx.errors++;
        }
        free_seen[bno] = 1U;
        free_count++;
        if (free_count > (uint32_t)(fsize - isize)) {
            fprintf(stderr, "check: free list cycle detected\n");
            ctx.errors++;
            break;
        }
        if (nfree <= 0) {
            uint8_t chain[V7_BSIZE];
            int16_t chain_nfree;
            if (read_block(&fs, (uint32_t)bno, chain) != 0) {
                fprintf(stderr, "check: cannot read free-list block %d\n", (int)bno);
                ctx.errors++;
                break;
            }
            memcpy(&chain_nfree, chain, sizeof(chain_nfree));
            nfree = chain_nfree;
            memcpy(free_list, chain + 4, sizeof(free_list));
            if (nfree < 0 || nfree > (int16_t)V7_NICFREE) {
                fprintf(stderr, "check: bad free-list chain count %d in block %d\n",
                        (int)nfree, (int)bno);
                ctx.errors++;
                break;
            }
        }
    }
    expected_blocks = (uint32_t)(fsize - isize);
    if (ctx.used_block_count + free_count != expected_blocks) {
        fprintf(stderr, "check: block accounting mismatch used=%u free=%u total=%u\n",
                ctx.used_block_count, free_count, expected_blocks);
        ctx.errors++;
    }
    printf("check %s %s: files=%u used_blocks=%u free_blocks=%u errors=%u\n",
           image_path, part, ctx.used_inode_count, ctx.used_block_count, free_count,
           ctx.errors);
    free(ctx.used_blocks);
    free(ctx.used_inodes);
    free(free_seen);
    free(inode_copy);
    free(inode_dir);
    close_v7_fs(&fs);
    return ctx.errors == 0U ? 0 : 1;
}

static int cmd_ls(const char *image_path, const char *part, const char *dir_path)
{
    struct v7_fs_handle fs;
    uint16_t dir_ino;
    struct v7_dinode dir_inode;
    uint32_t num_entries;
    uint32_t entries_per_block = V7_BSIZE / sizeof(struct v7_direct);
    uint32_t num_blocks;

    if (open_v7_fs(image_path, part, false, &fs) != 0) {
        return 1;
    }
    if (resolve_path(&fs, dir_path, &dir_ino) != 0 ||
        read_dinode(&fs, dir_ino, &dir_inode) != 0 ||
        (dir_inode.di_mode & V7_IFMT) != V7_IFDIR) {
        fprintf(stderr, "v7fs_tool: directory not found: %s\n", dir_path);
        close_v7_fs(&fs);
        return 1;
    }

    num_entries = (uint32_t)dir_inode.di_size / sizeof(struct v7_direct);
    num_blocks = ((uint32_t)dir_inode.di_size + V7_BSIZE - 1U) / V7_BSIZE;

    for (uint32_t b = 0U; b < num_blocks; b++) {
        uint8_t block_buf[V7_BSIZE];
        int32_t phys_blk = bmap_inode(&fs, &dir_inode, b);
        struct v7_direct *entries = (struct v7_direct *)block_buf;

        if (phys_blk <= 0 || read_block(&fs, (uint32_t)phys_blk, block_buf) != 0) {
            close_v7_fs(&fs);
            return 1;
        }
        for (uint32_t slot = 0U; slot < entries_per_block; slot++) {
            uint32_t global_idx = b * entries_per_block + slot;
            if (global_idx >= num_entries) {
                break;
            }
            if (entries[slot].d_ino != 0U) {
                char entry_name[V7_DIRSIZ + 1U];
                struct v7_dinode child;
                memcpy(entry_name, entries[slot].d_name, V7_DIRSIZ);
                entry_name[V7_DIRSIZ] = '\0';
                if (read_dinode(&fs, entries[slot].d_ino, &child) == 0) {
                    if ((child.di_mode & V7_IFMT) == V7_IFCHR ||
                        (child.di_mode & V7_IFMT) == V7_IFBLK) {
                        int32_t addrs[V7_NADDR];
                        uint32_t rdev;
                        v7_l3tol(addrs, child.di_addr, V7_NADDR);
                        rdev = (uint32_t)addrs[0];
                        printf("%5u %06o dev(%u,%u) %s\n", entries[slot].d_ino, child.di_mode,
                               (rdev >> 8) & 0xffU, rdev & 0xffU, entry_name);
                    } else {
                        printf("%5u %06o %8d %s\n", entries[slot].d_ino, child.di_mode,
                               child.di_size, entry_name);
                    }
                }
            }
        }
    }

    close_v7_fs(&fs);
    return 0;
}

static int cmd_cat(const char *image_path, const char *part, const char *file_path)
{
    struct v7_fs_handle fs;
    uint16_t file_ino;
    struct v7_dinode file_inode;
    uint32_t remaining;
    uint32_t logical_blk = 0U;

    if (open_v7_fs(image_path, part, false, &fs) != 0) {
        return 1;
    }
    if (resolve_path(&fs, file_path, &file_ino) != 0 ||
        read_dinode(&fs, file_ino, &file_inode) != 0) {
        fprintf(stderr, "v7fs_tool: file not found: %s\n", file_path);
        close_v7_fs(&fs);
        return 1;
    }

    remaining = (uint32_t)file_inode.di_size;
    while (remaining > 0U) {
        uint8_t block_buf[V7_BSIZE];
        int32_t phys_blk = bmap_inode(&fs, &file_inode, logical_blk++);
        uint32_t chunk = remaining > V7_BSIZE ? V7_BSIZE : remaining;

        if (phys_blk <= 0) {
            memset(block_buf, 0, sizeof(block_buf));
        } else if (read_block(&fs, (uint32_t)phys_blk, block_buf) != 0) {
            close_v7_fs(&fs);
            return 1;
        }
        fwrite(block_buf, 1U, chunk, stdout);
        remaining -= chunk;
    }

    close_v7_fs(&fs);
    return 0;
}

static int split_parent_child(const char *path, char *parent_out, size_t parent_cap,
                              char *child_out, size_t child_cap)
{
    const char *last_slash = strrchr(path, '/');
    size_t parent_len;

    if (path[0] != '/' || last_slash == NULL || last_slash[1] == '\0') {
        return -1;
    }
    if (strlen(last_slash + 1) >= child_cap) {
        return -1;
    }
    strcpy(child_out, last_slash + 1);
    if (last_slash == path) {
        if (parent_cap < 2U) {
            return -1;
        }
        strcpy(parent_out, "/");
    } else {
        parent_len = (size_t)(last_slash - path);
        if (parent_len >= parent_cap) {
            return -1;
        }
        memcpy(parent_out, path, parent_len);
        parent_out[parent_len] = '\0';
    }
    return 0;
}

static uint32_t count_free_blocks(const struct v7_fs_handle *fs)
{
    uint8_t block_buf[V7_BSIZE];
    int32_t free_list[V7_NICFREE];
    int32_t nfree = fs->superblock.s_nfree;
    int32_t isize = fs->superblock.s_isize;
    int32_t fsize = fs->superblock.s_fsize;
    uint32_t count = 0U;

    memcpy(free_list, fs->superblock.s_free, sizeof(free_list));
    while (nfree > 0) {
        int32_t bno;
        struct v7_fblk fblk;
        int16_t chain_nfree;

        nfree--;
        if (nfree < 0 || nfree >= (int32_t)V7_NICFREE)
            break;
        bno = free_list[nfree];
        if (bno == 0)
            break;
        if (bno < isize || bno >= fsize)
            break;
        count++;
        if (count > (uint32_t)(fsize - isize))
            break;
        if (nfree <= 0) {
            if (read_block(fs, (uint32_t)bno, block_buf) != 0)
                break;
            memcpy(&fblk, block_buf, sizeof(fblk));
            chain_nfree = fblk.df_nfree;
            memcpy(free_list, fblk.df_free, sizeof(free_list));
            if (chain_nfree < 0 || chain_nfree > (int16_t)V7_NICFREE)
                break;
            nfree = chain_nfree;
        }
    }
    return count;
}

static int dir_extra_blocks_needed(const struct v7_fs_handle *fs, uint16_t dir_ino)
{
    struct v7_dinode din;
    uint32_t num_entries;
    uint32_t num_blocks;

    if (read_dinode(fs, dir_ino, &din) != 0)
        return -1;
    if ((din.di_mode & V7_IFMT) != V7_IFDIR)
        return -1;
    num_entries = (uint32_t)din.di_size / sizeof(struct v7_direct);
    num_blocks = ((uint32_t)din.di_size + V7_BSIZE - 1U) / V7_BSIZE;
    if (num_entries < num_blocks * (V7_BSIZE / sizeof(struct v7_direct)))
        return 0;
    for (uint32_t b = 0U; b < num_blocks; b++) {
        uint8_t block_buf[V7_BSIZE];
        const struct v7_direct *entries = (const struct v7_direct *)block_buf;
        int32_t phys = bmap_inode(fs, &din, b);
        if (phys <= 0 || read_block(fs, (uint32_t)phys, block_buf) != 0)
            return -1;
        for (uint32_t slot = 0U; slot < V7_BSIZE / sizeof(struct v7_direct); slot++) {
            if (entries[slot].d_ino == 0U)
                return 0;
        }
    }
    if (num_blocks >= 10U)
        return -1;
    return 1;
}

static int32_t alloc_tracked(struct v7_fs_handle *fs, int32_t *used,
                             uint32_t *used_count, uint32_t capacity)
{
    int32_t bno = alloc_block(fs);

    if (bno <= 0)
        return -1;
    if (*used_count >= capacity) {
        free_block(fs, bno);
        return -1;
    }
    used[(*used_count)++] = bno;
    return bno;
}

static void rollback_allocated(struct v7_fs_handle *fs, int32_t *used,
                               uint32_t used_count)
{
    while (used_count > 0U)
        free_block(fs, used[--used_count]);
    flush_superblock(fs);
}

static uint32_t count_tree_blocks(const struct v7_fs_handle *fs, int32_t bno,
                                  int depth)
{
    uint8_t block_buf[V7_BSIZE];
    int32_t entries[V7_NINDIR];
    uint32_t total = 1U;

    if (bno <= 0)
        return 0U;
    if (depth <= 0)
        return total;
    if (read_block(fs, (uint32_t)bno, block_buf) != 0)
        return total;
    memcpy(entries, block_buf, sizeof(entries));
    for (uint32_t i = 0U; i < V7_NINDIR; i++) {
        if (entries[i] > 0)
            total += count_tree_blocks(fs, entries[i], depth - 1);
    }
    return total;
}

static uint32_t count_inode_blocks(const struct v7_fs_handle *fs,
                                   const struct v7_dinode *din)
{
    int32_t addrs[V7_NADDR];
    uint32_t total = 0U;

    v7_l3tol(addrs, din->di_addr, V7_NADDR);
    for (uint32_t i = 0U; i < 10U; i++) {
        if (addrs[i] > 0)
            total++;
    }
    if (addrs[10] > 0)
        total += count_tree_blocks(fs, addrs[10], 1);
    if (addrs[11] > 0)
        total += count_tree_blocks(fs, addrs[11], 2);
    if (addrs[12] > 0)
        total += count_tree_blocks(fs, addrs[12], 3);
    return total;
}

static void put_failure_cleanup(struct v7_fs_handle *fs, int32_t *used,
                                uint32_t used_count, bool exists,
                                uint16_t target_ino, const struct v7_dinode *din)
{
    rollback_allocated(fs, used, used_count);
    if (exists) {
        write_dinode(fs, target_ino, din);
        flush_superblock(fs);
    }
}

static int cmd_put(const char *image_path, const char *part, const char *host_path,
                   const char *v7_path, const char *mode_str)
{
    FILE *host_file;
    long host_size;
    uint8_t *file_bytes = NULL;
    struct v7_fs_handle fs;
    uint16_t target_ino = 0U;
    struct v7_dinode din;
    struct v7_dinode old_din;
    uint16_t mode_bits = (uint16_t)strtoul(mode_str, NULL, 8);
    int32_t addrs[V7_NADDR];
    int32_t single_indir[V7_NINDIR];
    int32_t double_indir[V7_NINDIR];
    int32_t double_inner[V7_NINDIR];
    uint32_t total_blocks;
    uint32_t active_outer_idx = UINT32_MAX;
    int32_t active_inner_blk = 0;
    bool exists = false;
    char parent_path[512];
    char child_name[V7_DIRSIZ + 1U];
    uint16_t parent_ino = 0U;
    uint32_t needed_blocks;
    uint32_t old_blocks = 0U;
    int32_t *used_blocks = NULL;
    uint32_t used_count = 0U;

    host_file = fopen(host_path, "rb");
    if (host_file == NULL) {
        fprintf(stderr, "v7fs_tool: cannot open '%s': %s\n", host_path, strerror(errno));
        return 1;
    }
    fseek(host_file, 0, SEEK_END);
    host_size = ftell(host_file);
    fseek(host_file, 0, SEEK_SET);
    if (host_size < 0) {
        fclose(host_file);
        return 1;
    }
    file_bytes = malloc((size_t)host_size > 0U ? (size_t)host_size : 1U);
    if (file_bytes == NULL ||
        ((size_t)host_size > 0U && fread(file_bytes, 1U, (size_t)host_size, host_file) != (size_t)host_size)) {
        fclose(host_file);
        free(file_bytes);
        return 1;
    }
    fclose(host_file);

    memset(addrs, 0, sizeof(addrs));
    memset(single_indir, 0, sizeof(single_indir));
    memset(double_indir, 0, sizeof(double_indir));
    memset(double_inner, 0, sizeof(double_inner));
    memset(&din, 0, sizeof(din));

    total_blocks = ((uint32_t)host_size + V7_BSIZE - 1U) / V7_BSIZE;
    if (total_blocks > 10U + V7_NINDIR + V7_NINDIR * V7_NINDIR) {
        fprintf(stderr, "v7fs_tool: file exceeds double-indirect capacity\n");
        free(file_bytes);
        return 1;
    }
    needed_blocks = total_blocks;
    if (total_blocks > 10U)
        needed_blocks++;
    if (total_blocks > 10U + V7_NINDIR) {
        uint32_t rem = total_blocks - (10U + V7_NINDIR);
        needed_blocks += 1U + (rem + V7_NINDIR - 1U) / V7_NINDIR;
    }

    if (open_v7_fs(image_path, part, true, &fs) != 0) {
        free(file_bytes);
        return 1;
    }

    if (resolve_path(&fs, v7_path, &target_ino) == 0) {
        if (read_dinode(&fs, target_ino, &din) != 0) {
            close_v7_fs(&fs);
            free(file_bytes);
            return 1;
        }
        if ((din.di_mode & V7_IFMT) != V7_IFREG) {
            fprintf(stderr, "v7fs_tool: refusing to overwrite non-regular path '%s'\n",
                    v7_path);
            close_v7_fs(&fs);
            free(file_bytes);
            return 1;
        }
        old_din = din;
        exists = true;
    } else {
        int extra;
        if (split_parent_child(v7_path, parent_path, sizeof(parent_path),
                               child_name, sizeof(child_name)) != 0 ||
            resolve_path(&fs, parent_path, &parent_ino) != 0) {
            fprintf(stderr, "v7fs_tool: cannot resolve parent for '%s'\n", v7_path);
            close_v7_fs(&fs);
            free(file_bytes);
            return 1;
        }
        extra = dir_extra_blocks_needed(&fs, parent_ino);
        if (extra < 0) {
            fprintf(stderr, "v7fs_tool: directory cannot accept '%s'\n", v7_path);
            close_v7_fs(&fs);
            free(file_bytes);
            return 1;
        }
        needed_blocks += (uint32_t)extra;
        target_ino = alloc_inode(&fs);
        if (target_ino == 0U) {
            fprintf(stderr, "v7fs_tool: out of inodes\n");
            close_v7_fs(&fs);
            free(file_bytes);
            return 1;
        }
        din.di_nlink = 1;
    }

    /* Preflight: fail before touching the disk if the free list cannot hold
     * the new file plus any new directory or indirect blocks. */
    old_blocks = exists ? count_inode_blocks(&fs, &old_din) : 0U;
    if (count_free_blocks(&fs) + old_blocks < needed_blocks) {
        fprintf(stderr, "v7fs_tool: out of disk blocks\n");
        close_v7_fs(&fs);
        free(file_bytes);
        return 1;
    }
    used_blocks = calloc(needed_blocks > 0U ? needed_blocks : 1U, sizeof(int32_t));
    if (used_blocks == NULL) {
        fprintf(stderr, "v7fs_tool: out of memory\n");
        close_v7_fs(&fs);
        free(file_bytes);
        return 1;
    }
    if (exists) {
        free_inode_blocks(&fs, &old_din);
        din = old_din;
    }

    for (uint32_t lbn = 0U; lbn < total_blocks; lbn++) {
        uint8_t data_blk[V7_BSIZE];
        uint32_t offset = lbn * V7_BSIZE;
        uint32_t chunk = ((uint32_t)host_size - offset) > V7_BSIZE
                             ? V7_BSIZE
                             : ((uint32_t)host_size - offset);
        int32_t phys_blk = alloc_tracked(&fs, used_blocks, &used_count, needed_blocks);
        if (phys_blk <= 0)
            goto alloc_fail;

        memset(data_blk, 0, sizeof(data_blk));
        memcpy(data_blk, file_bytes + offset, chunk);
        if (write_block(&fs, (uint32_t)phys_blk, data_blk) != 0)
            goto alloc_fail;

        if (lbn < 10U) {
            addrs[lbn] = phys_blk;
        } else if (lbn < 10U + V7_NINDIR) {
            if (addrs[10] == 0) {
                addrs[10] = alloc_tracked(&fs, used_blocks, &used_count, needed_blocks);
                if (addrs[10] <= 0)
                    goto alloc_fail;
            }
            single_indir[lbn - 10U] = phys_blk;
        } else {
            uint32_t rem = lbn - (10U + V7_NINDIR);
            uint32_t outer = rem / V7_NINDIR;
            uint32_t inner = rem % V7_NINDIR;
            if (addrs[11] == 0) {
                addrs[11] = alloc_tracked(&fs, used_blocks, &used_count, needed_blocks);
                if (addrs[11] <= 0)
                    goto alloc_fail;
            }
            if (outer != active_outer_idx) {
                if (active_inner_blk > 0) {
                    write_block(&fs, (uint32_t)active_inner_blk, double_inner);
                }
                memset(double_inner, 0, sizeof(double_inner));
                active_inner_blk = alloc_tracked(&fs, used_blocks, &used_count, needed_blocks);
                if (active_inner_blk <= 0)
                    goto alloc_fail;
                double_indir[outer] = active_inner_blk;
                active_outer_idx = outer;
            }
            double_inner[inner] = phys_blk;
        }
    }

    if (addrs[10] > 0) {
        write_block(&fs, (uint32_t)addrs[10], single_indir);
    }
    if (active_inner_blk > 0) {
        write_block(&fs, (uint32_t)active_inner_blk, double_inner);
    }
    if (addrs[11] > 0) {
        write_block(&fs, (uint32_t)addrs[11], double_indir);
    }

    if (!exists) {
        if (add_dir_entry(&fs, parent_ino, child_name, target_ino) != 0)
            goto alloc_fail;
    }

    din.di_mode = (uint16_t)(V7_IFREG | (mode_bits & 07777U));
    din.di_size = (int32_t)host_size;
    v7_ltol3(din.di_addr, addrs, V7_NADDR);
    if (write_dinode(&fs, target_ino, &din) != 0 || flush_superblock(&fs) != 0) {
        free(used_blocks);
        close_v7_fs(&fs);
        free(file_bytes);
        return 1;
    }

    free(used_blocks);
    close_v7_fs(&fs);
    free(file_bytes);
    return 0;

alloc_fail:
    fprintf(stderr, "v7fs_tool: out of disk blocks\n");
    put_failure_cleanup(&fs, used_blocks, used_count, exists, target_ino, &din);
    free(used_blocks);
    close_v7_fs(&fs);
    free(file_bytes);
    return 1;
}

static int cmd_mknod(const char *image_path, const char *part, const char *v7_path,
                     const char *mode_str, const char *major_str, const char *minor_str)
{
    struct v7_fs_handle fs;
    uint16_t target_ino = 0U;
    struct v7_dinode din;
    uint16_t mode_bits = (uint16_t)strtoul(mode_str, NULL, 8);
    uint32_t major_num = (uint32_t)strtoul(major_str, NULL, 10);
    uint32_t minor_num = (uint32_t)strtoul(minor_str, NULL, 10);
    int32_t addrs[V7_NADDR];

    if (open_v7_fs(image_path, part, true, &fs) != 0) {
        return 1;
    }

    if (resolve_path(&fs, v7_path, &target_ino) == 0) {
        if (read_dinode(&fs, target_ino, &din) != 0) {
            close_v7_fs(&fs);
            return 1;
        }
        if ((din.di_mode & V7_IFMT) == V7_IFDIR ||
            (din.di_mode & V7_IFMT) == V7_IFREG) {
            fprintf(stderr, "v7fs_tool: refusing to overwrite '%s'\n", v7_path);
            close_v7_fs(&fs);
            return 1;
        }
    } else {
        char parent_path[512];
        char child_name[V7_DIRSIZ + 1U];
        uint16_t parent_ino;

        if (split_parent_child(v7_path, parent_path, sizeof(parent_path),
                               child_name, sizeof(child_name)) != 0 ||
            resolve_path(&fs, parent_path, &parent_ino) != 0) {
            fprintf(stderr, "v7fs_tool: cannot resolve parent for '%s'\n", v7_path);
            close_v7_fs(&fs);
            return 1;
        }
        target_ino = alloc_inode(&fs);
        if (target_ino == 0U) {
            fprintf(stderr, "v7fs_tool: out of inodes\n");
            close_v7_fs(&fs);
            return 1;
        }
        memset(&din, 0, sizeof(din));
        din.di_nlink = 1;
        if (add_dir_entry(&fs, parent_ino, child_name, target_ino) != 0) {
            close_v7_fs(&fs);
            return 1;
        }
    }

    memset(addrs, 0, sizeof(addrs));
    addrs[0] = (int32_t)(((major_num & 0xffU) << 8) | (minor_num & 0xffU));
    din.di_mode = mode_bits;
    din.di_size = 0;
    v7_ltol3(din.di_addr, addrs, V7_NADDR);

    if (write_dinode(&fs, target_ino, &din) != 0 || flush_superblock(&fs) != 0) {
        close_v7_fs(&fs);
        return 1;
    }

    close_v7_fs(&fs);
    return 0;
}

static int cmd_mkdir(const char *image_path, const char *part, const char *v7_path,
                     const char *mode_str)
{
    struct v7_fs_handle fs;
    char child_name[V7_DIRSIZ + 1U];
    uint16_t parent_ino, child_ino;
    uint16_t mode_bits = (uint16_t)strtoul(mode_str, NULL, 8);

    if (open_v7_fs(image_path, part, true, &fs) != 0) {
        return 1;
    }

    /* Create each path component in turn, starting from root. */
    parent_ino = V7_ROOTINO;

    /* Copy the path so we can tokenize it without modifying the caller's buf. */
    {
        char path_copy[512];
        char *cursor;
        if (strlen(v7_path) >= sizeof(path_copy)) {
            close_v7_fs(&fs);
            return 1;
        }
        strcpy(path_copy, v7_path);

        /* Skip a leading slash; the root inode is already our starting point. */
        cursor = path_copy;
        if (*cursor == '/') {
            cursor++;
        } else {
            /* A relative path component after the root is treated as a child of
             * root, so jump back to the start of the copy. */
            cursor = path_copy;
        }

        while (*cursor != '\0') {
            char *slash = strchr(cursor, '/');
            const char *component;
            size_t component_len;

            if (slash != NULL) {
                *slash = '\0';
            }

            component = cursor;
            component_len = strlen(component);
            if (component_len == 0) {
                /* Empty component between slashes (or a trailing slash). */
                if (slash == NULL) {
                    break;
                }
                cursor = slash + 1;
                continue;
            }
            if (component_len > V7_DIRSIZ) {
                fprintf(stderr, "v7fs_tool: component too long for V7: %s\n", component);
                close_v7_fs(&fs);
                return 1;
            }
            strcpy(child_name, component);

            if (lookup_in_dir(&fs, parent_ino, child_name, &child_ino) == 0) {
                struct v7_dinode existing;
                if (read_dinode(&fs, child_ino, &existing) != 0 ||
                    (existing.di_mode & V7_IFMT) != V7_IFDIR) {
                    fprintf(stderr, "v7fs_tool: not a directory: %s\n", v7_path);
                    close_v7_fs(&fs);
                    return 1;
                }
                parent_ino = child_ino;
            } else {
                struct v7_dinode din_tmp;
                uint16_t new_ino;

                new_ino = alloc_inode(&fs);
                if (new_ino == 0U) {
                    fprintf(stderr, "v7fs_tool: out of inodes\n");
                    close_v7_fs(&fs);
                    return 1;
                }
                memset(&din_tmp, 0, sizeof(din_tmp));
                din_tmp.di_mode = V7_IFDIR | (mode_bits & 07777U);
                din_tmp.di_nlink = 1;
                if (add_dir_entry(&fs, parent_ino, child_name, new_ino) != 0) {
                    close_v7_fs(&fs);
                    return 1;
                }
                if (write_dinode(&fs, new_ino, &din_tmp) != 0) {
                    close_v7_fs(&fs);
                    return 1;
                }
                parent_ino = new_ino;
            }

            if (slash == NULL) {
                break;
            }
            cursor = slash + 1;
        }
    }

    if (flush_superblock(&fs) != 0) {
        fprintf(stderr, "v7fs_tool: cannot flush superblock\n");
        close_v7_fs(&fs);
        return 1;
    }
    close_v7_fs(&fs);
    return 0;
}

static void print_usage(void)
{
    fprintf(stderr,
            "Usage:\n"
            "  v7fs_tool ls <image> <a|e> <dir_path>\n"
            "  v7fs_tool cat <image> <a|e> <file_path>\n"
            "  v7fs_tool put <image> <a|e> <host_file> <v7_path> <octal_mode>\n"
            "  v7fs_tool mknod <image> <a|e> <v7_path> <octal_mode> <major> <minor>\n"
            "  v7fs_tool check <image> <a|e>\n"
            "  v7fs_tool mkdir <image> <a|e> <dir_path> <octal_mode>\n");
}

int main(int argc, char **argv)
{
    if (argc < 4) {
        print_usage();
        return 1;
    }

    if (strcmp(argv[1], "ls") == 0 && argc == 5) {
        return cmd_ls(argv[2], argv[3], argv[4]);
    }
    if (strcmp(argv[1], "cat") == 0 && argc == 5) {
        return cmd_cat(argv[2], argv[3], argv[4]);
    }
    if (strcmp(argv[1], "put") == 0 && argc == 7) {
        return cmd_put(argv[2], argv[3], argv[4], argv[5], argv[6]);
    }
    if (strcmp(argv[1], "mknod") == 0 && argc == 8) {
        return cmd_mknod(argv[2], argv[3], argv[4], argv[5], argv[6], argv[7]);
    }
    if (strcmp(argv[1], "check") == 0 && argc == 4) {
        return cmd_check(argv[2], argv[3]);
    }
    if (strcmp(argv[1], "mkdir") == 0 && argc == 6) {
        return cmd_mkdir(argv[2], argv[3], argv[4], argv[5]);
    }

    print_usage();
    return 1;
}
