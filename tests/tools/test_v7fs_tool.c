/* ReUnix project code; not part of original Research Unix V7. */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_harness.h"

#ifndef REUNIX_V7FS_TOOL_BIN
#define REUNIX_V7FS_TOOL_BIN "./v7fs_tool"
#endif

#ifndef REUNIX_TEST_OUTPUT_DIR
#define REUNIX_TEST_OUTPUT_DIR "."
#endif

#define V7_BSIZE 512U

/* Build a minimal synthetic 64-block V7 filesystem image (raw, no MBR). */
static void create_synthetic_v7_image(const char *path)
{
    uint8_t disk[64 * V7_BSIZE];
    uint8_t *sb = disk + V7_BSIZE;
    uint8_t *root_ino_slot = disk + 2U * V7_BSIZE + 1U * 64U; /* ino 2 */
    uint8_t *root_dir_blk = disk + 4U * V7_BSIZE;
    uint16_t s_isize = 4U;
    int32_t s_fsize = 64;
    int16_t s_nfree = 10;
    int32_t s_free[50];
    int16_t s_ninode = 4;
    uint16_t s_inode[100];
    int32_t s_tfree = 10;
    uint16_t s_tinode = 4;
    FILE *file;

    memset(disk, 0, sizeof(disk));
    memset(s_free, 0, sizeof(s_free));
    memset(s_inode, 0, sizeof(s_inode));
    for (int i = 0; i < 10; i++) {
        s_free[i] = 5 + i;
    }
    for (int i = 0; i < 4; i++) {
        s_inode[i] = (uint16_t)(3 + i);
    }

    memcpy(sb + 0, &s_isize, 2U);
    memcpy(sb + 4, &s_fsize, 4U);
    memcpy(sb + 8, &s_nfree, 2U);
    memcpy(sb + 12, s_free, sizeof(s_free));
    memcpy(sb + 212, &s_ninode, 2U);
    memcpy(sb + 214, s_inode, sizeof(s_inode));
    memcpy(sb + 424, &s_tfree, 4U);
    memcpy(sb + 428, &s_tinode, 2U);

    /* Root inode (ino 2): IFDIR | 0755, size 32, addr[0] = block 4 */
    {
        uint16_t mode = 0040755U;
        int16_t nlink = 2;
        int32_t size = 32;
        memcpy(root_ino_slot + 0, &mode, 2U);
        memcpy(root_ino_slot + 2, &nlink, 2U);
        memcpy(root_ino_slot + 8, &size, 4U);
        root_ino_slot[12] = 4U;
    }

    /* Root directory entries: "." and ".." */
    {
        uint16_t ino2 = 2U;
        memcpy(root_dir_blk + 0, &ino2, 2U);
        root_dir_blk[2] = '.';
        memcpy(root_dir_blk + 16, &ino2, 2U);
        root_dir_blk[18] = '.';
        root_dir_blk[19] = '.';
    }

    file = fopen(path, "wb");
    UDE_CHECK(file != NULL);
    if (file != NULL) {
        fwrite(disk, 1U, sizeof(disk), file);
        fclose(file);
    }
}


/* Build a 305-block synthetic V7 image whose free list chains through 300
 * blocks (4 and 6..304), with the root directory at block 5. This is large
 * enough for a 296-block file that needs single and double indirection and
 * drains the entire free list. */
static void create_chained_v7_image(const char *path)
{
    const uint32_t fsize = 305U;
    const uint32_t isize = 4U;
    const uint32_t root_block = 5U;
    uint8_t *disk = calloc((size_t)fsize * V7_BSIZE, 1U);
    uint8_t *sb;
    uint8_t *root_ino_slot;
    uint8_t *root_dir_blk;
    int32_t free_blocks[300];
    uint32_t nfree_blocks = 0U;
    uint32_t b;
    uint32_t chunks;
    uint32_t k;
    FILE *file;

    UDE_CHECK(disk != NULL);
    if (disk == NULL) {
        return;
    }
    sb = disk + V7_BSIZE;
    root_ino_slot = disk + 2U * V7_BSIZE + 1U * 64U;
    root_dir_blk = disk + root_block * V7_BSIZE;
    for (b = isize; b < fsize; b++) {
        if (b != root_block) {
            free_blocks[nfree_blocks++] = (int32_t)b;
        }
    }
    UDE_CHECK_EQUAL_INT(300, nfree_blocks);
    chunks = nfree_blocks / 50U;

    {
        uint16_t s_isize = (uint16_t)isize;
        int32_t s_fsize = (int32_t)fsize;
        int16_t s_nfree = 50;
        int16_t s_ninode = 4;
        uint16_t s_inode[100];
        int32_t s_free[50];
        uint32_t i;

        memset(s_inode, 0, sizeof(s_inode));
        for (i = 0U; i < 4U; i++) {
            s_inode[i] = (uint16_t)(3U + i);
        }
        for (i = 0U; i < 50U; i++) {
            s_free[i] = free_blocks[i];
        }
        memcpy(sb + 0, &s_isize, 2U);
        memcpy(sb + 4, &s_fsize, 4U);
        memcpy(sb + 8, &s_nfree, 2U);
        memcpy(sb + 12, s_free, sizeof(s_free));
        memcpy(sb + 212, &s_ninode, 2U);
        memcpy(sb + 214, s_inode, sizeof(s_inode));
    }
    for (k = 1U; k <= chunks; k++) {
        int32_t chain_block = free_blocks[(k - 1U) * 50U];
        uint8_t *chain = disk + (uint32_t)chain_block * V7_BSIZE;
        int16_t df_nfree;
        int32_t df_free[50];

        memset(df_free, 0, sizeof(df_free));
        if (k < chunks) {
            uint32_t i;
            df_nfree = 50;
            for (i = 0U; i < 50U; i++) {
                df_free[i] = free_blocks[k * 50U + i];
            }
        } else {
            df_nfree = 1;
            df_free[0] = 0;
        }
        memcpy(chain + 0, &df_nfree, 2U);
        memcpy(chain + 4, df_free, sizeof(df_free));
    }
    {
        uint16_t mode = 0040755U;
        int16_t nlink = 2;
        int32_t size = 32;
        memcpy(root_ino_slot + 0, &mode, 2U);
        memcpy(root_ino_slot + 2, &nlink, 2U);
        memcpy(root_ino_slot + 8, &size, 4U);
        root_ino_slot[12] = (uint8_t)root_block;
    }
    {
        uint16_t ino2 = 2U;
        memcpy(root_dir_blk + 0, &ino2, 2U);
        root_dir_blk[2] = '.';
        memcpy(root_dir_blk + 16, &ino2, 2U);
        root_dir_blk[18] = '.';
        root_dir_blk[19] = '.';
    }

    file = fopen(path, "wb");
    UDE_CHECK(file != NULL);
    if (file != NULL) {
        fwrite(disk, 1U, (size_t)fsize * V7_BSIZE, file);
        fclose(file);
    }
    free(disk);
}

static void run_large_image_tests(void)
{
    const uint32_t payload_size = 296U * V7_BSIZE;
    char img_path[1024];
    char payload_path[1024];
    char small_path[1024];
    char cat_path[1024];
    char command[4096];
    uint8_t *payload;
    uint8_t *small;
    FILE *file;
    uint32_t i;

    snprintf(img_path, sizeof(img_path), "%s/chained_v7.img", REUNIX_TEST_OUTPUT_DIR);
    snprintf(payload_path, sizeof(payload_path), "%s/large_payload.bin", REUNIX_TEST_OUTPUT_DIR);
    snprintf(small_path, sizeof(small_path), "%s/small_payload.txt", REUNIX_TEST_OUTPUT_DIR);
    snprintf(cat_path, sizeof(cat_path), "%s/large_cat.bin", REUNIX_TEST_OUTPUT_DIR);

    create_chained_v7_image(img_path);
    payload = malloc(payload_size);
    small = malloc(6U);
    UDE_CHECK(payload != NULL);
    UDE_CHECK(small != NULL);
    if (payload == NULL || small == NULL) {
        free(payload);
        free(small);
        return;
    }
    for (i = 0U; i < payload_size; i++) {
        payload[i] = (uint8_t)((i * 7U + 3U) & 0xffU);
    }
    memcpy(small, "small\n", 6U);
    file = fopen(payload_path, "wb");
    UDE_CHECK(file != NULL);
    if (file != NULL) {
        fwrite(payload, 1U, payload_size, file);
        fclose(file);
    }
    file = fopen(small_path, "wb");
    UDE_CHECK(file != NULL);
    if (file != NULL) {
        fwrite(small, 1U, 6U, file);
        fclose(file);
    }

    snprintf(command, sizeof(command), "\"%s\" put \"%s\" a \"%s\" /huge.bin 0644",
             REUNIX_V7FS_TOOL_BIN, img_path, payload_path);
    UDE_CHECK_EQUAL_INT(0, system(command));

    snprintf(command, sizeof(command), "\"%s\" check \"%s\" a > \"%s\" 2>&1",
             REUNIX_V7FS_TOOL_BIN, img_path, cat_path);
    UDE_CHECK_EQUAL_INT(0, system(command));

    snprintf(command, sizeof(command), "\"%s\" cat \"%s\" a /huge.bin > \"%s\"",
             REUNIX_V7FS_TOOL_BIN, img_path, cat_path);
    UDE_CHECK_EQUAL_INT(0, system(command));
    {
        uint8_t *readback = malloc(payload_size);
        UDE_CHECK(readback != NULL);
        if (readback != NULL) {
            size_t got;
            file = fopen(cat_path, "rb");
            UDE_CHECK(file != NULL);
            got = file != NULL ? fread(readback, 1U, payload_size, file) : 0U;
            if (file != NULL) {
                fclose(file);
            }
            UDE_CHECK_EQUAL_INT((long)payload_size, (long)got);
            UDE_CHECK_EQUAL_INT(0, memcmp(readback, payload, payload_size));
            free(readback);
        }
    }

    /* Overwrite the huge file with a tiny one. This frees all 300 blocks,
     * including block 4 (the first data block at s_isize), and must leave a
     * consistent free list. */
    snprintf(command, sizeof(command), "\"%s\" put \"%s\" a \"%s\" /huge.bin 0644",
             REUNIX_V7FS_TOOL_BIN, img_path, small_path);
    UDE_CHECK_EQUAL_INT(0, system(command));
    snprintf(command, sizeof(command), "\"%s\" check \"%s\" a > \"%s\" 2>&1",
             REUNIX_V7FS_TOOL_BIN, img_path, cat_path);
    UDE_CHECK_EQUAL_INT(0, system(command));
    snprintf(command, sizeof(command), "\"%s\" cat \"%s\" a /huge.bin > \"%s\"",
             REUNIX_V7FS_TOOL_BIN, img_path, cat_path);
    UDE_CHECK_EQUAL_INT(0, system(command));
    {
        char check_small[16];
        memset(check_small, 0, sizeof(check_small));
        file = fopen(cat_path, "rb");
        UDE_CHECK(file != NULL);
        if (file != NULL) {
            (void)fread(check_small, 1U, 6U, file);
            fclose(file);
            UDE_CHECK_EQUAL_INT(0, memcmp(check_small, "small\n", 6U));
        }
    }

    /* The checker must report a corrupted superblock free count. */
    {
        FILE *raw = fopen(img_path, "r+b");
        int16_t bad_nfree = 99;
        UDE_CHECK(raw != NULL);
        if (raw != NULL) {
            fseek(raw, (long)V7_BSIZE + 8, SEEK_SET);
            fwrite(&bad_nfree, 2U, 1U, raw);
            fclose(raw);
        }
        snprintf(command, sizeof(command), "\"%s\" check \"%s\" a >/dev/null 2>&1",
                 REUNIX_V7FS_TOOL_BIN, img_path);
        UDE_CHECK_EQUAL_INT(1, system(command) != 0 ? 1 : 0);
    }
    free(payload);
    free(small);
}


static void test_cli_errors(void)
{
    char img[1024];
    char empty[1024];
    char out[1024];
    char command[4096];
    FILE *file;

    snprintf(img, sizeof(img), "%s/errors.img", REUNIX_TEST_OUTPUT_DIR);
    snprintf(empty, sizeof(empty), "%s/empty_input.bin", REUNIX_TEST_OUTPUT_DIR);
    snprintf(out, sizeof(out), "%s/errors_out.txt", REUNIX_TEST_OUTPUT_DIR);
    create_synthetic_v7_image(img);
    file = fopen(empty, "wb");
    UDE_CHECK(file != NULL);
    if (file != NULL) {
        fclose(file);
    }

    snprintf(command, sizeof(command), "\"%s\" >/dev/null 2>&1", REUNIX_V7FS_TOOL_BIN);
    UDE_CHECK(system(command) != 0);
    snprintf(command, sizeof(command), "\"%s\" bogus \"%s\" a >/dev/null 2>&1",
             REUNIX_V7FS_TOOL_BIN, img);
    UDE_CHECK(system(command) != 0);
    snprintf(command, sizeof(command), "\"%s\" ls \"%s\" a >/dev/null 2>&1",
             REUNIX_V7FS_TOOL_BIN, img);
    UDE_CHECK(system(command) != 0);
    snprintf(command, sizeof(command), "\"%s\" ls \"%s\" a /missing >/dev/null 2>&1",
             REUNIX_V7FS_TOOL_BIN, img);
    UDE_CHECK(system(command) != 0);
    snprintf(command, sizeof(command), "\"%s\" ls \"%s\" z / >/dev/null 2>&1",
             REUNIX_V7FS_TOOL_BIN, img);
    UDE_CHECK(system(command) != 0);
    snprintf(command, sizeof(command), "\"%s\" cat \"%s\" a /missing >/dev/null 2>&1",
             REUNIX_V7FS_TOOL_BIN, img);
    UDE_CHECK(system(command) != 0);
    snprintf(command, sizeof(command), "\"%s\" cat \"%s\" z /x >/dev/null 2>&1",
             REUNIX_V7FS_TOOL_BIN, img);
    UDE_CHECK(system(command) != 0);
    snprintf(command, sizeof(command), "\"%s\" put \"%s\" a \"%s/missing\" /x 0644 >/dev/null 2>&1",
             REUNIX_V7FS_TOOL_BIN, img, REUNIX_TEST_OUTPUT_DIR);
    UDE_CHECK(system(command) != 0);
    snprintf(command, sizeof(command), "\"%s\" put \"%s\" a \"%s\" relative 0644 >/dev/null 2>&1",
             REUNIX_V7FS_TOOL_BIN, img, empty);
    UDE_CHECK(system(command) != 0);
    snprintf(command, sizeof(command), "\"%s\" put \"%s\" a \"%s\" /trailing/ 0644 >/dev/null 2>&1",
             REUNIX_V7FS_TOOL_BIN, img, empty);
    UDE_CHECK(system(command) != 0);
    snprintf(command, sizeof(command), "\"%s\" put \"%s\" a \"%s\" /this-name-is-too-long 0644 >/dev/null 2>&1",
             REUNIX_V7FS_TOOL_BIN, img, empty);
    UDE_CHECK(system(command) != 0);
    snprintf(command, sizeof(command), "\"%s\" put \"%s\" a \"%s\" /missing/child 0644 >/dev/null 2>&1",
             REUNIX_V7FS_TOOL_BIN, img, empty);
    UDE_CHECK(system(command) != 0);
    snprintf(command, sizeof(command), "\"%s\" put \"%s\" a \"%s\" /empty 0644",
             REUNIX_V7FS_TOOL_BIN, img, empty);
    UDE_CHECK_EQUAL_INT(0, system(command));
    snprintf(command, sizeof(command), "\"%s\" cat \"%s\" a /empty > \"%s\"",
             REUNIX_V7FS_TOOL_BIN, img, out);
    UDE_CHECK_EQUAL_INT(0, system(command));
    snprintf(command, sizeof(command), "\"%s\" mknod \"%s\" a relative 020666 1 0 >/dev/null 2>&1",
             REUNIX_V7FS_TOOL_BIN, img);
    UDE_CHECK(system(command) != 0);
    snprintf(command, sizeof(command), "\"%s\" mknod \"%s\" a /dev0 020666 1 0",
             REUNIX_V7FS_TOOL_BIN, img);
    UDE_CHECK_EQUAL_INT(0, system(command));
    snprintf(command, sizeof(command), "\"%s\" mknod \"%s\" a /dev0 020666 2 3",
             REUNIX_V7FS_TOOL_BIN, img);
    UDE_CHECK_EQUAL_INT(0, system(command));
    snprintf(command, sizeof(command), "\"%s\" ls \"%s\" a /dev0 >/dev/null 2>&1",
             REUNIX_V7FS_TOOL_BIN, img);
    UDE_CHECK(system(command) != 0);
    snprintf(command, sizeof(command), "\"%s\" ls \"%s\" a / > \"%s\" 2>&1",
             REUNIX_V7FS_TOOL_BIN, img, out);
    UDE_CHECK_EQUAL_INT(0, system(command));
    snprintf(command, sizeof(command), "\"%s\" check \"%s\" a >/dev/null 2>&1",
             REUNIX_V7FS_TOOL_BIN, out);
    UDE_CHECK(system(command) != 0);
}

static void test_nested_mkdir(void)
{
    char img_path[1024];
    char payload_path[1024];
    char ls_path[1024];
    char cat_path[1024];
    char command[3072];
    char ls_out[512];
    char read_back[64];
    FILE *file;
    size_t got;

    snprintf(img_path, sizeof(img_path), "%s/nested_mkdir.img", REUNIX_TEST_OUTPUT_DIR);
    snprintf(payload_path, sizeof(payload_path), "%s/nested_payload.txt", REUNIX_TEST_OUTPUT_DIR);
    snprintf(ls_path, sizeof(ls_path), "%s/nested_ls.txt", REUNIX_TEST_OUTPUT_DIR);
    snprintf(cat_path, sizeof(cat_path), "%s/nested_cat.txt", REUNIX_TEST_OUTPUT_DIR);

    create_synthetic_v7_image(img_path);

    file = fopen(payload_path, "wb");
    UDE_CHECK(file != NULL);
    if (file != NULL) {
        fputs("nested\n", file);
        fclose(file);
    }

    snprintf(command, sizeof(command),
             "\"%s\" mkdir \"%s\" a /usr/share/glib-2.0 0755",
             REUNIX_V7FS_TOOL_BIN, img_path);
    UDE_CHECK_EQUAL_INT(0, system(command));

    snprintf(command, sizeof(command),
             "\"%s\" put \"%s\" a \"%s\" /usr/share/glib-2.0/marco.xml 0644",
             REUNIX_V7FS_TOOL_BIN, img_path, payload_path);
    UDE_CHECK_EQUAL_INT(0, system(command));

    snprintf(command, sizeof(command),
             "\"%s\" ls \"%s\" a /usr/share/glib-2.0 > \"%s\"",
             REUNIX_V7FS_TOOL_BIN, img_path, ls_path);
    UDE_CHECK_EQUAL_INT(0, system(command));
    memset(ls_out, 0, sizeof(ls_out));
    file = fopen(ls_path, "rb");
    UDE_CHECK(file != NULL);
    if (file != NULL) {
        got = fread(ls_out, 1U, sizeof(ls_out) - 1U, file);
        (void)got;
        fclose(file);
        UDE_CHECK(strstr(ls_out, "marco.xml") != NULL);
    }

    snprintf(command, sizeof(command),
             "\"%s\" ls \"%s\" a /usr/share > \"%s\"",
             REUNIX_V7FS_TOOL_BIN, img_path, ls_path);
    UDE_CHECK_EQUAL_INT(0, system(command));
    memset(ls_out, 0, sizeof(ls_out));
    file = fopen(ls_path, "rb");
    UDE_CHECK(file != NULL);
    if (file != NULL) {
        got = fread(ls_out, 1U, sizeof(ls_out) - 1U, file);
        (void)got;
        fclose(file);
        UDE_CHECK(strstr(ls_out, "glib-2.0") != NULL);
    }

    snprintf(command, sizeof(command),
             "\"%s\" cat \"%s\" a /usr/share/glib-2.0/marco.xml > \"%s\"",
             REUNIX_V7FS_TOOL_BIN, img_path, cat_path);
    UDE_CHECK_EQUAL_INT(0, system(command));
    memset(read_back, 0, sizeof(read_back));
    file = fopen(cat_path, "rb");
    UDE_CHECK(file != NULL);
    if (file != NULL) {
        fread(read_back, 1U, sizeof(read_back) - 1U, file);
        fclose(file);
        UDE_CHECK_EQUAL_INT(0, strcmp(read_back, "nested\n"));
    }
}

int main(void)
{
    char img_path[1024];
    char payload_path[1024];
    char cat_path[1024];
    char command[3072];
    FILE *file;
    char read_back[64];

    snprintf(img_path, sizeof(img_path), "%s/synthetic_v7.img", REUNIX_TEST_OUTPUT_DIR);
    snprintf(payload_path, sizeof(payload_path), "%s/payload.txt", REUNIX_TEST_OUTPUT_DIR);
    snprintf(cat_path, sizeof(cat_path), "%s/cat_out.txt", REUNIX_TEST_OUTPUT_DIR);

    create_synthetic_v7_image(img_path);

    file = fopen(payload_path, "wb");
    UDE_CHECK(file != NULL);
    if (file != NULL) {
        fputs("Hello V7/x86!\n", file);
        fclose(file);
    }

    snprintf(command, sizeof(command), "\"%s\" put \"%s\" a \"%s\" /hello.txt 0644",
             REUNIX_V7FS_TOOL_BIN, img_path, payload_path);
    UDE_CHECK_EQUAL_INT(0, system(command));

    snprintf(command, sizeof(command), "\"%s\" mknod \"%s\" a /fb0 020666 8 0",
             REUNIX_V7FS_TOOL_BIN, img_path);
    UDE_CHECK_EQUAL_INT(0, system(command));

    snprintf(command, sizeof(command), "\"%s\" ls \"%s\" a / > /dev/null",
             REUNIX_V7FS_TOOL_BIN, img_path);
    UDE_CHECK_EQUAL_INT(0, system(command));

    /* Regression tests for destructive overwrites: put/mknod must refuse
     * existing directories and put must refuse existing special nodes,
     * leaving the image intact. */
    snprintf(command, sizeof(command),
             "\"%s\" put \"%s\" a \"%s\" / 0644 >/dev/null 2>&1",
             REUNIX_V7FS_TOOL_BIN, img_path, payload_path);
    UDE_CHECK(system(command) != 0);

    snprintf(command, sizeof(command),
             "\"%s\" put \"%s\" a \"%s\" /fb0 0644 >/dev/null 2>&1",
             REUNIX_V7FS_TOOL_BIN, img_path, payload_path);
    UDE_CHECK(system(command) != 0);

    snprintf(command, sizeof(command),
             "\"%s\" mknod \"%s\" a / 020666 8 0 >/dev/null 2>&1",
             REUNIX_V7FS_TOOL_BIN, img_path);
    UDE_CHECK(system(command) != 0);

    snprintf(command, sizeof(command),
             "\"%s\" mknod \"%s\" a /hello.txt 020666 8 0 >/dev/null 2>&1",
             REUNIX_V7FS_TOOL_BIN, img_path);
    UDE_CHECK(system(command) != 0);

    /* Re-creating an existing special node stays idempotent for image builds. */
    snprintf(command, sizeof(command),
             "\"%s\" mknod \"%s\" a /fb0 020666 8 0 >/dev/null 2>&1",
             REUNIX_V7FS_TOOL_BIN, img_path);
    UDE_CHECK_EQUAL_INT(0, system(command));

    /* Open failure must return an error and must not double-free. */
    snprintf(command, sizeof(command),
             "\"%s\" put \"%s/missing_v7.img\" a \"%s\" /x 0644 >/dev/null 2>&1",
             REUNIX_V7FS_TOOL_BIN, REUNIX_TEST_OUTPUT_DIR, payload_path);
    UDE_CHECK(system(command) != 0);

    snprintf(command, sizeof(command), "\"%s\" ls \"%s\" a / > /dev/null",
             REUNIX_V7FS_TOOL_BIN, img_path);
    UDE_CHECK_EQUAL_INT(0, system(command));

    snprintf(command, sizeof(command), "\"%s\" cat \"%s\" a /hello.txt > \"%s\"",
             REUNIX_V7FS_TOOL_BIN, img_path, cat_path);
    UDE_CHECK_EQUAL_INT(0, system(command));

    memset(read_back, 0, sizeof(read_back));
    file = fopen(cat_path, "rb");
    UDE_CHECK(file != NULL);
    if (file != NULL) {
        fread(read_back, 1U, sizeof(read_back) - 1U, file);
        fclose(file);
        UDE_CHECK_EQUAL_INT(0, strcmp(read_back, "Hello V7/x86!\n"));
    }

    run_large_image_tests();
    test_nested_mkdir();
    test_cli_errors();

    return ude_test_finish("v7fs_tool");
}
