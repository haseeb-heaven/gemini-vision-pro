/* ReUnix project code; not part of original Research Unix V7.
 * Present the ReUnix X11 server back buffer on the QEMU/std VGA display of
 * the AT&T SVR4.2 (UnixWare 1.0) guest through the Bochs VBE banked window.
 * The preferred mode is 2560x1600 (the guest needs -vga std,vgamem_mb=64 or
 * more for it); REUNIX_VBE_MODE or /etc/reunix/vbe.conf ("WxH") can select
 * another mode, and modes the VGA memory cannot hold fall back to 1920x1080. */

#include "v7_sys.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int reunix_s4_sysi86(int cmd, int a1, int a2);

#define VBE_DEFAULT_W 2560U
#define VBE_DEFAULT_H 1600U
#define VBE_FALLBACK_W 1920U
#define VBE_FALLBACK_H 1080U
#define VBE_MIN_W 640U
#define VBE_MIN_H 480U
#define VBE_MAX_W 2560U
#define VBE_MAX_H 1600U
#define VBE_MAX_BYTES (VBE_MAX_W * VBE_MAX_H * 4U)
#define VBE_DEFAULT_VRAM (16U * 1024U * 1024U)
#define VBE_CONFIG_PATH "/etc/reunix/vbe.conf"

static uint32_t *vbe_win;
static uint32_t vbe_w;
static uint32_t vbe_h;

static inline void vbe_outw(uint16_t port, uint16_t v)
{
    __asm__ volatile("outw %0, %1" : : "a"(v), "Nd"(port));
}

static void vbe_write(uint16_t idx, uint16_t val)
{
    vbe_outw(0x1ce, idx);
    vbe_outw(0x1cf, val);
}

static uint16_t vbe_read(uint16_t idx)
{
    uint16_t v;
    vbe_outw(0x1ce, idx);
    __asm__ volatile("inw %1, %0" : "=a"(v) : "Nd"((uint16_t)0x1cf));
    return v;
}

static uint32_t vbe_mem_bytes(void)
{
    uint32_t blocks = vbe_read(0x0aU);
    if (blocks == 0U || blocks > 4096U)
        return VBE_DEFAULT_VRAM;
    return blocks * 65536U;
}

static int vbe_apply_mode(uint32_t w, uint32_t h)
{
    uint32_t need = w * h * 4U;
    if (need > vbe_mem_bytes())
        return 0;
    vbe_write(4, 0);
    vbe_write(1, (uint16_t)w);
    vbe_write(2, (uint16_t)h);
    vbe_write(3, 32);
    vbe_write(6, (uint16_t)w);
    vbe_write(7, (uint16_t)h);
    vbe_write(4, 0x41);
    if (vbe_read(1) != (uint16_t)w || vbe_read(2) != (uint16_t)h ||
        vbe_read(3) != 32U)
        return 0;
    return 1;
}

static int vbe_parse_mode(const char *text, uint32_t *out_w, uint32_t *out_h)
{
    uint32_t w = 0U;
    uint32_t h = 0U;

    if (text == NULL)
        return 0;
    while (*text == ' ' || *text == '\t' || *text == '\r' || *text == '\n')
        text++;
    if (*text < '0' || *text > '9')
        return 0;
    while (*text >= '0' && *text <= '9') {
        w = w * 10U + (uint32_t)(*text - '0');
        if (w > VBE_MAX_W)
            return 0;
        text++;
    }
    if (*text != 'x' && *text != 'X' && *text != '*')
        return 0;
    text++;
    if (*text < '0' || *text > '9')
        return 0;
    while (*text >= '0' && *text <= '9') {
        h = h * 10U + (uint32_t)(*text - '0');
        if (h > VBE_MAX_H)
            return 0;
        text++;
    }
    while (*text == ' ' || *text == '\t' || *text == '\r' || *text == '\n')
        text++;
    if (*text != '\0')
        return 0;
    if (w < VBE_MIN_W || h < VBE_MIN_H)
        return 0;
    if ((w & 7U) != 0U || (h & 7U) != 0U)
        return 0;
    if (w * h > VBE_MAX_BYTES / 4U)
        return 0;
    *out_w = w;
    *out_h = h;
    return 1;
}

static void vbe_read_config(char *buf, unsigned int size)
{
    int fd;
    int n;

    buf[0] = '\0';
    if (size < 2U)
        return;
    fd = v7_open(VBE_CONFIG_PATH, 0);
    if (fd < 0)
        return;
    n = v7_read(fd, buf, size - 1U);
    v7_close(fd);
    if (n > 0) {
        buf[n] = '\0';
        return;
    }
    buf[0] = '\0';
}

static void vbe_select_mode(uint32_t *out_w, uint32_t *out_h)
{
    const char *env = getenv("REUNIX_VBE_MODE");
    char conf[32];
    uint32_t w = VBE_DEFAULT_W;
    uint32_t h = VBE_DEFAULT_H;

    if (env != NULL && env[0] != '\0') {
        if (vbe_parse_mode(env, &w, &h)) {
            printf("REUNIX_S4_VBE mode env %ux%u\n", w, h);
            *out_w = w;
            *out_h = h;
            return;
        }
        printf("REUNIX_S4_VBE env mode '%s' invalid, trying config\n", env);
    }
    vbe_read_config(conf, sizeof(conf));
    if (conf[0] != '\0') {
        if (vbe_parse_mode(conf, &w, &h)) {
            printf("REUNIX_S4_VBE mode config %ux%u\n", w, h);
            *out_w = w;
            *out_h = h;
            return;
        }
        printf("REUNIX_S4_VBE config mode invalid, using %ux%u\n",
               VBE_DEFAULT_W, VBE_DEFAULT_H);
    }
    *out_w = VBE_DEFAULT_W;
    *out_h = VBE_DEFAULT_H;
}

int reunix_s4_vbe_init(uint32_t *out_w, uint32_t *out_h)
{
    int memfd;
    struct v7_mmap_req req;
    uint32_t w;
    uint32_t h;

    if (reunix_s4_sysi86(71, 4, 0x3000) < 0) {
        printf("REUNIX_S4_VBE iopl fail\n");
        return -1;
    }
    vbe_select_mode(&w, &h);
    if (!vbe_apply_mode(w, h)) {
        printf("REUNIX_S4_VBE mode %ux%u rejected, falling back\n", w, h);
        w = VBE_FALLBACK_W;
        h = VBE_FALLBACK_H;
        if (!vbe_apply_mode(w, h)) {
            printf("REUNIX_S4_VBE mode %ux%u rejected\n", w, h);
            return -1;
        }
    }
    memfd = v7_open("/dev/mem", 2);
    if (memfd < 0) {
        printf("REUNIX_S4_VBE mem open fail\n");
        return -1;
    }
    req.addr = 0;
    req.len = 0x10000U;
    req.prot = V7_PROT_READ | V7_PROT_WRITE;
    req.flags = V7_MAP_SHARED;
    req.fd = memfd;
    req.offset = 0x000a0000;
    vbe_win = (uint32_t *)(uintptr_t)v7_mmap_raw(&req);
    if (vbe_win == (uint32_t *)(uintptr_t)-1 || vbe_win == NULL) {
        printf("REUNIX_S4_VBE mmap fail\n");
        return -1;
    }
    vbe_w = w;
    vbe_h = h;
    printf("REUNIX_S4_VBE ready %ux%u\n", vbe_w, vbe_h);
    if (out_w != NULL)
        *out_w = vbe_w;
    if (out_h != NULL)
        *out_h = vbe_h;
    return 0;
}

void reunix_s4_vbe_present(const uint32_t *pixels, uint32_t w, uint32_t h)
{
    uint32_t total;
    uint32_t off = 0;
    uint32_t bank = 0;

    if (vbe_win == NULL || pixels == NULL || w != vbe_w || h != vbe_h)
        return;
    total = w * h * 4U;
    while (off < total) {
        uint32_t n = total - off;
        uint32_t i;
        if (n > 0x10000U)
            n = 0x10000U;
        vbe_write(5, (uint16_t)bank);
        for (i = 0; i < n / 4U; i++)
            vbe_win[i] = pixels[(off / 4U) + i];
        off += n;
        bank++;
    }
}
