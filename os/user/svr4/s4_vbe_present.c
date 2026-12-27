/* ReUnix project code; not part of original Research Unix V7.
 * Present the ReUnix X11 server back buffer on the QEMU/std VGA display of
 * the AT&T SVR4.2 (UnixWare 1.0) guest through the Bochs VBE banked window. */

#include "v7_sys.h"
#include <stdint.h>
#include <stdio.h>

int reunix_s4_sysi86(int cmd, int a1, int a2);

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

int reunix_s4_vbe_init(uint32_t *out_w, uint32_t *out_h)
{
    int memfd;
    struct v7_mmap_req req;

    if (reunix_s4_sysi86(71, 4, 0x3000) < 0) {
        printf("REUNIX_S4_VBE iopl fail\n");
        return -1;
    }
    vbe_write(4, 0);
    vbe_write(1, 800);
    vbe_write(2, 600);
    vbe_write(3, 32);
    vbe_write(6, 800);
    vbe_write(7, 600);
    vbe_write(4, 0x41);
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
    printf("REUNIX_S4_VBE ready %ux%u\n", 800U, 600U);
    vbe_w = 800;
    vbe_h = 600;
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
