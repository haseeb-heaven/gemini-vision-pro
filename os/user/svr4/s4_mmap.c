/* ReUnix project code; not part of original Research Unix V7.
 * SVR4.2 mmap bridge for the ReUnix v7_mmap_req ABI. Anonymous mappings
 * cannot come from the AT&T SVR4.2 kernel on i386, so each one is a
 * separately allocated host block that v7_munmap returns to the allocator.
 * An earlier static 4 MiB arena counted against the guest's per-process
 * memory limit in every binary, and a bump-only arena never reused the
 * space freed by the X server's window and pixmap buffers. */

#include "v7_sys.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define S4_ANON_MAX 512

struct s4_anon_map {
    uint8_t *base;
    uint32_t len;
};

static struct s4_anon_map s4_anon_maps[S4_ANON_MAX];

int v7_s4_mmap_syscall(uint32_t addr, uint32_t len, int32_t prot,
                       int32_t flags, int32_t fd, int32_t offset);

static int s4_anon_find(uint32_t addr)
{
    int i;
    for (i = 0; i < S4_ANON_MAX; i++) {
        uint32_t base = (uint32_t)(uintptr_t)s4_anon_maps[i].base;
        if (s4_anon_maps[i].base != NULL && addr >= base &&
            addr < base + s4_anon_maps[i].len)
            return i;
    }
    return -1;
}

uint32_t v7_mmap_raw(const struct v7_mmap_req *req)
{
    uint32_t addr;
    uint32_t len;
    uint32_t aligned;
    uint8_t *block;
    int slot;

    if (req == NULL)
        return (uint32_t)-1;
    if ((req->flags & V7_MAP_ANON) != 0) {
        len = req->len;
        if (len == 0U)
            return (uint32_t)-1;
        aligned = (len + 4095U) & ~4095U;
        if (aligned < len)
            return (uint32_t)-1;
        block = malloc(aligned);
        if (block == NULL)
            return (uint32_t)-1;
        memset(block, 0, aligned);
        for (slot = 0; slot < S4_ANON_MAX; slot++) {
            if (s4_anon_maps[slot].base == NULL)
                break;
        }
        if (slot == S4_ANON_MAX) {
            free(block);
            return (uint32_t)-1;
        }
        s4_anon_maps[slot].base = block;
        s4_anon_maps[slot].len = aligned;
        return (uint32_t)(uintptr_t)block;
    }
    addr = (uint32_t)v7_s4_mmap_syscall(req->addr, req->len, req->prot,
                                        req->flags, req->fd, req->offset);
    return addr;
}

int v7_s4_munmap_syscall(uint32_t addr, uint32_t len);
int v7_s4_mprotect_syscall(uint32_t addr, uint32_t len, int32_t prot);

int v7_munmap(uint32_t addr, uint32_t len)
{
    int slot = s4_anon_find(addr);
    if (slot >= 0) {
        if (addr == (uint32_t)(uintptr_t)s4_anon_maps[slot].base) {
            free(s4_anon_maps[slot].base);
            s4_anon_maps[slot].base = NULL;
            s4_anon_maps[slot].len = 0U;
        }
        return 0;
    }
    return v7_s4_munmap_syscall(addr, len);
}

int v7_mprotect(uint32_t addr, uint32_t len, int32_t prot)
{
    if (s4_anon_find(addr) >= 0)
        return 0;
    return v7_s4_mprotect_syscall(addr, len, prot);
}
