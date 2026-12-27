/* ReUnix project code; not part of original Research Unix V7.
 * SVR4.2 mmap bridge for the ReUnix v7_mmap_req ABI. Anonymous mappings
 * use a static arena because AT&T SVR4.2 lacks MAP_ANON on i386. */

#include "v7_sys.h"
#include <stdint.h>

#define S4_ANON_ARENA_BYTES (4U * 1024U * 1024U)

static uint8_t s4_anon_arena[S4_ANON_ARENA_BYTES] __attribute__((aligned(4096)));
static uint32_t s4_anon_used;

int v7_s4_mmap_syscall(uint32_t addr, uint32_t len, int32_t prot,
                       int32_t flags, int32_t fd, int32_t offset);

uint32_t v7_mmap_raw(const struct v7_mmap_req *req)
{
    uint32_t addr;
    uint32_t len;
    uint32_t aligned;

    if (req == NULL)
        return (uint32_t)-1;
    if ((req->flags & V7_MAP_ANON) != 0) {
        len = req->len;
        if (len == 0U)
            return (uint32_t)-1;
        aligned = (len + 4095U) & ~4095U;
        if (aligned > S4_ANON_ARENA_BYTES || s4_anon_used + aligned > S4_ANON_ARENA_BYTES)
            return (uint32_t)-1;
        addr = (uint32_t)(uintptr_t)(s4_anon_arena + s4_anon_used);
        s4_anon_used += aligned;
        return addr;
    }
    addr = (uint32_t)v7_s4_mmap_syscall(req->addr, req->len, req->prot,
                                        req->flags, req->fd, req->offset);
    return addr;
}

int v7_s4_munmap_syscall(uint32_t addr, uint32_t len);
int v7_s4_mprotect_syscall(uint32_t addr, uint32_t len, int32_t prot);

int v7_munmap(uint32_t addr, uint32_t len)
{
    uint32_t base = (uint32_t)(uintptr_t)s4_anon_arena;
    if (addr >= base && addr < base + S4_ANON_ARENA_BYTES)
        return 0;
    return v7_s4_munmap_syscall(addr, len);
}

int v7_mprotect(uint32_t addr, uint32_t len, int32_t prot)
{
    uint32_t base = (uint32_t)(uintptr_t)s4_anon_arena;
    if (addr >= base && addr < base + S4_ANON_ARENA_BYTES)
        return 0;
    return v7_s4_mprotect_syscall(addr, len, prot);
}
