/* ReUnix project code; not part of original Research Unix V7.
 * SVR4.2 mmap bridge for the ReUnix v7_mmap_req ABI. AT&T SVR4.2 has no
 * MAP_ANON on i386, so anonymous mappings come from /dev/zero with MAP_SHARED
 * through the native mmap(2) syscall. */

#include "v7_sys.h"
#include <stdint.h>

#define S4_MAP_SHARED 0x01
#define S4_MAP_PRIVATE 0x02
#define S4_MAP_FIXED 0x10
#define S4_PROT_READ 0x1
#define S4_PROT_WRITE 0x2

int v7_s4_mmap_syscall(uint32_t addr, uint32_t len, int32_t prot,
                       int32_t flags, int32_t fd, int32_t offset);
int v7_s4_munmap_syscall(uint32_t addr, uint32_t len);
int v7_s4_mprotect_syscall(uint32_t addr, uint32_t len, int32_t prot);

void *
v7_s4_anon_map(uint32_t length)
{
    static int zero_fd = -2;
    uint32_t aligned;
    uint32_t addr;

    if (length == 0U)
        return NULL;
    aligned = (length + 4095U) & ~4095U;
    if (zero_fd == -2) {
        zero_fd = v7_open("/dev/zero", V7_O_RDWR);
    }
    if (zero_fd < 0)
        return NULL;
    addr = (uint32_t)v7_s4_mmap_syscall(0, aligned,
                                        S4_PROT_READ | S4_PROT_WRITE,
                                        S4_MAP_SHARED, zero_fd, 0);
    if (addr == (uint32_t)-1)
        return NULL;
    return (void *)(uintptr_t)addr;
}

uint32_t v7_mmap_raw(const struct v7_mmap_req *req)
{
    uint32_t addr;
    uint32_t aligned;

    if (req == NULL)
        return (uint32_t)-1;
    aligned = (req->len + 4095U) & ~4095U;
    if ((req->flags & V7_MAP_ANON) != 0) {
        void *mapped = v7_s4_anon_map(aligned);
        if (mapped == NULL)
            return (uint32_t)-1;
        return (uint32_t)(uintptr_t)mapped;
    }
    addr = (uint32_t)v7_s4_mmap_syscall(req->addr, req->len, req->prot,
                                        req->flags, req->fd, req->offset);
    return addr;
}

int v7_munmap(uint32_t addr, uint32_t len)
{
    return v7_s4_munmap_syscall(addr, len);
}

int v7_mprotect(uint32_t addr, uint32_t len, int32_t prot)
{
    return v7_s4_mprotect_syscall(addr, len, prot);
}
