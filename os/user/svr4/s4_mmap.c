/* ReUnix project code; not part of original Research Unix V7.
 * SVR4.2 mmap bridge for the ReUnix v7_mmap_req ABI. AT&T SVR4.2 has no
 * MAP_ANON on i386, so anonymous mappings come from /dev/zero with MAP_SHARED
 * through the native mmap(2) syscall.  UnixWare 1.0 has no swap area and caps
 * anonymous/user memory at whatever remains of the 64 MiB guest: once
 * /dev/zero refuses a mapping, fall back to a file-backed MAP_SHARED mapping
 * on the root filesystem, whose pages the VM can page out to disk. */

#include "v7_sys.h"
#include <errno.h>
#include <stdint.h>

#define S4_MAP_SHARED 0x01
#define S4_MAP_PRIVATE 0x02
#define S4_MAP_FIXED 0x10
#define S4_PROT_READ 0x1
#define S4_PROT_WRITE 0x2
#define S4_BACKING_BLOCK 4096U

extern int v7_errno;

int v7_s4_mmap_syscall(uint32_t addr, uint32_t len, int32_t prot,
                       int32_t flags, int32_t fd, int32_t offset);
int v7_s4_munmap_syscall(uint32_t addr, uint32_t len);
int v7_s4_mprotect_syscall(uint32_t addr, uint32_t len, int32_t prot);

static void
s4_backing_path(char *path, size_t capacity, unsigned int sequence)
{
    static const char prefix[] = "/tmp/.reunix-anon.";
    unsigned int values[2];
    size_t used = 0;
    unsigned int part;
    int i;

    values[0] = (unsigned int)v7_getpid();
    values[1] = sequence;
    for (i = 0; prefix[i] != '\0' && used + 1 < capacity; i++)
        path[used++] = prefix[i];
    for (part = 0; part < 2U; part++) {
        unsigned int value = values[part];

        if (part > 0U && used + 1 < capacity)
            path[used++] = '-';
        for (i = 0; i < 8 && used + 1 < capacity; i++) {
            unsigned int digit = (value >> 28) & 15U;

            path[used++] = (char)(digit < 10U ? '0' + digit : 'a' + digit - 10U);
            value <<= 4;
        }
    }
    path[used] = '\0';
}

static void *
s4_file_backed_map(uint32_t aligned)
{
    static unsigned int sequence;
    static const unsigned char zeros[S4_BACKING_BLOCK];
    char path[64];
    uint32_t written = 0;
    uint32_t addr;
    int fd;

    if (aligned < S4_BACKING_BLOCK)
        aligned = S4_BACKING_BLOCK;
    s4_backing_path(path, sizeof(path), sequence++);
    fd = v7_creat(path, 0600);
    if (fd < 0) {
        return NULL;
    }
    v7_close(fd);
    fd = v7_open(path, V7_O_RDWR);
    if (fd < 0) {
        return NULL;
    }
    while (written < aligned) {
        int chunk = (int)(aligned - written);
        int count;

        if (chunk > (int)S4_BACKING_BLOCK)
            chunk = (int)S4_BACKING_BLOCK;
        count = v7_write(fd, zeros, (size_t)chunk);
        if (count <= 0) {
            v7_close(fd);
            errno = EIO;
            return NULL;
        }
        written += (uint32_t)count;
    }
    addr = (uint32_t)v7_s4_mmap_syscall(0, aligned,
                                        S4_PROT_READ | S4_PROT_WRITE,
                                        S4_MAP_SHARED, fd, 0);
    v7_close(fd);
    if (addr == (uint32_t)-1) {
        errno = v7_errno != 0 ? v7_errno : ENOMEM;
        return NULL;
    }
    return (void *)(uintptr_t)addr;
}

void *
v7_s4_heap_map(uint32_t length)
{
    uint32_t aligned;

    if (length == 0U)
        return NULL;
    aligned = (length + 4095U) & ~4095U;
    return s4_file_backed_map(aligned);
}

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
    if (zero_fd >= 0) {
        addr = (uint32_t)v7_s4_mmap_syscall(0, aligned,
                                            S4_PROT_READ | S4_PROT_WRITE,
                                            S4_MAP_SHARED, zero_fd, 0);
        if (addr != (uint32_t)-1)
            return (void *)(uintptr_t)addr;
    }
    return s4_file_backed_map(aligned);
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
