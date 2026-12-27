/* ReUnix project code; not part of original Research Unix V7.
 * Bochs/QEMU VBE linear framebuffer driver (/dev/fb0, char major 8).
 * Discovers the PCI VGA BAR0 physical address, maps it at 0x80000000 via
 * kernel page table slot 512, and programs 1280x720x32bpp mode. */

#define REUNIX_KERNEL
#include "../h/param.h"
#include "../h/systm.h"
#include "../h/dir.h"
#include "../h/user.h"
#include "../h/buf.h"
#include "../h/map.h"
#include "../h/proc.h"
#include "../h/mount.h"
#include "../h/filsys.h"
#include "../h/text.h"
#include "reunix/v7_devices.h"

extern unsigned int reunix_mem_detected_pages;
extern unsigned int reunix_mem_usable_pages;
extern unsigned int reunix_mem_reserved_pages;
extern unsigned int reunix_rtc_valid;

#define PCI_CONFIG_ADDR_PORT 0x0cf8
#define PCI_CONFIG_DATA_PORT 0x0cfc

#define BOCHS_VGA_VENDOR_ID 0x1234U
#define BOCHS_VGA_DEVICE_ID 0x1111U

#define VBE_DISPI_IOPORT_INDEX 0x01ce
#define VBE_DISPI_IOPORT_DATA 0x01cf

#define VBE_DISPI_INDEX_ID 0x0
#define VBE_DISPI_INDEX_XRES 0x1
#define VBE_DISPI_INDEX_YRES 0x2
#define VBE_DISPI_INDEX_BPP 0x3
#define VBE_DISPI_INDEX_ENABLE 0x4
#define VBE_DISPI_INDEX_VIRT_WIDTH 0x6
#define VBE_DISPI_INDEX_X_OFFSET 0x8
#define VBE_DISPI_INDEX_Y_OFFSET 0x9

#define VBE_DISPI_DISABLED 0x00U
#define VBE_DISPI_ENABLED 0x01U
#define VBE_DISPI_LFB_ENABLED 0x40U

#define REUNIX_FB_DEFAULT_WIDTH 1280U
#define REUNIX_FB_DEFAULT_HEIGHT 720U
#define REUNIX_FB_BPP 32U
#define REUNIX_FB_MAX_PAGES 1024U

#define REUNIX_FB_VIRT_BASE 0x80000000U
#define REUNIX_FB_PT_VADDR 0x7ff99000U

static unsigned int fb_width = REUNIX_FB_DEFAULT_WIDTH;
static unsigned int fb_height = REUNIX_FB_DEFAULT_HEIGHT;
static unsigned int fb_pitch = REUNIX_FB_DEFAULT_WIDTH * 4U;
static unsigned int fb_size_bytes = REUNIX_FB_DEFAULT_WIDTH * 4U * REUNIX_FB_DEFAULT_HEIGHT;

static const struct reunix_fb_mode fb_modes[] = {
    { 640U, 480U, REUNIX_FB_BPP },
    { 800U, 600U, REUNIX_FB_BPP },
    { 1024U, 768U, REUNIX_FB_BPP },
    { 1280U, 720U, REUNIX_FB_BPP },
};

#define REUNIX_FB_MODE_COUNT (sizeof(fb_modes) / sizeof(fb_modes[0]))

static unsigned int fb_phys_addr = 0U;
static int fb_open_count = 0;
static int fb_tick_chan = 0;
static volatile int fb_tick_waiting = 0;
static reunix_u32 fb_boot_time = 0U;

static void fb_tick_wakeup(caddr_t arg)
{
    wakeup(arg);
}

void reunix_fb_wake_idle(void)
{
    if (fb_tick_waiting) {
        wakeup((caddr_t)&fb_tick_chan);
    }
}

static unsigned int pci_read_config32(unsigned int bus, unsigned int device, unsigned int func, unsigned int offset)
{
    unsigned int address = 0x80000000U |
                           ((bus & 0xffU) << 16) |
                           ((device & 0x1fU) << 11) |
                           ((func & 0x07U) << 8) |
                           (offset & 0xfcU);
    outl(PCI_CONFIG_ADDR_PORT, address);
    return inl(PCI_CONFIG_DATA_PORT);
}

static unsigned int discover_bochs_vga_bar0(void)
{
    for (unsigned int device = 0U; device < 32U; device++) {
        unsigned int vendor_device = pci_read_config32(0U, device, 0U, 0x00U);
        unsigned int vendor = vendor_device & 0xffffU;
        unsigned int dev_id = (vendor_device >> 16) & 0xffffU;

        if (vendor == BOCHS_VGA_VENDOR_ID && dev_id == BOCHS_VGA_DEVICE_ID) {
            unsigned int bar0 = pci_read_config32(0U, device, 0U, 0x10U);
            return bar0 & ~0x0fU;
        }
    }
    return 0U;
}

static void vbe_write_reg(unsigned int index, unsigned int value)
{
    outw(VBE_DISPI_IOPORT_INDEX, (int)index);
    outw(VBE_DISPI_IOPORT_DATA, (int)value);
}

static void map_framebuffer_pages(unsigned int phys_base)
{
    volatile unsigned int *fb_page_table = (volatile unsigned int *)REUNIX_FB_PT_VADDR;

    for (unsigned int page = 0U; page < REUNIX_FB_MAX_PAGES; page++) {
        fb_page_table[page] = (phys_base + page * PGSZ) | 0x13U;
    }
    invd();
}

static void fb_program_mode(unsigned int width, unsigned int height, unsigned int bpp)
{
    vbe_write_reg(VBE_DISPI_INDEX_ENABLE, VBE_DISPI_DISABLED);
    vbe_write_reg(VBE_DISPI_INDEX_XRES, width);
    vbe_write_reg(VBE_DISPI_INDEX_YRES, height);
    vbe_write_reg(VBE_DISPI_INDEX_BPP, bpp);
    vbe_write_reg(VBE_DISPI_INDEX_VIRT_WIDTH, width);
    vbe_write_reg(VBE_DISPI_INDEX_X_OFFSET, 0U);
    vbe_write_reg(VBE_DISPI_INDEX_Y_OFFSET, 0U);
    vbe_write_reg(VBE_DISPI_INDEX_ENABLE, VBE_DISPI_ENABLED | VBE_DISPI_LFB_ENABLED);

    fb_width = width;
    fb_height = height;
    fb_pitch = width * 4U;
    fb_size_bytes = fb_pitch * height;

    {
        volatile unsigned int *dst = (volatile unsigned int *)REUNIX_FB_VIRT_BASE;
        unsigned int words = fb_size_bytes / 4U;
        for (unsigned int i = 0U; i < words; i++) {
            dst[i] = 0U;
        }
    }
}

static int fb_find_mode(unsigned int width, unsigned int height, unsigned int bpp)
{
    for (unsigned int i = 0U; i < REUNIX_FB_MODE_COUNT; i++) {
        if (fb_modes[i].width == width && fb_modes[i].height == height &&
            fb_modes[i].bpp == bpp) {
            return (int)i;
        }
    }
    return -1;
}


int fb_present(void)
{
    if (fb_phys_addr == 0U)
        fb_phys_addr = discover_bochs_vga_bar0();
    return fb_phys_addr != 0U;
}

int fbopen(dev_t dev, int flag)
{
    (void)flag;

    if (minor(dev) != 0) {
        u.u_error = ENXIO;
        return 0;
    }

    if (fb_phys_addr == 0U) {
        fb_phys_addr = discover_bochs_vga_bar0();
        if (fb_phys_addr == 0U) {
            u.u_error = ENXIO;
            return 0;
        }
        map_framebuffer_pages(fb_phys_addr);
    }

    if (fb_open_count == 0) {
        if (fb_boot_time == 0U && time > 0) {
            fb_boot_time = (reunix_u32)time;
        }
        fb_program_mode(REUNIX_FB_DEFAULT_WIDTH, REUNIX_FB_DEFAULT_HEIGHT, REUNIX_FB_BPP);
        printf("REUNIX_FB_OK %ux%ux%u phys=0x%x\n",
               fb_width, fb_height, REUNIX_FB_BPP, fb_phys_addr);
    }
    fb_open_count++;
    return 0;
}

int fbclose(dev_t dev, int flag)
{
    (void)dev;
    (void)flag;

    if (fb_open_count > 0) {
        fb_open_count--;
        if (fb_open_count == 0) {
            vbe_write_reg(VBE_DISPI_INDEX_ENABLE, VBE_DISPI_DISABLED);
        }
    }
    return 0;
}

int fbread(dev_t dev)
{
    (void)dev;
    u.u_error = EINVAL;
    return 0;
}

int fbwrite(dev_t dev)
{
    unsigned int offset;
    unsigned int count;

    (void)dev;
    if (fb_open_count == 0) {
        u.u_error = ENXIO;
        return 0;
    }
    if (u.u_offset < 0 || (unsigned long)u.u_offset >= fb_size_bytes) {
        return 0;
    }
    offset = (unsigned int)u.u_offset;
    count = (unsigned int)u.u_count;
    if (count > fb_size_bytes - offset) {
        count = fb_size_bytes - offset;
    }
    iomove((caddr_t)(REUNIX_FB_VIRT_BASE + offset), (int)count, B_WRITE);
    return 0;
}

int fbioctl(dev_t dev, int cmd, caddr_t addr, int flag)
{
    (void)dev;
    (void)flag;

    if (fb_open_count == 0) {
        u.u_error = ENXIO;
        return 0;
    }

    if (cmd == REUNIX_FB_IOCTL_GET_INFO) {
        struct reunix_fb_info info;
        info.width = fb_width;
        info.height = fb_height;
        info.pitch = fb_pitch;
        info.bpp = REUNIX_FB_BPP;
        info.phys_addr = fb_phys_addr;
        if (copyout((caddr_t)&info, addr, sizeof(info)) < 0) {
            u.u_error = EFAULT;
        }
        return 0;
    }

    if (cmd == REUNIX_FB_IOCTL_SET_MODE) {
        struct reunix_fb_mode mode;
        int found;

        /* ReUnix: the display mode is system-wide; only root may change it. */
        if (!suser())
            return 0;
        if (copyin(addr, (caddr_t)&mode, sizeof(mode)) < 0) {
            u.u_error = EFAULT;
            return 0;
        }
        found = fb_find_mode(mode.width, mode.height, mode.bpp);
        if (found < 0) {
            u.u_error = EINVAL;
            return 0;
        }
        if (mode.width != fb_width || mode.height != fb_height) {
            printf("REUNIX_FB_MODE %ux%ux%u\n", mode.width, mode.height, mode.bpp);
            fb_program_mode(fb_modes[found].width, fb_modes[found].height, fb_modes[found].bpp);
        }
        if (copyout((caddr_t)&mode, addr, sizeof(mode)) < 0) {
            u.u_error = EFAULT;
        }
        return 0;
    }

    if (cmd == REUNIX_FB_IOCTL_GET_MODES) {
        struct reunix_fb_mode_list list;
        list.count = (reunix_u32)REUNIX_FB_MODE_COUNT;
        for (unsigned int i = 0U; i < REUNIX_FB_MODE_COUNT; i++) {
            list.modes[i].width = fb_modes[i].width;
            list.modes[i].height = fb_modes[i].height;
            list.modes[i].bpp = fb_modes[i].bpp;
        }
        if (copyout((caddr_t)&list, addr, sizeof(list)) < 0) {
            u.u_error = EFAULT;
        }
        return 0;
    }

    if (cmd == REUNIX_FB_IOCTL_BLIT_RECT) {
        struct reunix_fb_blit blit;
        long long start_x;
        long long start_y;
        long long end_x;
        long long end_y;
        unsigned int copy_width;
        unsigned int row_bytes;

        if (copyin(addr, (caddr_t)&blit, sizeof(blit)) < 0) {
            u.u_error = EFAULT;
            return 0;
        }
        if (blit.pixels == NULL || blit.width == 0U || blit.height == 0U ||
            blit.src_stride_pixels < blit.width ||
            blit.width > 65535U || blit.height > 65535U ||
            blit.src_stride_pixels > 65535U) {
            u.u_error = EINVAL;
            return 0;
        }

        start_x = (long long)blit.x;
        start_y = (long long)blit.y;
        end_x = start_x + (long long)blit.width;
        end_y = start_y + (long long)blit.height;
        if (start_x < 0) {
            start_x = 0;
        }
        if (start_y < 0) {
            start_y = 0;
        }
        if (end_x > (long long)fb_width) {
            end_x = (long long)fb_width;
        }
        if (end_y > (long long)fb_height) {
            end_y = (long long)fb_height;
        }
        if (start_x >= end_x || start_y >= end_y) {
            return 0;
        }

        copy_width = (unsigned int)(end_x - start_x);
        row_bytes = copy_width * 4U;

        if (start_x == 0 && copy_width == fb_width &&
            blit.src_stride_pixels == fb_width) {
            unsigned int src_y0 = (unsigned int)(start_y - blit.y);
            unsigned int copy_height = (unsigned int)(end_y - start_y);
            const reunix_u32 *src_ptr = blit.pixels + src_y0 * blit.src_stride_pixels;
            reunix_u32 *dst_ptr = (reunix_u32 *)REUNIX_FB_VIRT_BASE +
                                  (unsigned int)start_y * fb_width;
            if (copyin((caddr_t)src_ptr, (caddr_t)dst_ptr,
                       (int)(copy_height * row_bytes)) < 0) {
                u.u_error = EFAULT;
                return 0;
            }
            return 0;
        }

        for (unsigned int row = (unsigned int)start_y; row < (unsigned int)end_y; row++) {
            unsigned int src_y = row - (unsigned int)blit.y;
            unsigned int src_x = (unsigned int)(start_x - blit.x);
            const reunix_u32 *src_ptr = blit.pixels + src_y * blit.src_stride_pixels + src_x;
            reunix_u32 *dst_ptr = (reunix_u32 *)REUNIX_FB_VIRT_BASE +
                                  row * fb_width + (unsigned int)start_x;
            if (copyin((caddr_t)src_ptr, (caddr_t)dst_ptr, (int)row_bytes) < 0) {
                u.u_error = EFAULT;
                return 0;
            }
        }
        return 0;
    }

    if (cmd == REUNIX_FB_IOCTL_GET_MEM_INFO) {
        struct reunix_mem_info minfo;
        reunix_u32 free_pages = 0U;
        int saved_ipl = spl7();

        for (int i = 0; i < CMAPSIZ; i++) {
            free_pages += coremap[i].m_size;
        }
        splx(saved_ipl);

        minfo.page_size = 4096U;
        minfo.detected_pages = reunix_mem_detected_pages;
        minfo.usable_pages = reunix_mem_usable_pages;
        minfo.free_pages = free_pages;
        minfo.used_pages = reunix_mem_usable_pages > free_pages
                               ? reunix_mem_usable_pages - free_pages
                               : 0U;
        minfo.reserved_pages = reunix_mem_reserved_pages;
        if (copyout((caddr_t)&minfo, addr, sizeof(minfo)) < 0) {
            u.u_error = EFAULT;
        }
        return 0;
    }

    if (cmd == REUNIX_FB_IOCTL_GET_TIME_INFO) {
        struct reunix_time_info tinfo;
        tinfo.utc_epoch = (reunix_u32)time;
        tinfo.rtc_valid = reunix_rtc_valid;
        if (copyout((caddr_t)&tinfo, addr, sizeof(tinfo)) < 0) {
            u.u_error = EFAULT;
        }
        return 0;
    }

    if (cmd == REUNIX_FB_IOCTL_WAIT_TICK) {
        int ticks = (addr != NULL) ? 1 : 6;
        int saved_ipl = spl6();
        fb_tick_waiting = 1;
        timeout(fb_tick_wakeup, (caddr_t)&fb_tick_chan, ticks);
        sleep((caddr_t)&fb_tick_chan, PZERO + 1);
        fb_tick_waiting = 0;
        splx(saved_ipl);
        return 0;
    }

    if (cmd == REUNIX_FB_IOCTL_GET_CPU_STAT) {
        static reunix_u32 fb_boot_epoch = 0U;
        struct reunix_cpu_stat cstat;
        reunix_u32 now_sec = (reunix_u32)time;
        reunix_u32 user_t = 0U;
        reunix_u32 nice_t = 0U;
        reunix_u32 sys_t = 0U;
        reunix_u32 idle_t = 0U;
        reunix_u32 swap_free = 0U;
        reunix_u32 total_p = 0U;
        reunix_u32 run_p = 0U;
        int saved_ipl;

        for (int i = 0; i < 8; i++) {
            user_t += (reunix_u32)dk_time[i];
            nice_t += (reunix_u32)dk_time[8 + i];
            sys_t += (reunix_u32)dk_time[16 + i];
            idle_t += (reunix_u32)dk_time[24 + i];
        }

        saved_ipl = spl7();
        for (int i = 0; i < SMAPSIZ && swapmap[i].m_size != 0U; i++) {
            swap_free += swapmap[i].m_size;
        }
        for (int i = 0; i < NPROC; i++) {
            if (proc[i].p_stat != 0) {
                total_p++;
                if (proc[i].p_stat == SRUN) {
                    run_p++;
                }
            }
        }
        splx(saved_ipl);

        cstat.user_ticks = user_t;
        cstat.nice_ticks = nice_t;
        cstat.sys_ticks = sys_t;
        cstat.idle_ticks = idle_t;
        for (int i = 0; i < 3; i++) {
            cstat.disk_transfers[i] = (reunix_u32)dk_numb[i];
            cstat.disk_words[i] = (reunix_u32)dk_wds[i];
        }
        if (fb_boot_epoch == 0U && now_sec > 0U) {
            fb_boot_epoch = now_sec;
        }
        cstat.uptime_seconds = (fb_boot_epoch > 0U && now_sec >= fb_boot_epoch)
                                   ? (now_sec - fb_boot_epoch)
                                   : 0U;
        cstat.boot_time = fb_boot_epoch;
        cstat.hz = (reunix_u32)HZ;
        cstat.swap_total_blocks = (reunix_u32)nswap;
        cstat.swap_free_blocks = swap_free;
        cstat.runnable_procs = run_p;
        cstat.total_procs = total_p;
        if (copyout((caddr_t)&cstat, addr, sizeof(cstat)) < 0) {
            u.u_error = EFAULT;
        }
        return 0;
    }

    if (cmd == REUNIX_FB_IOCTL_GET_PROCS) {
        struct reunix_proc_table ptable;
        reunix_u32 count = 0U;
        int saved_ipl = spl7();

        for (int i = 0; i < NPROC && count < REUNIX_PROC_TABLE_CAP; i++) {
            const struct proc *p = &proc[i];
            struct reunix_proc_entry *e;
            const char *pname = "proc";
            int j;
            if (p->p_stat == 0) {
                continue;
            }
            e = &ptable.entries[count++];
            e->pid = (reunix_i32)p->p_pid;
            e->ppid = (reunix_i32)p->p_ppid;
            e->uid = (reunix_i32)p->p_uid;
            e->pgrp = (reunix_i32)p->p_pgrp;
            e->state = (reunix_u8)p->p_stat;
            e->pri = (reunix_i8)p->p_pri;
            e->nice = (reunix_i8)p->p_nice;
            e->cpu = (reunix_u8)p->p_cpu;
            e->time = (reunix_u32)(unsigned char)p->p_time;
            e->size_bytes = ((reunix_u32)p->p_size +
                             (p->p_textp != NULL ? (reunix_u32)p->p_textp->x_size : 0U)) * 4096U;
            e->utime_ticks = (reunix_u32)p->p_utime;
            e->stime_ticks = (reunix_u32)p->p_stime;
            e->flags = (reunix_u16)p->p_flag;
            if (p->p_comm[0] != '\0') {
                for (j = 0; j < 14 && p->p_comm[j] != '\0'; j++) {
                    e->name[j] = p->p_comm[j];
                }
                e->name[j] = '\0';
            } else {
                if (p->p_pid == 0) {
                    pname = "swapper";
                } else if (p->p_pid == 1) {
                    pname = "init";
                } else if (p->p_stat == SIDL) {
                    pname = "idle";
                } else if (p->p_pid == u.u_procp->p_pid) {
                    pname = "ude";
                } else {
                    pname = "proc";
                }
                for (j = 0; j < 15 && pname[j] != '\0'; j++) {
                    e->name[j] = pname[j];
                }
                e->name[j] = '\0';
            }
        }
        splx(saved_ipl);
        ptable.count = count;
        if (copyout((caddr_t)&ptable, addr, sizeof(ptable)) < 0) {
            u.u_error = EFAULT;
        }
        return 0;
    }

    if (cmd == REUNIX_FB_IOCTL_GET_MOUNTS) {
        struct reunix_mount_table mtable;
        reunix_u32 count = 0U;

        for (int i = 0; i < NMOUNT && count < REUNIX_MOUNT_TABLE_CAP; i++) {
            const struct mount *mp = &mount[i];
            struct reunix_mount_entry *e;
            const struct filsys *fp;
            int j;
            if (mp->m_bufp == NULL) {
                continue;
            }
            fp = (const struct filsys *)mp->m_bufp->b_un.b_addr;
            if (fp == NULL) {
                continue;
            }
            e = &mtable.entries[count++];
            e->dev = (reunix_u32)mp->m_dev;
            e->total_blocks = (reunix_u32)fp->s_fsize;
            e->free_blocks = (reunix_u32)fp->s_tfree;
            e->inode_blocks = (reunix_u32)fp->s_isize;
            e->free_inodes = (reunix_u32)fp->s_tinode;
            e->readonly = (reunix_u32)(fp->s_ronly != 0 ? 1U : 0U);
            for (j = 0; j < 6; j++) {
                e->fname[j] = fp->s_fname[j];
                e->fpack[j] = fp->s_fpack[j];
            }
            e->fname[6] = '\0';
            e->fname[7] = '\0';
            e->fpack[6] = '\0';
            e->fpack[7] = '\0';
        }
        mtable.count = count;
        if (copyout((caddr_t)&mtable, addr, sizeof(mtable)) < 0) {
            u.u_error = EFAULT;
        }
        return 0;
    }

    u.u_error = ENOTTY;
    return 0;
}
