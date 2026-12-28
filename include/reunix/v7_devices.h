/* ReUnix project code; not part of original Research Unix V7.
 * Shared kernel/userland device ABI for /dev/fb0, /dev/mouse, and /dev/kbd. */

#ifndef REUNIX_V7_DEVICES_H
#define REUNIX_V7_DEVICES_H

#ifdef REUNIX_KERNEL
typedef unsigned int reunix_u32;
typedef int reunix_i32;
typedef unsigned short reunix_u16;
typedef short reunix_i16;
typedef unsigned char reunix_u8;
typedef signed char reunix_i8;
#else
#include <stdint.h>
typedef uint32_t reunix_u32;
typedef int32_t reunix_i32;
typedef uint16_t reunix_u16;
typedef int16_t reunix_i16;
typedef uint8_t reunix_u8;
typedef int8_t reunix_i8;
#endif

#define REUNIX_FB_IOCTL_GET_INFO 0x5201
#define REUNIX_FB_IOCTL_BLIT_RECT 0x5202
#define REUNIX_FB_IOCTL_GET_MEM_INFO 0x5203
#define REUNIX_FB_IOCTL_GET_TIME_INFO 0x5204
#define REUNIX_FB_IOCTL_WAIT_TICK 0x5205
#define REUNIX_FB_IOCTL_GET_CPU_STAT 0x5206
#define REUNIX_FB_IOCTL_GET_PROCS 0x5207
#define REUNIX_FB_IOCTL_GET_MOUNTS 0x5208
#define REUNIX_FB_IOCTL_SET_MODE 0x5209
#define REUNIX_FB_IOCTL_GET_MODES 0x520a

#define REUNIX_FB_MODE_MAX 8

struct reunix_fb_mode {
    reunix_u32 width;
    reunix_u32 height;
    reunix_u32 bpp;
};

struct reunix_fb_mode_list {
    reunix_u32 count;
    struct reunix_fb_mode modes[REUNIX_FB_MODE_MAX];
};

#define REUNIX_KBD_MOD_SHIFT 0x01U
#define REUNIX_KBD_MOD_CTRL 0x02U
#define REUNIX_KBD_MOD_ALT 0x04U

#define REUNIX_KBD_IOCTL_GET_LEDS 0x5301
#define REUNIX_KBD_IOCTL_SET_LEDS 0x5302

struct reunix_fb_info {
    reunix_u32 width;
    reunix_u32 height;
    reunix_u32 pitch;
    reunix_u32 bpp;
    reunix_u32 phys_addr;
};

struct reunix_fb_blit {
    reunix_i32 x;
    reunix_i32 y;
    reunix_u32 width;
    reunix_u32 height;
    reunix_u32 src_stride_pixels;
    const reunix_u32 *pixels;
};

struct reunix_mouse_event {
    reunix_i16 delta_x;
    reunix_i16 delta_y;
    reunix_u8 buttons;
    reunix_i8 wheel;
};

struct reunix_kbd_event {
    reunix_u8 scancode;
    reunix_u8 ascii;
    reunix_u8 pressed;
    reunix_u8 modifiers;
};

struct reunix_mem_info {
    reunix_u32 page_size;
    reunix_u32 detected_pages;
    reunix_u32 usable_pages;
    reunix_u32 free_pages;
    reunix_u32 used_pages;
    reunix_u32 reserved_pages;
};

struct reunix_time_info {
    reunix_u32 utc_epoch;
    reunix_u32 rtc_valid;
};

struct reunix_cpu_stat {
    reunix_u32 user_ticks;
    reunix_u32 nice_ticks;
    reunix_u32 sys_ticks;
    reunix_u32 idle_ticks;
    reunix_u32 disk_transfers[3];
    reunix_u32 disk_words[3];
    reunix_u32 uptime_seconds;
    reunix_u32 boot_time;
    reunix_u32 hz;
    reunix_u32 swap_total_blocks;
    reunix_u32 swap_free_blocks;
    reunix_u32 runnable_procs;
    reunix_u32 total_procs;
};

#define REUNIX_PROC_TABLE_CAP 32

struct reunix_proc_entry {
    reunix_i32 pid;
    reunix_i32 ppid;
    reunix_i32 uid;
    reunix_i32 pgrp;
    reunix_u8 state;
    reunix_i8 pri;
    reunix_i8 nice;
    reunix_u8 cpu;
    reunix_u32 time;
    reunix_u32 size_bytes;
    reunix_u32 utime_ticks;
    reunix_u32 stime_ticks;
    reunix_u16 flags;
    char name[16];
};

struct reunix_proc_table {
    reunix_u32 count;
    struct reunix_proc_entry entries[REUNIX_PROC_TABLE_CAP];
};

#define REUNIX_MOUNT_TABLE_CAP 8

struct reunix_mount_entry {
    reunix_u32 dev;
    reunix_u32 total_blocks;
    reunix_u32 free_blocks;
    reunix_u32 inode_blocks;
    reunix_u32 free_inodes;
    reunix_u32 readonly;
    char fname[8];
    char fpack[8];
};

struct reunix_mount_table {
    reunix_u32 count;
    struct reunix_mount_entry entries[REUNIX_MOUNT_TABLE_CAP];
};

#endif
