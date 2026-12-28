/* UNIX V7 source code: see /COPYRIGHT or www.tuhs.org for details. */
/* Changes: Copyright (c) 1999 Robert Nordier. All rights reserved. */
/* Changed Codebase (ReUnix project): Mechanically modernized to C11 and added
 * Thompson-Ritchie Kernel -- ReUnix boot banner. */

#include "../h/param.h"
#include "../h/systm.h"
#include "../h/acct.h"
#include "../h/dir.h"
#include "../h/user.h"
#include "../h/inode.h"
#include "../h/proc.h"
#include "../h/seg.h"
#include "../h/map.h"
#include "../h/reg.h"
#include "../h/buf.h"
#include "reunix/mem_discovery.h"
#include "reunix/rtc_math.h"

extern int kend, phymem;
extern unsigned int extra_core_pts, e820_count;
extern struct reunix_e820_entry e820_entries[REUNIX_E820_MAX_ENTRIES];

unsigned int reunix_mem_detected_pages = 0U;
unsigned int reunix_mem_usable_pages = 0U;
unsigned int reunix_mem_reserved_pages = 0U;
unsigned int reunix_rtc_valid = 0U;

/*
 * Icode is the hex bootstrap
 * program executed in user mode
 * to bring up the system.
 */
int icode[] =
{
	0x186a106a,	/* push $initp; push $init */
	0xbb8006a,	/* push $0; mov $11,eax */
	0xcd000000,	/* int $0x30 */
	0xfeeb30,	/* jmp . */
	0x18,		/* initp: init; 0 */
	0x0,
	0x6374652f,	/* init: </etc/init\0> */
	0x696e692f,
	0x74
};
int	szicode = sizeof(icode);

/*
 * Machine-dependent startup code
 */
void startup(void)
{
	int j;
	struct reunix_mem_region reserved[3];
	struct reunix_mem_discovery_result mem_res;

        outb(0x3f2, 0xc); /* XXX turn floppy drive motor off */
	printf("Thompson-Ritchie Kernel -- ReUnix\n");

	/*
	 * free all verified usable core pages, excluding kernel, BIOS/VGA hole,
	 * and extra core page tables placed at 0x100000 (page 256).
	 */
	j = btoc(kend) + 10;
	reserved[0].start_page = 16U;
	reserved[0].page_count = j > 16 ? (unsigned int)(j - 16) : 0U;
	reserved[1].start_page = 160U;
	reserved[1].page_count = 96U;
	reserved[2].start_page = 256U;
	reserved[2].page_count = extra_core_pts;

	reunix_mem_discover(e820_entries, e820_count, (unsigned int)phymem,
			    reserved, 3U, &mem_res);

	if (mem_res.usable_pages == 0U || mem_res.region_count == 0U)
		panic("reunix: no usable physical memory from E820");

	for (unsigned int r = 0U; r < mem_res.region_count; r++) {
		mfree(coremap, (int)mem_res.regions[r].page_count,
		      (int)mem_res.regions[r].start_page);
	}

	reunix_mem_detected_pages = mem_res.detected_pages;
	reunix_mem_usable_pages = mem_res.usable_pages;
	reunix_mem_reserved_pages = mem_res.reserved_pages;
	maxmem = (int)mem_res.usable_pages;

	printf("mem = %u KiB (detected=%u KiB, usable=%u KiB, reserved=%u KiB)\n",
	       mem_res.usable_pages * 4U,
	       mem_res.detected_pages * 4U,
	       mem_res.usable_pages * 4U,
	       mem_res.reserved_pages * 4U);
	if (MAXMEM < maxmem)
		maxmem = MAXMEM;
	mfree(swapmap, nswap, 1);
	swplo--;
}

/*
 * set up a physical address
 * into users virtual address space.
 */
void sysphys(void)
{
	if(!suser())
		return;
	u.u_error = EINVAL;
}

/*
 * Start the clock.
 */
void clkstart(void)
{
	unsigned c = (0x1234dd + HZ / 2) / HZ;

	void readrtc(void);
	/* 8253 pit counter 0 mode 3 */
	cli();
	outb(0x43, 0x36);
	outb(0x40, c);
	outb(0x40, c >> 8);
	sti();
	spl0();
	readrtc();
}

/*
 * Let a process handle a signal by simulating a call
 */
void sendsig(caddr_t p, int signo, int arg)
{
	register unsigned n;

	/*
	 * Historical handlers expect only a return address on the stack and
	 * return with a plain ret, so the stack pointer must be restored by
	 * that ret.  The libc dispatcher takes the signal number as a cdecl
	 * argument and cleans it with ret $4.
	 */
	n = u.u_ar0[ESP] - (arg ? 8 : 4);
	grow(n);
	suword((caddr_t)n, u.u_ar0[EIP]);
	if (arg)
		suword((caddr_t)(n + 4), signo);
	u.u_ar0[ESP] = n;
	u.u_ar0[EFL] &= ~TBIT;
	u.u_ar0[EIP] = (int)p;
}

/*
 * Set the canonical UTC system time from the CMOS real time clock.
 */
void readrtc(void)
{
	unsigned char sc, mn, hr, dm, mt, yr, cent, stat_b;
	unsigned char sc2, mn2, hr2, dm2, mt2, yr2, cent2;
	unsigned int utc_epoch = 0U;
	int guard;
	int stable = 0;

	reunix_rtc_valid = 0U;
	if ((inrtc(0xd) & 0x80) == 0) {
		printf("REUNIX_RTC_INVALID (battery)\n");
		return;
	}

	for (int attempt = 0; attempt < 4; attempt++) {
		guard = 100000;
		while ((inrtc(0xa) & 0x80) != 0 && --guard > 0)
			;
		sc = (unsigned char)inrtc(0);
		mn = (unsigned char)inrtc(2);
		hr = (unsigned char)inrtc(4);
		dm = (unsigned char)inrtc(7);
		mt = (unsigned char)inrtc(8);
		yr = (unsigned char)inrtc(9);
		cent = (unsigned char)inrtc(0x32);
		stat_b = (unsigned char)inrtc(0xb);

		guard = 100000;
		while ((inrtc(0xa) & 0x80) != 0 && --guard > 0)
			;
		sc2 = (unsigned char)inrtc(0);
		mn2 = (unsigned char)inrtc(2);
		hr2 = (unsigned char)inrtc(4);
		dm2 = (unsigned char)inrtc(7);
		mt2 = (unsigned char)inrtc(8);
		yr2 = (unsigned char)inrtc(9);
		cent2 = (unsigned char)inrtc(0x32);

		if (sc == sc2 && mn == mn2 && hr == hr2 && dm == dm2 &&
		    mt == mt2 && yr == yr2 && cent == cent2) {
			stable = 1;
			break;
		}
	}

	if (!stable) {
		printf("REUNIX_RTC_INVALID (unstable)\n");
		return;
	}
	if (!reunix_rtc_decode_registers(sc, mn, hr, dm, mt, yr, cent, stat_b, &utc_epoch)) {
		printf("REUNIX_RTC_INVALID (registers)\n");
		return;
	}
	if (utc_epoch > 0x7fffffffU) {
		printf("REUNIX_RTC_INVALID (range)\n");
		return;
	}

	time = (time_t)utc_epoch;
	reunix_rtc_valid = 1U;
	printf("REUNIX_RTC_OK utc=%u\n", utc_epoch);
}

int getrtc(int addr)
{
	int x;

	x = inrtc(addr);
	return (x >> 4) * 10 + (x & 15);
}

int inrtc(int addr)
{
	outb(0x70, addr);
	return inb(0x71);
}
