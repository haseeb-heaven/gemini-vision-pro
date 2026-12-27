/* V7/x86 source code: see www.nordier.com/v7x86 for details. */
/* Copyright (c) 2007 Robert Nordier.  All rights reserved. */
/* Changed Codebase (ReUnix project): Mechanically modernized to C11. */

/*
 * Memory disk driver
 */

#include "../h/param.h"
#include "../h/systm.h"
#include "../h/buf.h"
#include "../h/dir.h"
#include "../h/user.h"

char *mdmem = (char *)(PHY + 0xe00000); /* memory to use */
int mdsz = 4096;		/* size in blocks */

struct buf mdtab;
struct buf rmdbuf;

int mdstrategy(register struct buf *bp)
{
	unsigned sz, x;

	sz = (bp->b_bcount + BMASK) >> BSHIFT;
	if (bp->b_blkno < 0 || (unsigned)bp->b_blkno > (unsigned)mdsz ||
	    sz > (unsigned)mdsz - (unsigned)bp->b_blkno) {
		bp->b_flags |= B_ERROR;
		iodone(bp);
		return 0;
	}
	bp->av_forw = NULL;
	x = bp->b_blkno << BSHIFT;
	if (bp->b_flags & B_READ)
		bcopy(mdmem + x, bp->b_un.b_addr, bp->b_bcount);
	else
		bcopy(bp->b_un.b_addr, mdmem + x, bp->b_bcount);
	bp->b_resid = 0;
	iodone(bp);
	return 0;
}

int mdread(dev_t dev)
{

	physio(mdstrategy, &rmdbuf, dev, B_READ);
	return 0;
}

int mdwrite(dev_t dev)
{

	physio(mdstrategy, &rmdbuf, dev, B_WRITE);
	return 0;
}
