/* UNIX V7 source code: see /COPYRIGHT or www.tuhs.org for details. */
/* Changes: Copyright (c) 2007 Robert Nordier. All rights reserved. */
/* Changed Codebase (ReUnix project): C11-modernized device configuration table
 * generated from hd0conf. */

#include "../h/param.h"
#include "../h/systm.h"
#include "../h/buf.h"
#include "../h/tty.h"
#include "../h/conf.h"
#include "../h/proc.h"
#include "../h/text.h"
#include "../h/dir.h"
#include "../h/user.h"
#include "../h/file.h"
#include "../h/inode.h"
#include "../h/acct.h"

int nulldev(void);
int nodev(void);

#define NULL_BOPEN   ((int (*)(dev_t, int))(void (*)(void))nulldev)
#define NULL_BCLOSE  ((int (*)(dev_t, int))(void (*)(void))nulldev)
#define NULL_COPEN   ((int (*)(dev_t, int))(void (*)(void))nulldev)
#define NULL_CCLOSE  ((int (*)(dev_t, int))(void (*)(void))nulldev)
#define NODEV_CREAD  ((int (*)(dev_t))(void (*)(void))nodev)
#define NODEV_CWRITE ((int (*)(dev_t))(void (*)(void))nodev)
#define NODEV_CIOCTL ((int (*)(dev_t, int, caddr_t, int))(void (*)(void))nodev)
#define NULL_CSTOP   ((int (*)(struct tty *))(void (*)(void))nulldev)
#define NULL_LCLOSE  ((int (*)(struct tty *))(void (*)(void))nulldev)
#define NODEV_LIOCTL ((int (*)(int, struct tty *, caddr_t))(void (*)(void))nodev)

int hdopen(dev_t dev, int flag);
int hdstrategy(struct buf *bp);
extern struct buf hdtab;
int fdstrategy(struct buf *bp);
extern struct buf fdtab;
int mdstrategy(struct buf *bp);
extern struct buf mdtab;

struct bdevsw bdevsw[] =
{
    { hdopen,     NULL_BCLOSE, hdstrategy, &hdtab },   /* hd = 0 */
    { NULL_BOPEN, NULL_BCLOSE, fdstrategy, &fdtab },   /* fd = 1 */
    { NULL_BOPEN, NULL_BCLOSE, mdstrategy, &mdtab },   /* md = 2 */
    { 0, 0, 0, 0 }
};

int scopen(dev_t dev, int flag);
int scclose(dev_t dev, int flag);
int scread(dev_t dev);
int scwrite(dev_t dev);
int scioctl(dev_t dev, int cmd, caddr_t addr, int flag);

int mmread(dev_t dev);
int mmwrite(dev_t dev);

int syopen(dev_t dev, int flag);
int syread(dev_t dev);
int sywrite(dev_t dev);
int sysioctl(dev_t dev, int cmd, caddr_t addr, int flag);

int sropen(dev_t dev, int flag);
int srclose(dev_t dev, int flag);
int srread(dev_t dev);
int srwrite(dev_t dev);
int srioctl(dev_t dev, int cmd, caddr_t addr, int flag);
extern struct tty sr[];

int hdread(dev_t dev);
int hdwrite(dev_t dev);
int fdread(dev_t dev);
int fdwrite(dev_t dev);
int mdread(dev_t dev);
int mdwrite(dev_t dev);
int cdread(dev_t dev);

int pcaudioopen(dev_t dev, int flag);
int pcaudioclose(dev_t dev, int flag);
int pcaudioread(dev_t dev);
int pcaudiowrite(dev_t dev);
int pcaudioioctl(dev_t dev, int cmd, caddr_t addr, int flag);

int lpopen(dev_t dev, int flag);
int lpclose(dev_t dev, int flag);
int lpread(dev_t dev);
int lpwrite(dev_t dev);
int lpioctl(dev_t dev, int cmd, caddr_t addr, int flag);

struct cdevsw cdevsw[] =
{
    { scopen,     scclose,     scread,  scwrite,     scioctl,      NULL_CSTOP, 0 },   /* console = 0 */
    { NULL_COPEN, NULL_CCLOSE, mmread,  mmwrite,     NODEV_CIOCTL, NULL_CSTOP, 0 },   /* mem = 1 */
    { syopen,     NULL_CCLOSE, syread,  sywrite,     sysioctl,     NULL_CSTOP, 0 },   /* tty = 2 */
    { sropen,     srclose,     srread,  srwrite,     srioctl,      NULL_CSTOP, sr },  /* sr = 3 */
    { hdopen,     NULL_CCLOSE, hdread,  hdwrite,     NODEV_CIOCTL, NULL_CSTOP, 0 },   /* hd = 4 */
    { NULL_COPEN, NULL_CCLOSE, fdread,  fdwrite,     NODEV_CIOCTL, NULL_CSTOP, 0 },   /* fd = 5 */
    { NULL_COPEN, NULL_CCLOSE, mdread,  mdwrite,     NODEV_CIOCTL, NULL_CSTOP, 0 },   /* md = 6 */
    { NULL_COPEN, NULL_CCLOSE, cdread,  NODEV_CWRITE, NODEV_CIOCTL, NULL_CSTOP, 0 },  /* cd = 7 */
    { fbopen,     fbclose,     fbread,  fbwrite,     fbioctl,      NULL_CSTOP, 0 },   /* fb = 8 */
    { mouseopen,  mouseclose,  mouseread, NODEV_CWRITE, NODEV_CIOCTL, NULL_CSTOP, 0 }, /* mouse = 9 */
    { kbdopen,    kbdclose,    kbdread, NODEV_CWRITE, kbdioctl,    NULL_CSTOP, 0 },   /* kbd = 10 */
    { ptyopen,    ptyclose,    ptyread, ptywrite,     ptyioctl,     NULL_CSTOP, 0 },   /* pty = 11 */
    { pcaudioopen, pcaudioclose, pcaudioread, pcaudiowrite, pcaudioioctl, NULL_CSTOP, 0 }, /* pcaudio = 12 */
    { lpopen,     lpclose,     lpread,  lpwrite,      lpioctl,      NULL_CSTOP, 0 },   /* lp = 13 */
    { 0, 0, 0, 0, 0, 0, 0 }
};

#define NULL_LOPEN   ((int (*)(dev_t, struct tty *, caddr_t))(void (*)(void))ttyopen)
#define NULL_LWRITE  ((int (*)(struct tty *))(void (*)(void))ttwrite)
int ttread(struct tty *tp);
int ttyinput(int c, struct tty *tp);
int ttstart(struct tty *tp);

struct linesw linesw[] =
{
    { NULL_LOPEN, NULL_LCLOSE, ttread, NULL_LWRITE, NODEV_LIOCTL, ttyinput, 0, 0, ttstart, 0 }, /* 0 */
    { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }
};

dev_t rootdev = makedev(0, 56);
dev_t swapdev = makedev(0, 57);
dev_t pipedev = makedev(0, 56);
int nldisp = 1;
daddr_t swplo = 0;
int nswap = 32000;

struct buf buf[NBUF];
struct file file[NFILE];
struct inode inode[NINODE];
int mpxchan(void);
int (*ldmpx)(void) = mpxchan;
struct proc proc[NPROC];
struct text text[NTEXT];
struct buf bfreelist;
struct acct acctbuf;
struct inode *acctp;
