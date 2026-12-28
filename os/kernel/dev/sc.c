/* V7/x86 source code: see www.nordier.com/v7x86 for details. */
/* Copyright (c) 2007 Robert Nordier.  All rights reserved. */
/* Changed Codebase (ReUnix project): Mechanically modernized to C11. */

/*
 * System console driver
 */

#include "../h/param.h"
#include "../h/conf.h"
#include "../h/dir.h"
#include "../h/user.h"
#include "../h/tty.h"
#include "../h/systm.h"

#ifdef MONO
#define SCRBUF	0xb0000
#define SCRPRT	0x3b4
#else
#define SCRBUF	0xb8000
#define SCRPRT	0x3d4
#endif

/* ports */
#define KDT	0x60		/* data */
#define KST	0x64		/* status */

/* status register */
#define KOB	0x01		/* output buffer */
#define KIB	0x02		/* input buffer */
#define KTO	0x40		/* timeout */
#define KPE	0x80		/* parity error */

/* commands */
#define KWL	0xed		/* write leds */
#define KSD	0xf6		/* set defaults */

/* scan codes */
#define CTRL	0x1d		/* ctrl */
#define LSHIFT	0x2a		/* left shift */
#define RSHIFT	0x36		/* right shift */
#define ALT	0x38		/* alt */
#define CAPS	0x3a		/* caps lock */
#define NUM	0x45		/* num lock */
#define SCROLL	0x46		/* scroll lock */

#define BRK	0x80		/* break flag */

/* LED flags */
#define LSCR	0x1		/* scroll lock */
#define LNUM	0x2		/* num lock */
#define LCAP	0x4		/* caps lock */

#define TOV	1048576 	/* timeout */

#define ROWS	25		/* number of rows */
#define COLS	80		/* number of columns */
#define TAB	8		/* tab size */

#define CHRS	(ROWS*COLS)	/* screen size */
#define LROW	(CHRS-COLS)	/* last row */
#define LCOL	(COLS-1)	/* last column */
#define LTAB	(COLS-TAB)	/* last tab */

/* video attributes */
#define ATNL	0x0700		/* normal low */
#define ATNH	0x0f00		/* normal high */
#define ATRL	0x7000		/* reverse low */
#define ATRH	0xf000		/* reverse high */

/* video mode flags */
#define VMSO	0x01		/* standout mode */
#define VMUS	0x02		/* underscore mode */

/* beep parameters */
#define BEEPPT	(0x1234dd/453)	/* pitch */
#define BEEPTM	(HZ/10) 	/* duration */

#define clear(p,n)	scset(scr+(p),va|' ',(n))

/* keyboard maps */
static char map[3][96] = {
	{
		0377, 0033, 0061, 0062, 0063, 0064, 0065, 0066,
		0067, 0070, 0071, 0060, 0055, 0075, 0010, 0011,
		0161, 0167, 0145, 0162, 0164, 0171, 0165, 0151,
		0157, 0160, 0133, 0135, 0012, 0377, 0141, 0163,
		0144, 0146, 0147, 0150, 0152, 0153, 0154, 0073,
		0047, 0140, 0377, 0134, 0172, 0170, 0143, 0166,
		0142, 0156, 0155, 0054, 0056, 0057, 0377, 0052,
		0377, 0040, 0377, 0321, 0322, 0323, 0324, 0325,
		0326, 0327, 0330, 0331, 0332, 0377, 0377, 0310,
		0301, 0306, 0055, 0304, 0377, 0303, 0053, 0305,
		0302, 0307, 0311, 0177, 0377, 0377, 0377, 0377,
		0377, 0377, 0377, 0377, 0377, 0377, 0377, 0377
	},
	{
		0377, 0033, 0041, 0100, 0043, 0044, 0045, 0136,
		0046, 0052, 0050, 0051, 0137, 0053, 0377, 0377,
		0121, 0127, 0105, 0122, 0124, 0131, 0125, 0111,
		0117, 0120, 0173, 0175, 0012, 0377, 0101, 0123,
		0104, 0106, 0107, 0110, 0112, 0113, 0114, 0072,
		0042, 0176, 0377, 0174, 0132, 0130, 0103, 0126,
		0102, 0116, 0115, 0074, 0076, 0077, 0377, 0052,
		0377, 0040, 0377, 0377, 0377, 0377, 0377, 0377,
		0377, 0377, 0377, 0377, 0377, 0377, 0377, 0067,
		0070, 0071, 0055, 0064, 0065, 0066, 0053, 0061,
		0062, 0063, 0060, 0056, 0377, 0377, 0377, 0377,
		0377, 0377, 0377, 0377, 0377, 0377, 0377, 0377
	},
	{
		0377, 0377, 0377, 0000, 0377, 0377, 0377, 0036,
		0377, 0377, 0377, 0377, 0037, 0377, 0377, 0377,
		0021, 0027, 0005, 0022, 0024, 0031, 0025, 0011,
		0017, 0020, 0033, 0035, 0012, 0377, 0001, 0023,
		0004, 0006, 0007, 0010, 0012, 0013, 0014, 0377,
		0377, 0377, 0377, 0034, 0032, 0030, 0003, 0026,
		0002, 0016, 0015, 0377, 0377, 0377, 0377, 0377,
		0377, 0000, 0377, 0377, 0377, 0377, 0377, 0377,
		0377, 0377, 0377, 0377, 0377, 0377, 0377, 0377,
		0377, 0377, 0377, 0377, 0377, 0377, 0377, 0377,
		0377, 0377, 0377, 0377, 0377, 0377, 0377, 0377,
		0377, 0377, 0377, 0377, 0377, 0377, 0377, 0377
	}
};

/* caps/num lock table */
static char type[96] = {
	0, 0, 0, 0, 0, 0, 0, 0,
	0, 0, 0, 0, 0, 0, 0, 0,
	1, 1, 1, 1, 1, 1, 1, 1,
	1, 1, 0, 0, 0, 0, 1, 1,
	1, 1, 1, 1, 1, 1, 1, 0,
	0, 0, 0, 0, 1, 1, 1, 1,
	1, 1, 1, 0, 0, 0, 0, 0,
	0, 0, 0, 0, 0, 0, 0, 0,
	0, 0, 0, 0, 0, 0, 0, 2,
	2, 2, 0, 2, 2, 2, 0, 2,
	2, 2, 2, 2, 0, 0, 0, 0,
	0, 0, 0, 0, 0, 0, 0, 0
};

/* alternate character set */
static unsigned char acs[32] = {
	0000, 0001, 0002, 0003, 0004, 0005, 0006, 0007,
	0010, 0011, 0012, 0013, 0014, 0015, 0016, 0017,
	0020, 0021, 0022, 0023, 0332, 0304, 0277, 0263,
	0331, 0300, 0032, 0033, 0034, 0035, 0036, 0037
};

struct tty sc;

static int scstart(struct tty *tp);
static void scxint(caddr_t arg);
static void scinit(void);
static void scputc(int ch);
static void kbput(int prt, int c);
static void vscroll(int pos, int rev);
static void hscroll(int pos, int col, int ins);
static void beepoff(caddr_t arg);
static void beep(void);
static void scmov(short *s, short *d, int n);
static void scset(short *p, int c, int n);

static int init;
static int cmd;
static int led;
static int tout;
static int curs;
static int ctrl;
static int shift;
static int lock;
static int reunix_alt;
static int e0_prefix;

short *scr = (short *)(0x7ff00000 + SCRBUF);

static int attr[] = {
	ATNL, ATNH, ATRL, ATRH
};
static int va = ATNL;

static int beepon;

char	*msgbufp = msgbuf;

int scopen(dev_t dev, int flag)
{
	register struct tty *tp;
	(void)flag;

	if (minor(dev) > 0) {
		u.u_error = ENXIO;
		return 0;
	}
	if (!init) {
		scinit();
		init++;
	}
	tp = &sc;
	tp->t_addr = (caddr_t)0;
	tp->t_oproc = scstart;
	if ((tp->t_state & ISOPEN) == 0) {
		tp->t_state = ISOPEN | CARR_ON;
		tp->t_flags = ECHO | XTABS;
		ttychars(tp);
	}
	ttyopen(dev, tp);
	return 0;
}

int scclose(dev_t dev, int flag)
{
	(void)dev;
	(void)flag;

	ttyclose(&sc);
	return 0;
}

int scread(dev_t dev)
{
	(void)dev;

	ttread(&sc);
	return 0;
}

int scwrite(dev_t dev)
{
	(void)dev;

	ttwrite(&sc);
	return 0;
}

static void scxint(caddr_t arg)
{
	register struct tty *tp;
	(void)arg;

	tout = 0;
	tp = &sc;
	ttstart(tp);
	if (tp->t_state & ASLEEP && tp->t_outq.c_cc <= TTLOWAT) {
		tp->t_state &= ~ASLEEP;
		wakeup((caddr_t) & tp->t_outq);
	}
}

static void sc_extended(int sn)
{
	int base = sn & 0x7f;
	int pressed = (sn & BRK) == 0;
	int mods = (shift ? 1 : 0) | (ctrl ? 2 : 0) |
	    (reunix_alt ? 4 : 0);
	const char *seq = 0;
	int ch = 0;

	switch (base) {
	case 0x48: seq = "\033[A"; break;
	case 0x50: seq = "\033[B"; break;
	case 0x4d: seq = "\033[C"; break;
	case 0x4b: seq = "\033[D"; break;
	case 0x47: seq = "\033[H"; break;
	case 0x4f: seq = "\033[F"; break;
	case 0x49: seq = "\033[5~"; break;
	case 0x51: seq = "\033[6~"; break;
	case 0x52: seq = "\033[2~"; break;
	case 0x53: seq = "\033[3~"; break;
	case 0x1c: ch = '\n'; break;
	case 0x35: ch = '/'; break;
	default: break;
	}
	if (reunix_kbd_is_active()) {
		reunix_kbd_push(base, ch, pressed, mods);
		return;
	}
	if (!pressed)
		return;
	if (seq) {
		while (*seq)
			ttyinput(*seq++, &sc);
	} else if (ch) {
		ttyinput(ch, &sc);
	}
}

int reunix_kbd_led_state(void)
{
	return led < 0 ? 0 : led;
}

int reunix_kbd_set_leds(int mask)
{
	int saved = spl5();
	int newlock = 0;

	if (mask & 1)
		newlock |= LSCR;
	if (mask & 2)
		newlock |= LNUM;
	if (mask & 4)
		newlock |= LCAP;
	lock = newlock;
	if (led != lock && !cmd) {
		led = lock;
		cmd = 2;
		kbput(KDT, 0xed);
	}
	splx(saved);
	return 0;
}

void scrint(void)
{
	int st, sn, ch, x, i;

	for (i = 1024; i != 0 && (st = inb(KST)) & KOB; i--) {
		if (st & 0x20) {
			mouseintr(0);
			continue;
		}
		sn = inb(KDT);
		if ((st & (KTO | KPE)) != 0)
			continue;
		if (sn == 0xe0) {
			e0_prefix = 1;
			continue;
		}
		if (e0_prefix) {
			e0_prefix = 0;
			sc_extended(sn);
			continue;
		}
		switch (sn) {
		case 0x00:
		case 0xff:
			beep();
			break;
		case 0xfa:
			if (cmd == 2) {
				cmd++;
				kbput(KDT, led);
			} else {
				if (cmd == 0)
					printf("sc: ack without command\n");
				cmd = 0;
			}
			break;
		case 0xfe:
			printf("sc: nack\n");
			cmd = 0;
			break;
		case CTRL:
			ctrl = 1;
			break;
		case BRK | CTRL:
			ctrl = 0;
			break;
		case 0x38:
			reunix_alt = 1;
			break;
		case BRK | 0x38:
			reunix_alt = 0;
			break;
		case LSHIFT:
		case RSHIFT:
			shift = 1;
			break;
		case BRK | LSHIFT:
		case BRK | RSHIFT:
			shift = 0;
			break;
		case CAPS:
			lock ^= LCAP;
			break;
		case NUM:
			lock ^= LNUM;
			break;
		case SCROLL:
			lock ^= LSCR;
			break;
		default:
			if (sn < 0x60) {
				if (ctrl)
					x = 2;
				else {
					x = shift;
					if (lock & LCAP && type[sn] == 1 ||
					    lock & LNUM && type[sn] == 2)
						x ^= 1;
				}
				ch = map[x][sn];
				if (reunix_kbd_is_active()) {
					int mods = (shift ? 1 : 0) | (ctrl ? 2 : 0) |
					           (reunix_alt ? 4 : 0);
					reunix_kbd_push(sn, ch == 0xff ? 0 : ch, 1, mods);
				} else if (ch != 0xff) {
					if (ch & 0x80) {
						ttyinput(033, &sc);
						ch &= 0x7f;
					}
					ttyinput(ch, &sc);
				}
			} else if (reunix_kbd_is_active() && (sn & BRK) && (sn & 0x7f) < 0x60) {
				int mods = (shift ? 1 : 0) | (ctrl ? 2 : 0) |
				           (reunix_alt ? 4 : 0);
				reunix_kbd_push(sn & 0x7f, 0, 0, mods);
			}
		}
		if (led != lock && !cmd) {
			led = lock;
			cmd = 2;
			kbput(KDT, 0xed);
		}
	}
}

int scioctl(dev_t dev, int cmd_arg, caddr_t addr, int flag)
{
	(void)flag;

	if (ttioccomm(cmd_arg, &sc, addr, dev) == 0)
		u.u_error = ENOTTY;
	return 0;
}

static int scstart(struct tty *tp)
{
	register int i, c;

	for (i = 0; (c = getc(&tp->t_outq)) >= 0; i++)
		if (tp->t_flags & RAW || c <= 0177)
			scputc(c);
	if (i && !tout) {
		tout = 1;
		timeout(scxint, NULL, 2);
	}
	return 0;
}

static void scinit(void)
{
	led = -1;
	cmd = 1;
	kbput(KDT, 0xf6);
}

static void scputc(int ch)
{
	static int sm, vm, p0, st;
	static int pos = LROW;
	int col, x;

	ch &= 0177;
	col = pos % COLS;
	switch (st) {
	case 0:
		switch (ch) {
		case 0:
			return;
		case 7:
			beep();
			return;
		case 8:
			if (pos > 0)
				scr[--pos] = va | ' ';
			break;
		case 9:
			if (pos < LTAB)
				for (x = TAB - (col & TAB - 1); x; x--)
					scr[pos++] = va | ' ';
			break;
		case 10:
			pos += COLS;
			if (!curs)
				pos -= col;
			break;
		case 11:
			return;
		case 12:
			pos = 0;
			clear(0, CHRS);
			break;
		case 13:
			pos -= col;
			break;
		case 27:
			st = 1;
			return;
		case 20: case 21: case 22:
		case 23: case 24: case 25:
			ch = acs[ch];
		default:
			scr[pos++] = va | ch;
		}
		break;
	case 1:
		switch (ch) {
		case '@':	/* reset */
			curs = sm = vm = p0 = 0;
			break;
		case 'A':	/* cursor up */
			if (pos >= COLS)
				pos -= COLS;
			break;
		case 'B':	/* cursor down */
			pos += COLS;
			break;
		case 'C':	/* cursor right */
			pos++;
			break;
		case 'D':	/* cursor left */
			if (col > 0)
				pos--;
			break;
		case 'E':	/* clear screen */
			pos = 0;
			clear(0, CHRS);
			break;
		case 'F':	/* alt char set start */
			break;
		case 'G':	/* alt char set end */
			break;
		case 'H':	/* cursor home */
			pos = 0;
			break;
		case 'I':	/* back tab */
			if (col > 0)
				pos = (pos - 1) & ~(TAB - 1);
			break;
		case 'J':	/* clear to end of display */
			clear(pos, CHRS - pos);
			break;
		case 'K':	/* clear to end of line */
			clear(pos, COLS - col);
			break;
		case 'L':	/* insert line */
			vscroll(pos - col, 1);
			break;
		case 'M':	/* delete line */
			vscroll(pos - col, 0);
			break;
		case 'N':	/* delete character */
			hscroll(pos, col, 0);
			break;
		case 'O':	/* insert character */
			hscroll(pos, col, 1);
			break;
		case 'P':	/* scroll forward */
			vscroll(0, 0);
			break;
		case 'Q':	/* scroll reverse */
			vscroll(0, 1);
			break;
		case 'R':	/* reserved */
			break;
		case 'S':	/* standout start */
			vm |= VMSO;
			break;
		case 'T':	/* standout end */
			vm &= ~VMSO;
			break;
		case 'U':	/* underscore start */
			vm |= VMUS;
			break;
		case 'V':	/* underscore end */
			vm &= ~VMUS;
			break;
		case 'W':	/* cursor addressing mode start */
			curs = 1;
			break;
		case 'X':	/* cursor addressing mode end */
			curs = 0;
			break;
		case 'Y':	/* cursor motion (part 1) */
			st = 2;
			return;
		case 'Z':	/* special mode (part 1) */
			st = 4;
			return;
		}
		va = attr[vm];
		break;

	case 2: 	/* cursor motion (part 2) */
		p0 = ch;
		st++;
		return;
	case 3: 	/* cursor motion (part 3) */
		p0 -= ' ';
		ch -= ' ';
		if (p0 >= 0 && p0 < ROWS && ch >= 0 && ch < COLS)
			pos = p0 * COLS + ch;
		break;
	case 4: 	/* special mode (part 2) */
		sm = ch - ' ';
		break;
	}
	st = 0;
	if (pos >= CHRS) {
		vscroll(0, 0);
		pos -= COLS;
	}
	/* position hardware cursor */
	outb(SCRPRT, 0xe);
	outb(SCRPRT + 1, pos >> 8);
	outb(SCRPRT, 0xf);
	outb(SCRPRT + 1, pos);
}

static void kbput(int prt, int c)
{
	int i;

	for (i = TOV; i && (inb(KST) & KIB) != 0; i--);
	if (i == 0)
		printf("sc: keyboard write timeout\n");
	outb(prt, c);
}

static void vscroll(int pos, int rev)
{
	int n;

	n = CHRS - pos - COLS;
	if (n)
		if (rev)
			scmov(&scr[pos], &scr[pos + COLS], n);
		else
			scmov(&scr[pos + COLS], &scr[pos], n);
	clear(rev ? pos : LROW, COLS);
}

static void hscroll(int pos, int col, int ins)
{
	int n;

	n = COLS - col - 1;
	if (n)
		if (ins)
			scmov(&scr[pos], &scr[pos + 1], n);
		else
			scmov(&scr[pos + 1], &scr[pos], n);
	scr[ins ? pos : pos + n] = va | ' ';
}

static void beepoff(caddr_t arg)
{
	(void)arg;
	/* 8255 ppi: speaker off */
	outb(0x61, inb(0x61) & ~3);
	beepon = 0;
}

static void beep(void)
{
	int s;

	s = spl7();
	if (!beepon) {
		beepon = 1;
		/* 8253 pit counter 2 mode 3 */
		cli();
		outb(0x43, 0xb6);
		outb(0x42, BEEPPT);
		outb(0x42, BEEPPT >> 8);
		sti();
		/* 8255 ppi: speaker on */
		outb(0x61, inb(0x61) | 3);
		timeout(beepoff, NULL, BEEPTM);
	}
	splx(s);
}

static void scmov(short *s, short *d, int n)
{
	if (s < d)
		for (s += n, d += n; n--;)
			*--d = *--s;
	else
		while (n--)
			*d++ = *s++;
}

static void scset(short *p, int c, int n)
{
	while (n--)
		*p++ = c;
}

/*
 * Kernel printf output ends up here.  It is buffered for
 * later retrieval by dmesg, and gets printed on the console
 * if we're not in cursor addressing mode.
 */
void putchar(int c)
{
	if (c && c != '\r') {
		*msgbufp = c;
		if (++msgbufp >= &msgbuf[MSGBUFS])
			msgbufp = msgbuf;
	}
	if (!curs)
		scputc(c);
}
