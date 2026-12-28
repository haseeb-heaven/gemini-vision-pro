/* ReUnix project code; not part of original Research Unix V7. */
/*
 * Pseudo-terminal (PTY) character driver for ReUnix IA-32.
 * Minor 0..3: master (/dev/ptym0..3)
 * Minor 4..7: slave  (/dev/ptys0..3)
 */

#include "../h/param.h"
#include "../h/systm.h"
#include "../h/dir.h"
#include "../h/user.h"
#include "../h/tty.h"

#define K_NPTY       4
#define K_PTY_BUFSZ  1024
#define K_TIOCGWINSZ 0x5413
#define K_TIOCSWINSZ 0x5414

struct k_winsize {
	unsigned short ws_row;
	unsigned short ws_col;
	unsigned short ws_xpixel;
	unsigned short ws_ypixel;
};

struct k_pty {
	unsigned char m2s_buf[K_PTY_BUFSZ];
	int m2s_head;
	int m2s_tail;
	int m2s_len;
	unsigned char s2m_buf[K_PTY_BUFSZ];
	int s2m_head;
	int s2m_tail;
	int s2m_len;
	int m_open;
	int s_open;
	char ispeed;
	char ospeed;
	char erase;
	char kill;
	int flags;
	short pgrp;
	struct k_winsize ws;
};

static struct k_pty ptys[K_NPTY];

static int pty_idx(dev_t dev, int *is_slave)
{
	int m = minor(dev);

	if (m < 0 || m >= K_NPTY * 2)
		return -1;
	if (m < K_NPTY) {
		*is_slave = 0;
		return m;
	}
	*is_slave = 1;
	return m - K_NPTY;
}

int ptyopen(dev_t dev, int flag)
{
	int is_slave = 0;
	int idx = pty_idx(dev, &is_slave);

	(void)flag;
	if (idx < 0) {
		u.u_error = ENXIO;
		return 0;
	}
	if (ptys[idx].m_open == 0 && ptys[idx].s_open == 0) {
		ptys[idx].m2s_head = 0;
		ptys[idx].m2s_tail = 0;
		ptys[idx].m2s_len = 0;
		ptys[idx].s2m_head = 0;
		ptys[idx].s2m_tail = 0;
		ptys[idx].s2m_len = 0;
		ptys[idx].ws.ws_row = 24;
		ptys[idx].ws.ws_col = 80;
		ptys[idx].ws.ws_xpixel = 0;
		ptys[idx].ws.ws_ypixel = 0;
		ptys[idx].ispeed = 15;
		ptys[idx].ospeed = 15;
		ptys[idx].erase = '#';
		ptys[idx].kill = '@';
		ptys[idx].flags = 0010;
		ptys[idx].pgrp = 0;
	}
	if (is_slave)
		ptys[idx].s_open++;
	else
		ptys[idx].m_open++;
	return 0;
}

int ptyclose(dev_t dev, int flag)
{
	int is_slave = 0;
	int idx = pty_idx(dev, &is_slave);

	(void)flag;
	if (idx < 0)
		return 0;
	if (is_slave) {
		if (ptys[idx].s_open > 0)
			ptys[idx].s_open--;
	} else {
		if (ptys[idx].m_open > 0)
			ptys[idx].m_open--;
	}
	wakeup((caddr_t)&ptys[idx].m2s_len);
	wakeup((caddr_t)&ptys[idx].s2m_len);
	wakeup((caddr_t)&ptys[idx].m2s_buf);
	wakeup((caddr_t)&ptys[idx].s2m_buf);
	return 0;
}

int ptyread(dev_t dev)
{
	int is_slave = 0;
	int idx = pty_idx(dev, &is_slave);
	struct k_pty *p;
	unsigned char *buf;
	int *head;
	int *len;
	int *peer_open;
	void *wr_chan;

	if (idx < 0) {
		u.u_error = ENXIO;
		return 0;
	}
	p = &ptys[idx];
	if (is_slave) {
		buf = p->m2s_buf;
		head = &p->m2s_head;
		len = &p->m2s_len;
		peer_open = &p->m_open;
		wr_chan = &p->m2s_buf;
	} else {
		buf = p->s2m_buf;
		head = &p->s2m_head;
		len = &p->s2m_len;
		peer_open = &p->s_open;
		wr_chan = &p->s2m_buf;
	}

	while (*len == 0) {
		if (*peer_open == 0)
			return 0;
		sleep((caddr_t)len, PPIPE);
	}
	while (u.u_count > 0 && *len > 0) {
		unsigned char c = buf[*head];
		*head = (*head + 1) % K_PTY_BUFSZ;
		(*len)--;
		if (passc(c) < 0)
			break;
	}
	wakeup((caddr_t)wr_chan);
	return 0;
}

int ptywrite(dev_t dev)
{
	int is_slave = 0;
	int idx = pty_idx(dev, &is_slave);
	struct k_pty *p;
	unsigned char *buf;
	int *tail;
	int *len;
	int *peer_open;
	void *wr_chan;
	int c;

	if (idx < 0) {
		u.u_error = ENXIO;
		return 0;
	}
	p = &ptys[idx];
	if (is_slave) {
		buf = p->s2m_buf;
		tail = &p->s2m_tail;
		len = &p->s2m_len;
		peer_open = &p->m_open;
		wr_chan = &p->s2m_buf;
	} else {
		buf = p->m2s_buf;
		tail = &p->m2s_tail;
		len = &p->m2s_len;
		peer_open = &p->s_open;
		wr_chan = &p->m2s_buf;
	}

	while (u.u_count > 0) {
		if (*peer_open == 0) {
			u.u_error = EIO;
			return 0;
		}
		while (*len >= K_PTY_BUFSZ) {
			if (*peer_open == 0) {
				u.u_error = EIO;
				return 0;
			}
			sleep((caddr_t)wr_chan, PPIPE);
		}
		c = cpass();
		if (c < 0)
			break;
		buf[*tail] = (unsigned char)c;
		*tail = (*tail + 1) % K_PTY_BUFSZ;
		(*len)++;
		wakeup((caddr_t)len);
	}
	return 0;
}

static void pty_flush(struct k_pty *p)
{
	p->m2s_head = 0;
	p->m2s_tail = 0;
	p->m2s_len = 0;
	p->s2m_head = 0;
	p->s2m_tail = 0;
	p->s2m_len = 0;
	wakeup((caddr_t)&p->m2s_len);
	wakeup((caddr_t)&p->s2m_len);
	wakeup((caddr_t)&p->m2s_buf);
	wakeup((caddr_t)&p->s2m_buf);
}

int ptyioctl(dev_t dev, int cmd, caddr_t addr, int flag)
{
	int is_slave = 0;
	int idx = pty_idx(dev, &is_slave);
	struct k_pty *p;
	struct ttiocb iocb;
	unsigned t;

	(void)flag;
	if (idx < 0) {
		u.u_error = ENXIO;
		return 0;
	}
	p = &ptys[idx];
	if (cmd == K_TIOCGWINSZ) {
		if (copyout((caddr_t)&p->ws, addr, sizeof(struct k_winsize)))
			u.u_error = EFAULT;
		return 0;
	}
	if (cmd == K_TIOCSWINSZ) {
		struct k_winsize ws;
		if (copyin(addr, (caddr_t)&ws, sizeof(ws))) {
			u.u_error = EFAULT;
			return 0;
		}
		p->ws = ws;
		return 0;
	}
	switch (cmd) {
	case TIOCGETP:
		iocb.ioc_ispeed = p->ispeed;
		iocb.ioc_ospeed = p->ospeed;
		iocb.ioc_erase = p->erase;
		iocb.ioc_kill = p->kill;
		iocb.ioc_flags = p->flags;
		if (copyout((caddr_t)&iocb, addr, sizeof(iocb)))
			u.u_error = EFAULT;
		return 0;
	case TIOCSETP:
		pty_flush(p);
		/* fall through */
	case TIOCSETN:
		if (copyin(addr, (caddr_t)&iocb, sizeof(iocb))) {
			u.u_error = EFAULT;
			return 0;
		}
		p->ispeed = iocb.ioc_ispeed;
		p->ospeed = iocb.ioc_ospeed;
		p->erase = iocb.ioc_erase;
		p->kill = iocb.ioc_kill;
		p->flags = iocb.ioc_flags;
		return 0;
	case TIOCFLUSH:
		pty_flush(p);
		return 0;
	case TIOCGPGRP:
		t = (unsigned short)p->pgrp;
		if (copyout((caddr_t)&t, addr, sizeof(t)))
			u.u_error = EFAULT;
		return 0;
	case TIOCSPGRP:
		if (copyin(addr, (caddr_t)&t, sizeof(t))) {
			u.u_error = EFAULT;
			return 0;
		}
		p->pgrp = (short)t;
		return 0;
	default:
		u.u_error = ENOTTY;
		return 0;
	}
}

int pty_poll_ready(dev_t dev, short events)
{
	int is_slave = 0;
	int idx = pty_idx(dev, &is_slave);
	int rlen;
	int peer_open;
	int revents = 0;

	if (idx < 0)
		return 0x0020; /* POLLNVAL */
	if (is_slave) {
		rlen = ptys[idx].m2s_len;
		peer_open = ptys[idx].m_open;
	} else {
		rlen = ptys[idx].s2m_len;
		peer_open = ptys[idx].s_open;
	}
	if (events & 0x0001) { /* POLLIN */
		if (rlen > 0 || peer_open == 0)
			revents |= 0x0001;
	}
	if (events & 0x0004) { /* POLLOUT */
		int wlen = is_slave ? ptys[idx].s2m_len : ptys[idx].m2s_len;
		if (peer_open > 0 && wlen < K_PTY_BUFSZ)
			revents |= 0x0004;
	}
	if (peer_open == 0)
		revents |= 0x0010; /* POLLHUP */
	return revents;
}
