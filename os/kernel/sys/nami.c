/* UNIX V7 source code: see /COPYRIGHT or www.tuhs.org for details. */
/* Changed Codebase (ReUnix project): Mechanically modernized to C11. */

#include "../h/param.h"
#include "../h/systm.h"
#include "../h/inode.h"
#include "../h/mount.h"
#include "../h/filsys.h"
#include "../h/dir.h"
#include "../h/user.h"
#include "../h/buf.h"

/*
 * Convert a pathname into a pointer to
 * an inode. Note that the inode is locked.
 *
 * func = function called to get next char of name
 *	&uchar if name is in user space
 *	&schar if name is in system space
 * flag = 0 if name is sought
 *	1 if name is to be created
 *	2 if name is to be deleted
 */
/*
 * ReUnix POSIX extension: symbolic link (IFLNK) traversal.
 * A symlink target plus the unconsumed remainder of the path is spliced
 * into a kernel path buffer and resolved from the link's parent directory
 * (or the process root for an absolute target).
 */
int namei_nofollow = 0;
static char symlink_pathbuf[512];
static char *symlink_ptr = NULL;
static int symlink_depth = 0;

static int namei_getc(int (*func)(void))
{
	if (symlink_ptr != NULL) {
		unsigned char ch = (unsigned char)*symlink_ptr;
		if (ch != '\0') {
			symlink_ptr++;
			return ch;
		}
		symlink_ptr = NULL;
		return 0;
	}
	return (*func)();
}

/*
 * ReUnix: a directory entry must name an inode inside the filesystem i-list.
 * A corrupt directory entry with a wild inode number must never reach iget(),
 * which would otherwise read (and on update rewrite) an arbitrary data block.
 */
static int namei_ino_valid(dev_t dev, ino_t ino)
{
	struct filsys *fp;

	if (ino < ROOTINO)
		return 0;
	fp = getfs(dev);
	if (fp == NULL)
		return 0;
	return (daddr_t)itod(ino) < fp->s_isize;
}

static struct inode *namei_core(int (*func)(void), int flag)
{
	register struct inode *dp;
	register int c;
	register char *cp;
	struct buf *bp;
	int i;
	int trailing;
	dev_t d;
	off_t eo;

	/*
	 * If name starts with '/' start from
	 * root; otherwise start from current dir.
	 */

	dp = u.u_cdir;
	trailing = 0;
	if((c=namei_getc(func)) == '/')
		if ((dp = u.u_rdir) == NULL)
			dp = rootdir;
	iget(dp->i_dev, dp->i_number);
	while(c == '/') {
		trailing = 1;
		c = namei_getc(func);
	}
	if (c != '\0')
		trailing = 0;
	/* ReUnix: an empty pathname never resolves; only "/" means the root (#574). */
	if (c == '\0' && !trailing) {
		u.u_error = ENOENT;
		iput(dp);
		return NULL;
	}
	if(c == '\0' && flag != 0)
		u.u_error = ENOENT;

cloop:
	/*
	 * Here dp contains pointer
	 * to last component matched.
	 */

	if(u.u_error)
		goto out;
	if(c == '\0') {
		/* ReUnix: a trailing slash requires a directory (#54). */
		if (trailing && (dp->i_mode&IFMT) != IFDIR) {
			u.u_error = ENOTDIR;
			goto out;
		}
		/* ReUnix: a directory inode with a torn size is corrupt. */
		if ((dp->i_mode&IFMT) == IFDIR &&
		    (dp->i_size < 0 ||
		     (dp->i_size & (off_t)(sizeof(struct direct) - 1)) != 0)) {
			u.u_error = EIO;
			goto out;
		}
		return(dp);
	}

	/*
	 * If there is another component,
	 * Gather up name into
	 * users' dir buffer.
	 */

	cp = &u.u_dbuf[0];
	while (c != '/' && c != '\0' && u.u_error == 0 ) {
		if (mpxip!=NULL && c=='!')
			break;
		if(cp < &u.u_dbuf[DIRSIZ])
			*cp++ = c;
		c = namei_getc(func);
	}
	while(cp < &u.u_dbuf[DIRSIZ])
		*cp++ = '\0';
	while(c == '/') {
		trailing = 1;
		c = namei_getc(func);
	}
	if (c != '\0')
		trailing = 0;
	if (c == '!' && mpxip != NULL) {
		iput(dp);
		plock(mpxip);
		mpxip->i_count++;
		return(mpxip);
	}

seloop:
	/*
	 * dp must be a directory and
	 * must have X permission.
	 */

	if((dp->i_mode&IFMT) != IFDIR)
		u.u_error = ENOTDIR;
	else if (dp->i_size < 0 ||
		 (dp->i_size & (off_t)(sizeof(struct direct) - 1)) != 0)
		u.u_error = EIO;
	access(dp, IEXEC);
	if(u.u_error)
		goto out;

	/*
	 * set up to search a directory
	 */
	u.u_offset = 0;
	u.u_segflg = 1;
	eo = 0;
	bp = NULL;

eloop:

	/*
	 * If at the end of the directory,
	 * the search failed. Report what
	 * is appropriate as per flag.
	 */

	if(u.u_offset >= dp->i_size) {
		if(bp != NULL)
			brelse(bp);
		if(flag==1 && c=='\0') {
			/* ReUnix: never create a file at a trailing-slash path (#54). */
			if (trailing) {
				u.u_error = ENOTDIR;
				goto out;
			}
			if(access(dp, IWRITE))
				goto out;
			u.u_pdir = dp;
			if(eo)
				u.u_offset = eo-sizeof(struct direct);
			else
				dp->i_flag |= IUPD|ICHG;
			return(NULL);
		}
		u.u_error = ENOENT;
		goto out;
	}

	/*
	 * If offset is on a block boundary,
	 * read the next directory block.
	 * Release previous if it exists.
	 */

	if((u.u_offset&BMASK) == 0) {
		if(bp != NULL)
			brelse(bp);
		bp = bread(dp->i_dev,
			bmap(dp, (daddr_t)(u.u_offset>>BSHIFT), B_READ));
		if (bp->b_flags & B_ERROR) {
			brelse(bp);
			goto out;
		}
	}

	/*
	 * Note first empty directory slot
	 * in eo for possible creat.
	 * String compare the directory entry
	 * and the current component.
	 * If they do not match, go back to eloop.
	 */

	bcopy(bp->b_un.b_addr+(u.u_offset&BMASK), (caddr_t)&u.u_dent,
		sizeof(struct direct));
	u.u_offset += sizeof(struct direct);
	if(u.u_dent.d_ino == 0) {
		if(eo == 0)
			eo = u.u_offset;
		goto eloop;
	}
	if (!namei_ino_valid(dp->i_dev, u.u_dent.d_ino)) {
		for(i=0; i<DIRSIZ; i++)
			if(u.u_dbuf[i] != u.u_dent.d_name[i])
				goto eloop;
		if(bp != NULL)
			brelse(bp);
		u.u_error = ENOENT;
		goto out;
	}
	for(i=0; i<DIRSIZ; i++)
		if(u.u_dbuf[i] != u.u_dent.d_name[i])
			goto eloop;

	/*
	 * Here a component matched in a directory.
	 * If there is more pathname, go back to
	 * cloop, otherwise return.
	 */

	if(bp != NULL)
		brelse(bp);
	if(flag==2 && c=='\0') {
		if (trailing) {
			struct inode *tp;
			int isdir;
			if (u.u_dent.d_ino == dp->i_number) {
				isdir = (dp->i_mode&IFMT) == IFDIR;
			} else {
				tp = iget(dp->i_dev, u.u_dent.d_ino);
				if (tp == NULL)
					goto out;
				isdir = (tp->i_mode&IFMT) == IFDIR;
				iput(tp);
			}
			if (!isdir) {
				u.u_error = ENOTDIR;
				goto out;
			}
		}
		if(access(dp, IWRITE))
			goto out;
		return(dp);
	}
	/* ReUnix: ".." may not climb above the process root (chroot) (#54). */
	if (u.u_dbuf[0]=='.' && u.u_dbuf[1]=='.' && u.u_dbuf[2]=='\0') {
		struct inode *rp = u.u_rdir != NULL ? u.u_rdir : rootdir;
		if (dp->i_dev == rp->i_dev && dp->i_number == rp->i_number) {
			if (c == '\0')
				return(dp);
			goto cloop;
		}
	}
	d = dp->i_dev;
	if(u.u_dent.d_ino == ROOTINO)
	if(dp->i_number == ROOTINO)
	if(u.u_dent.d_name[1] == '.')
		for(i=1; i<NMOUNT; i++)
			if(mount[i].m_bufp != NULL)
			if(mount[i].m_dev == d) {
				iput(dp);
				dp = mount[i].m_inodp;
				dp->i_count++;
				plock(dp);
				goto seloop;
			}
	{
		ino_t pino = dp->i_number;
		dev_t pdev = dp->i_dev;
		iput(dp);
		dp = iget(d, u.u_dent.d_ino);
		if(dp == NULL)
			return(NULL);
		/* ReUnix: an entry that points at an unallocated inode is corrupt;
		 * never let it resolve as a zero-mode file or directory. */
		if (dp->i_mode == 0) {
			iput(dp);
			u.u_error = ENOENT;
			return(NULL);
		}
		if ((dp->i_mode & IFMT) == IFLNK && !namei_nofollow &&
		    (c != '\0' || trailing || flag == 0)) {
			char lbuf[512];
			char rest[512];
			int ln, rn, ch;
			caddr_t sbase;
			unsigned int scount;
			off_t soff;
			char sseg;

			if (++symlink_depth > 8) {
				u.u_error = ELOOP;
				goto out;
			}
			ln = (int)dp->i_size;
			if (ln <= 0 || ln >= (int)sizeof(lbuf)) {
				u.u_error = ENOENT;
				goto out;
			}
			sbase = u.u_base;
			scount = u.u_count;
			soff = u.u_offset;
			sseg = u.u_segflg;
			u.u_base = lbuf;
			u.u_count = (unsigned)ln;
			u.u_offset = 0;
			u.u_segflg = 1;
			readi(dp);
			u.u_base = sbase;
			u.u_count = scount;
			u.u_offset = soff;
			u.u_segflg = sseg;
			lbuf[ln] = '\0';
			rn = 0;
			ch = c;
			while (ch != '\0' && rn < (int)sizeof(rest) - 1) {
				rest[rn++] = (char)ch;
				ch = namei_getc(func);
			}
			rest[rn] = '\0';
			if (ln + rn >= (int)sizeof(symlink_pathbuf) - 1) {
				u.u_error = ENOENT;
				goto out;
			}
			for (i = 0; i < ln; i++)
				symlink_pathbuf[i] = lbuf[i];
			for (i = 0; i < rn; i++)
				symlink_pathbuf[ln + i] = rest[i];
			symlink_pathbuf[ln + rn] = '\0';
			iput(dp);
			if (lbuf[0] == '/') {
				struct inode *rp = u.u_rdir != NULL ? u.u_rdir : rootdir;
				dp = iget(rp->i_dev, rp->i_number);
			} else {
				dp = iget(pdev, pino);
			}
			if (dp == NULL)
				return(NULL);
			symlink_ptr = symlink_pathbuf;
			trailing = 0;
			c = namei_getc(func);
			while (c == '/') {
				trailing = 1;
				c = namei_getc(func);
			}
			if (c != '\0')
				trailing = 0;
			goto cloop;
		}
	}
	goto cloop;

out:
	iput(dp);
	return(NULL);
}

struct inode *
namei(int (*func)(void), int flag)
{
	struct inode *ip;

	symlink_ptr = NULL;
	symlink_depth = 0;
	ip = namei_core(func, flag);
	symlink_ptr = NULL;
	symlink_depth = 0;
	return ip;
}

/*
 * Return the next character from the
 * kernel string pointed at by dirp.
 */
int schar(void)
{

	return(*u.u_dirp++ & 0377);
}

/*
 * Return the next character from the
 * user string pointed at by dirp.
 */
int uchar(void)
{
	register int c;

	c = fubyte(u.u_dirp++);
	if(c == -1)
		u.u_error = EFAULT;
	return(c);
}
