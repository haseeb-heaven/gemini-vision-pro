/* ReUnix project code; not part of original Research Unix V7.
 * Boot-time kernel/image integrity verification (issue #574).
 *
 * Trust root: the HMAC-SHA-256 key compiled into the kernel together with
 * the read-only distribution media. The signed manifest /etc/integrity lists
 * the SHA-256 digest of the kernel image and the protected setuid/login
 * binaries. Verification runs before init is created; any mismatch fails
 * closed by panicking the kernel so no unauthenticated userland starts. */

#define REUNIX_KERNEL
#include "../h/param.h"
#include "../h/systm.h"
#include "../h/dir.h"
#include "../h/user.h"
#include "../h/buf.h"
#include "../h/inode.h"
#include "../h/filsys.h"
#include "../h/map.h"
#include "../h/proc.h"
#include "../h/seg.h"
#include "../h/conf.h"

#define KI_MAX 4096
#define KI_PATH_MAX 64

static const unsigned char ki_key[32] = {
	0x52, 0x65, 0x55, 0x6e, 0x69, 0x78, 0x2d, 0x49,
	0x6e, 0x74, 0x65, 0x67, 0x72, 0x69, 0x74, 0x79,
	0x2d, 0x76, 0x31, 0x2d, 0x4b, 0x65, 0x79, 0x2d,
	0x32, 0x30, 0x32, 0x36, 0x2d, 0x41, 0x21, 0x21
};

struct ki_sha256 {
	unsigned int state[8];
	unsigned int bitlen_hi;
	unsigned int bitlen_lo;
	unsigned char block[64];
	int block_length;
};

static const unsigned int ki_k[64] = {
	0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
	0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
	0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
	0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
	0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
	0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
	0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
	0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
	0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
	0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
	0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
	0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
	0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
	0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
	0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
	0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
};

static unsigned int ki_rotr(unsigned int v, unsigned int n)
{
	return (v >> n) | (v << (32U - n));
}

static void ki_sha_transform(struct ki_sha256 *ctx, const unsigned char *block)
{
	unsigned int w[64];
	unsigned int a, b, c, d, e, f, g, h;
	int i;

	for (i = 0; i < 16; i++) {
		w[i] = ((unsigned int)block[i * 4] << 24) |
		       ((unsigned int)block[i * 4 + 1] << 16) |
		       ((unsigned int)block[i * 4 + 2] << 8) |
		       (unsigned int)block[i * 4 + 3];
	}
	for (i = 16; i < 64; i++) {
		unsigned int s0 = ki_rotr(w[i - 15], 7) ^ ki_rotr(w[i - 15], 18) ^
		                  (w[i - 15] >> 3);
		unsigned int s1 = ki_rotr(w[i - 2], 17) ^ ki_rotr(w[i - 2], 19) ^
		                  (w[i - 2] >> 10);
		w[i] = w[i - 16] + s0 + w[i - 7] + s1;
	}
	a = ctx->state[0]; b = ctx->state[1]; c = ctx->state[2]; d = ctx->state[3];
	e = ctx->state[4]; f = ctx->state[5]; g = ctx->state[6]; h = ctx->state[7];
	for (i = 0; i < 64; i++) {
		unsigned int s1 = ki_rotr(e, 6) ^ ki_rotr(e, 11) ^ ki_rotr(e, 25);
		unsigned int ch = (e & f) ^ ((~e) & g);
		unsigned int t1 = h + s1 + ch + ki_k[i] + w[i];
		unsigned int s0 = ki_rotr(a, 2) ^ ki_rotr(a, 13) ^ ki_rotr(a, 22);
		unsigned int maj = (a & b) ^ (a & c) ^ (b & c);
		unsigned int t2 = s0 + maj;

		h = g; g = f; f = e; e = d + t1;
		d = c; c = b; b = a; a = t1 + t2;
	}
	ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
	ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void ki_sha_init(struct ki_sha256 *ctx)
{
	ctx->state[0] = 0x6a09e667U; ctx->state[1] = 0xbb67ae85U;
	ctx->state[2] = 0x3c6ef372U; ctx->state[3] = 0xa54ff53aU;
	ctx->state[4] = 0x510e527fU; ctx->state[5] = 0x9b05688cU;
	ctx->state[6] = 0x1f83d9abU; ctx->state[7] = 0x5be0cd19U;
	ctx->bitlen_hi = 0;
	ctx->bitlen_lo = 0;
	ctx->block_length = 0;
}

static void ki_sha_update(struct ki_sha256 *ctx, const unsigned char *data, int length)
{
	int i;

	for (i = 0; i < length; i++) {
		ctx->block[ctx->block_length++] = data[i];
		if (ctx->block_length == 64) {
			ki_sha_transform(ctx, ctx->block);
			ctx->block_length = 0;
			ctx->bitlen_lo += 512U;
			if (ctx->bitlen_lo < 512U)
				ctx->bitlen_hi++;
		}
	}
}

static void ki_sha_final(struct ki_sha256 *ctx, unsigned char out[32])
{
	int i = ctx->block_length;
	unsigned int hi = ctx->bitlen_hi;
	unsigned int lo = ctx->bitlen_lo + (unsigned int)ctx->block_length * 8U;

	if (lo < (unsigned int)ctx->block_length * 8U)
		hi++;
	ctx->block[i++] = 0x80;
	if (i > 56) {
		while (i < 64)
			ctx->block[i++] = 0;
		ki_sha_transform(ctx, ctx->block);
		i = 0;
	}
	while (i < 56)
		ctx->block[i++] = 0;
	ctx->block[56] = (unsigned char)(hi >> 24);
	ctx->block[57] = (unsigned char)(hi >> 16);
	ctx->block[58] = (unsigned char)(hi >> 8);
	ctx->block[59] = (unsigned char)hi;
	ctx->block[60] = (unsigned char)(lo >> 24);
	ctx->block[61] = (unsigned char)(lo >> 16);
	ctx->block[62] = (unsigned char)(lo >> 8);
	ctx->block[63] = (unsigned char)lo;
	ki_sha_transform(ctx, ctx->block);
	for (i = 0; i < 8; i++) {
		out[i * 4] = (unsigned char)(ctx->state[i] >> 24);
		out[i * 4 + 1] = (unsigned char)(ctx->state[i] >> 16);
		out[i * 4 + 2] = (unsigned char)(ctx->state[i] >> 8);
		out[i * 4 + 3] = (unsigned char)ctx->state[i];
	}
}

static void ki_hmac(const unsigned char *data, int length, unsigned char out[32])
{
	struct ki_sha256 ctx;
	unsigned char pad[64];
	unsigned char inner[32];
	int i;

	for (i = 0; i < 64; i++)
		pad[i] = (unsigned char)((i < 32 ? ki_key[i] : 0) ^ 0x36U);
	ki_sha_init(&ctx);
	ki_sha_update(&ctx, pad, 64);
	ki_sha_update(&ctx, data, length);
	ki_sha_final(&ctx, inner);
	for (i = 0; i < 64; i++)
		pad[i] = (unsigned char)((i < 32 ? ki_key[i] : 0) ^ 0x5cU);
	ki_sha_init(&ctx);
	ki_sha_update(&ctx, pad, 64);
	ki_sha_update(&ctx, inner, 32);
	ki_sha_final(&ctx, out);
}

static int ki_hex_value(int c)
{
	if (c >= '0' && c <= '9')
		return c - '0';
	if (c >= 'a' && c <= 'f')
		return c - 'a' + 10;
	if (c >= 'A' && c <= 'F')
		return c - 'A' + 10;
	return -1;
}

static int ki_decode_hex(const char *text, int digits, unsigned char *out)
{
	int i;

	for (i = 0; i < digits; i++) {
		int hi = ki_hex_value(text[i * 2]);
		int lo = ki_hex_value(text[i * 2 + 1]);
		if (hi < 0 || lo < 0)
			return 0;
		out[i] = (unsigned char)((hi << 4) | lo);
	}
	return 1;
}

static ino_t ki_dir_find(dev_t dev, ino_t dirino, const char *name)
{
	struct inode *dp;
	struct buf *bp = NULL;
	struct direct dent;
	off_t off;
	ino_t found = 0;
	int i, matched;

	dp = iget(dev, dirino);
	if (dp == NULL)
		return 0;
	for (off = 0; off < dp->i_size && found == 0; off += sizeof(struct direct)) {
		if ((off & BMASK) == 0) {
			if (bp != NULL)
				brelse(bp);
			bp = bread(dev, bmap(dp, (daddr_t)(off >> BSHIFT), B_READ));
			if (bp->b_flags & B_ERROR) {
				brelse(bp);
				bp = NULL;
				break;
			}
		}
		bcopy(bp->b_un.b_addr + (off & BMASK), (caddr_t)&dent, sizeof(dent));
		if (dent.d_ino == 0)
			continue;
		matched = 1;
		for (i = 0; i < DIRSIZ; i++) {
			if (dent.d_name[i] != name[i]) {
				matched = 0;
				break;
			}
			if (name[i] == '\0')
				break;
		}
		if (matched)
			found = dent.d_ino;
	}
	if (bp != NULL)
		brelse(bp);
	iput(dp);
	return found;
}

static struct inode *ki_lookup(const char *path)
{
	dev_t dev = rootdev;
	ino_t ino = ROOTINO;
	const char *cursor = path;

	if (*cursor != '/')
		return NULL;
	while (*cursor != '\0') {
		char component[DIRSIZ + 1];
		int length = 0;

		while (*cursor == '/')
			cursor++;
		if (*cursor == '\0')
			break;
		while (*cursor != '\0' && *cursor != '/') {
			if (length >= DIRSIZ)
				return NULL;
			component[length++] = *cursor++;
		}
		component[length] = '\0';
		if (length == 0)
			continue;
		ino = ki_dir_find(dev, ino, component);
		if (ino == 0)
			return NULL;
	}
	return iget(dev, ino);
}

static int ki_hash_file(const char *path, unsigned char digest[32])
{
	struct inode *ip;
	struct buf *bp;
	struct ki_sha256 ctx;
	int size;
	int off;

	ip = ki_lookup(path);
	if (ip == NULL)
		return 0;
	if ((ip->i_mode & IFMT) != IFREG) {
		iput(ip);
		return 0;
	}
	size = (int)ip->i_size;
	if (size < 0) {
		iput(ip);
		return 0;
	}
	ki_sha_init(&ctx);
	for (off = 0; off < size; off += BSIZE) {
		int chunk = size - off;
		daddr_t bn;
		if (chunk > BSIZE)
			chunk = BSIZE;
		bn = bmap(ip, (daddr_t)(off / BSIZE), B_READ);
		if (bn < 0) {
			iput(ip);
			return 0;
		}
		bp = bread(ip->i_dev, bn);
		if (bp->b_flags & B_ERROR) {
			brelse(bp);
			iput(ip);
			return 0;
		}
		ki_sha_update(&ctx, (const unsigned char *)bp->b_un.b_addr, chunk);
		brelse(bp);
	}
	ki_sha_final(&ctx, digest);
	iput(ip);
	return 1;
}

static char ki_manifest[KI_MAX];
static char ki_path[KI_PATH_MAX];

int reunix_integrity_verify(void)
{
	unsigned char expected[32];
	unsigned char actual[32];
	int length = 0;
	int sig_start = -1;
	int line_start;
	int i, files = 0;

	{
		struct buf *bp;
		struct inode *ip = ki_lookup("/etc/integrity");
		if (ip == NULL) {
			printf("REUNIX_INTEGRITY_FAIL reason=no_manifest\n");
			return 0;
		}
		if ((ip->i_mode & IFMT) != IFREG || ip->i_size <= 0 ||
		    ip->i_size >= KI_MAX) {
			iput(ip);
			printf("REUNIX_INTEGRITY_FAIL reason=manifest_size\n");
			return 0;
		}
		length = (int)ip->i_size;
		for (i = 0; i < length; i += BSIZE) {
			int chunk = length - i;
			daddr_t bn;
			if (chunk > BSIZE)
				chunk = BSIZE;
			bn = bmap(ip, (daddr_t)(i / BSIZE), B_READ);
			if (bn < 0) {
				iput(ip);
				printf("REUNIX_INTEGRITY_FAIL reason=manifest_read\n");
				return 0;
			}
			bp = bread(ip->i_dev, bn);
			if (bp->b_flags & B_ERROR) {
				brelse(bp);
				iput(ip);
				printf("REUNIX_INTEGRITY_FAIL reason=manifest_io\n");
				return 0;
			}
			bcopy(bp->b_un.b_addr, ki_manifest + i, chunk);
			brelse(bp);
		}
		iput(ip);
	}
	ki_manifest[length] = '\0';

	for (line_start = 0; line_start < length; ) {
		int line_end = line_start;
		while (line_end < length && ki_manifest[line_end] != '\n')
			line_end++;
		if (line_end - line_start >= 4 &&
		    ki_manifest[line_start] == 's' && ki_manifest[line_start + 1] == 'i' &&
		    ki_manifest[line_start + 2] == 'g' && ki_manifest[line_start + 3] == ' ') {
			sig_start = line_start;
			if (!ki_decode_hex(ki_manifest + line_start + 4, 32, expected)) {
				printf("REUNIX_INTEGRITY_FAIL reason=sig_hex\n");
				return 0;
			}
		}
		line_start = line_end + 1;
	}
	if (sig_start < 0) {
		printf("REUNIX_INTEGRITY_FAIL reason=no_signature\n");
		return 0;
	}
	ki_hmac((const unsigned char *)ki_manifest, sig_start, actual);
	for (i = 0; i < 32; i++) {
		if (actual[i] != expected[i]) {
			printf("REUNIX_INTEGRITY_FAIL reason=bad_signature\n");
			return 0;
		}
	}

	for (line_start = 0; line_start < sig_start; ) {
		int line_end = line_start;
		int path_length;

		while (line_end < length && ki_manifest[line_end] != '\n')
			line_end++;
		if (line_end - line_start > 67 && ki_manifest[line_start] != '#') {
			if (!ki_decode_hex(ki_manifest + line_start, 32, expected)) {
				printf("REUNIX_INTEGRITY_FAIL reason=entry_hex\n");
				return 0;
			}
			if (ki_manifest[line_start + 64] != ' ' ||
			    ki_manifest[line_start + 65] != ' ') {
				printf("REUNIX_INTEGRITY_FAIL reason=entry_format\n");
				return 0;
			}
			path_length = line_end - (line_start + 66);
			if (path_length <= 0 || path_length >= KI_PATH_MAX) {
				printf("REUNIX_INTEGRITY_FAIL reason=path_length\n");
				return 0;
			}
			for (i = 0; i < path_length; i++)
				ki_path[i] = ki_manifest[line_start + 66 + i];
			ki_path[path_length] = '\0';
			if (!ki_hash_file(ki_path, actual)) {
				printf("REUNIX_INTEGRITY_FAIL reason=unreadable path=%s\n", ki_path);
				return 0;
			}
			for (i = 0; i < 32; i++) {
				if (actual[i] != expected[i]) {
					printf("REUNIX_INTEGRITY_FAIL reason=hash_mismatch path=%s\n",
					       ki_path);
					return 0;
				}
			}
			files++;
		}
		line_start = line_end + 1;
	}
	if (files == 0) {
		printf("REUNIX_INTEGRITY_FAIL reason=empty_manifest\n");
		return 0;
	}
	{
		struct ki_sha256 dctx;
		unsigned char digest[32];
		static const char hexdigits[] = "0123456789abcdef";

		ki_sha_init(&dctx);
		ki_sha_update(&dctx, (const unsigned char *)ki_manifest, sig_start);
		ki_sha_final(&dctx, digest);
		printf("REUNIX_INTEGRITY_OK files=%d\n", files);
		printf("REUNIX_INTEGRITY_DIGEST ");
		for (i = 0; i < 32; i++) {
			char pair[3];

			pair[0] = hexdigits[(digest[i] >> 4) & 0x0f];
			pair[1] = hexdigits[digest[i] & 0x0f];
			pair[2] = '\0';
			printf("%s", pair);
		}
		printf("\n");
	}
	return 1;
}
