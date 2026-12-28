/* ReUnix project code; not part of original Research Unix V7.
 * Host signing tool for the /etc/integrity boot manifest.
 * Usage: reunix-integrity /guest/path=./local/file ...
 * Prints SHA-256 entries followed by an HMAC-SHA-256 signature line. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const unsigned char integrity_key[32] = {
    0x52, 0x65, 0x55, 0x6e, 0x69, 0x78, 0x2d, 0x49,
    0x6e, 0x74, 0x65, 0x67, 0x72, 0x69, 0x74, 0x79,
    0x2d, 0x76, 0x31, 0x2d, 0x4b, 0x65, 0x79, 0x2d,
    0x32, 0x30, 0x32, 0x36, 0x2d, 0x41, 0x21, 0x21
};

struct sha256 {
    unsigned int state[8];
    unsigned int bitlen_hi;
    unsigned int bitlen_lo;
    unsigned char block[64];
    size_t block_length;
};

static const unsigned int k[64] = {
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

static unsigned int rotr(unsigned int v, unsigned int n)
{
    return (v >> n) | (v << (32U - n));
}

static void sha_transform(struct sha256 *ctx, const unsigned char *block)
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
        unsigned int s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        unsigned int s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    a = ctx->state[0]; b = ctx->state[1]; c = ctx->state[2]; d = ctx->state[3];
    e = ctx->state[4]; f = ctx->state[5]; g = ctx->state[6]; h = ctx->state[7];
    for (i = 0; i < 64; i++) {
        unsigned int s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        unsigned int ch = (e & f) ^ ((~e) & g);
        unsigned int t1 = h + s1 + ch + k[i] + w[i];
        unsigned int s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        unsigned int maj = (a & b) ^ (a & c) ^ (b & c);
        unsigned int t2 = s0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void sha_init(struct sha256 *ctx)
{
    ctx->state[0] = 0x6a09e667U; ctx->state[1] = 0xbb67ae85U;
    ctx->state[2] = 0x3c6ef372U; ctx->state[3] = 0xa54ff53aU;
    ctx->state[4] = 0x510e527fU; ctx->state[5] = 0x9b05688cU;
    ctx->state[6] = 0x1f83d9abU; ctx->state[7] = 0x5be0cd19U;
    ctx->bitlen_hi = 0;
    ctx->bitlen_lo = 0;
    ctx->block_length = 0;
}

static void sha_update(struct sha256 *ctx, const unsigned char *data, size_t length)
{
    size_t i;

    for (i = 0; i < length; i++) {
        ctx->block[ctx->block_length++] = data[i];
        if (ctx->block_length == 64) {
            sha_transform(ctx, ctx->block);
            ctx->block_length = 0;
            ctx->bitlen_lo += 512U;
            if (ctx->bitlen_lo < 512U) {
                ctx->bitlen_hi++;
            }
        }
    }
}

static void sha_final(struct sha256 *ctx, unsigned char out[32])
{
    size_t i = ctx->block_length;
    unsigned int hi = ctx->bitlen_hi;
    unsigned int lo = ctx->bitlen_lo + (unsigned int)ctx->block_length * 8U;

    if (lo < (unsigned int)ctx->block_length * 8U) {
        hi++;
    }
    ctx->block[i++] = 0x80;
    if (i > 56) {
        while (i < 64) {
            ctx->block[i++] = 0;
        }
        sha_transform(ctx, ctx->block);
        i = 0;
    }
    while (i < 56) {
        ctx->block[i++] = 0;
    }
    ctx->block[56] = (unsigned char)(hi >> 24);
    ctx->block[57] = (unsigned char)(hi >> 16);
    ctx->block[58] = (unsigned char)(hi >> 8);
    ctx->block[59] = (unsigned char)hi;
    ctx->block[60] = (unsigned char)(lo >> 24);
    ctx->block[61] = (unsigned char)(lo >> 16);
    ctx->block[62] = (unsigned char)(lo >> 8);
    ctx->block[63] = (unsigned char)lo;
    sha_transform(ctx, ctx->block);
    for (i = 0; i < 8; i++) {
        out[i * 4] = (unsigned char)(ctx->state[i] >> 24);
        out[i * 4 + 1] = (unsigned char)(ctx->state[i] >> 16);
        out[i * 4 + 2] = (unsigned char)(ctx->state[i] >> 8);
        out[i * 4 + 3] = (unsigned char)ctx->state[i];
    }
}

static void print_hex(const unsigned char *data, size_t length)
{
    static const char digits[] = "0123456789abcdef";
    size_t i;

    for (i = 0; i < length; i++) {
        putchar(digits[data[i] >> 4]);
        putchar(digits[data[i] & 0x0f]);
    }
}

static int hash_file(const char *path, unsigned char out[32])
{
    FILE *file = fopen(path, "rb");
    unsigned char buffer[4096];
    struct sha256 ctx;
    size_t got;

    if (file == NULL) {
        return 0;
    }
    sha_init(&ctx);
    while ((got = fread(buffer, 1, sizeof(buffer), file)) > 0) {
        sha_update(&ctx, buffer, got);
    }
    if (ferror(file)) {
        fclose(file);
        return 0;
    }
    fclose(file);
    sha_final(&ctx, out);
    return 1;
}

static void hmac_sha256(const unsigned char *data, size_t length, unsigned char out[32])
{
    struct sha256 ctx;
    unsigned char pad[64];
    unsigned char inner[32];
    size_t i;

    for (i = 0; i < 64; i++) {
        pad[i] = (unsigned char)((i < 32 ? integrity_key[i] : 0) ^ 0x36U);
    }
    sha_init(&ctx);
    sha_update(&ctx, pad, 64);
    sha_update(&ctx, data, length);
    sha_final(&ctx, inner);
    for (i = 0; i < 64; i++) {
        pad[i] = (unsigned char)((i < 32 ? integrity_key[i] : 0) ^ 0x5cU);
    }
    sha_init(&ctx);
    sha_update(&ctx, pad, 64);
    sha_update(&ctx, inner, 32);
    sha_final(&ctx, out);
}

int main(int argc, char **argv)
{
    char *manifest = NULL;
    size_t used = 0;
    size_t capacity = 4096;
    int i;
    unsigned char digest[32];
    unsigned char mac[32];
    static const char digits[] = "0123456789abcdef";

    if (argc < 2) {
        fprintf(stderr, "usage: %s /guest/path=./local/file ...\n", argv[0]);
        return 2;
    }
    manifest = (char *)malloc(capacity);
    if (manifest == NULL) {
        return 1;
    }
    for (i = 1; i < argc; i++) {
        char *separator = strchr(argv[i], '=');
        const char *guest_path;
        const char *local_path;
        size_t line_pos = 0;
        int j;
        int written;

        if (separator == NULL || separator == argv[i] || separator[1] == '\0') {
            fprintf(stderr, "reunix-integrity: expected /guest/path=./local/file: %s\n",
                    argv[i]);
            free(manifest);
            return 2;
        }
        *separator = '\0';
        guest_path = argv[i];
        local_path = separator + 1;
        if (guest_path[0] == '\0' || hash_file(local_path, digest) == 0) {
            fprintf(stderr, "reunix-integrity: cannot read %s\n", local_path);
            free(manifest);
            return 1;
        }
        for (j = 0; j < 32; j++) {
            manifest[used + line_pos++] = digits[digest[j] >> 4];
            manifest[used + line_pos++] = digits[digest[j] & 0x0f];
        }
        manifest[used + line_pos++] = ' ';
        manifest[used + line_pos++] = ' ';
        written = snprintf(manifest + used + line_pos, capacity - used - line_pos,
                           "%s\n", guest_path);
        if (written < 0) {
            free(manifest);
            return 1;
        }
        used += line_pos + (size_t)written;
    }
    hmac_sha256((const unsigned char *)manifest, used, mac);
    {
        struct sha256 ctx;
        unsigned char digest[32];
        size_t k;

        sha_init(&ctx);
        sha_update(&ctx, (const unsigned char *)manifest, used);
        sha_final(&ctx, digest);
        fputs("REUNIX_INTEGRITY_DIGEST ", stderr);
        for (k = 0; k < 32; k++) {
            fprintf(stderr, "%02x", digest[k]);
        }
        fputc('\n', stderr);
    }
    fwrite(manifest, 1, used, stdout);
    fputs("sig ", stdout);
    print_hex(mac, 32);
    fputc('\n', stdout);
    free(manifest);
    return 0;
}
