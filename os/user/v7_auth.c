/* ReUnix project code; not part of original Research Unix V7. */
/* Password hashing (PBKDF2-HMAC-SHA256) and V7 account database helpers. */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#if defined(__STDC_HOSTED__) && __STDC_HOSTED__ == 0
#include <v7_sys.h>
#define REUNIX_FREESTANDING 1
#else
#define REUNIX_FREESTANDING 0
#if defined(__linux__)
#include <crypt.h>
#else
extern char *crypt(const char *key, const char *salt);
#endif
#endif

#include <v7_auth.h>

#if REUNIX_FREESTANDING
static int etc_override_allowed(void)
{
    return 0;
}
#else
static int etc_override_allowed(void)
{
    return 1;
}
#endif

#define AUTH_DB_CAPACITY 8192
#define AUTH_LINE_CAPACITY 256
#define AUTH_HEX_DIGITS 64

/* ---- SHA-256 --------------------------------------------------------- */

struct sha256_ctx {
    uint32_t state[8];
    uint64_t bit_length;
    unsigned char block[64];
    size_t block_length;
};

static const uint32_t sha256_k[64] = {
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

static uint32_t rotr32(uint32_t value, unsigned bits)
{
    return (value >> bits) | (value << (32U - bits));
}

static void sha256_transform(struct sha256_ctx *ctx,
                             const unsigned char block[64])
{
    uint32_t w[64];
    uint32_t a, b, c, d, e, f, g, h;
    unsigned i;

    for (i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               (uint32_t)block[i * 4 + 3];
    }
    for (i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    a = ctx->state[0];
    b = ctx->state[1];
    c = ctx->state[2];
    d = ctx->state[3];
    e = ctx->state[4];
    f = ctx->state[5];
    g = ctx->state[6];
    h = ctx->state[7];

    for (i = 0; i < 64; i++) {
        uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + s1 + ch + sha256_k[i] + w[i];
        uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = s0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    ctx->state[0] += a;
    ctx->state[1] += b;
    ctx->state[2] += c;
    ctx->state[3] += d;
    ctx->state[4] += e;
    ctx->state[5] += f;
    ctx->state[6] += g;
    ctx->state[7] += h;
}

static void sha256_init(struct sha256_ctx *ctx)
{
    ctx->state[0] = 0x6a09e667U;
    ctx->state[1] = 0xbb67ae85U;
    ctx->state[2] = 0x3c6ef372U;
    ctx->state[3] = 0xa54ff53aU;
    ctx->state[4] = 0x510e527fU;
    ctx->state[5] = 0x9b05688cU;
    ctx->state[6] = 0x1f83d9abU;
    ctx->state[7] = 0x5be0cd19U;
    ctx->bit_length = 0;
    ctx->block_length = 0;
}

static void sha256_update(struct sha256_ctx *ctx, const unsigned char *data,
                          size_t length)
{
    size_t i;

    ctx->bit_length += (uint64_t)length * 8U;
    for (i = 0; i < length; i++) {
        ctx->block[ctx->block_length++] = data[i];
        if (ctx->block_length == 64) {
            sha256_transform(ctx, ctx->block);
            ctx->block_length = 0;
        }
    }
}

static void sha256_final(struct sha256_ctx *ctx,
                         unsigned char digest[REUNIX_AUTH_HASH_BYTES])
{
    size_t i = ctx->block_length;
    uint64_t bits = ctx->bit_length;

    ctx->block[i++] = 0x80;
    if (i > 56) {
        while (i < 64) {
            ctx->block[i++] = 0;
        }
        sha256_transform(ctx, ctx->block);
        i = 0;
    }
    while (i < 56) {
        ctx->block[i++] = 0;
    }
    for (i = 0; i < 8; i++) {
        ctx->block[63 - i] = (unsigned char)(bits >> (8U * i));
    }
    sha256_transform(ctx, ctx->block);

    for (i = 0; i < 8; i++) {
        digest[i * 4] = (unsigned char)(ctx->state[i] >> 24);
        digest[i * 4 + 1] = (unsigned char)(ctx->state[i] >> 16);
        digest[i * 4 + 2] = (unsigned char)(ctx->state[i] >> 8);
        digest[i * 4 + 3] = (unsigned char)(ctx->state[i]);
    }
}

static void sha256_once(const unsigned char *data, size_t length,
                        unsigned char digest[REUNIX_AUTH_HASH_BYTES])
{
    struct sha256_ctx ctx;

    sha256_init(&ctx);
    sha256_update(&ctx, data, length);
    sha256_final(&ctx, digest);
}

static void hmac_sha256(const unsigned char *key, size_t key_length,
                        const unsigned char *data, size_t data_length,
                        unsigned char digest[REUNIX_AUTH_HASH_BYTES])
{
    struct sha256_ctx ctx;
    unsigned char key_block[64];
    unsigned char inner[REUNIX_AUTH_HASH_BYTES];
    unsigned char pad[64];
    size_t i;

    memset(key_block, 0, sizeof(key_block));
    if (key_length > sizeof(key_block)) {
        sha256_once(key, key_length, key_block);
    } else if (key_length > 0) {
        memcpy(key_block, key, key_length);
    }

    for (i = 0; i < 64; i++) {
        pad[i] = (unsigned char)(key_block[i] ^ 0x36U);
    }
    sha256_init(&ctx);
    sha256_update(&ctx, pad, sizeof(pad));
    sha256_update(&ctx, data, data_length);
    sha256_final(&ctx, inner);

    for (i = 0; i < 64; i++) {
        pad[i] = (unsigned char)(key_block[i] ^ 0x5cU);
    }
    sha256_init(&ctx);
    sha256_update(&ctx, pad, sizeof(pad));
    sha256_update(&ctx, inner, sizeof(inner));
    sha256_final(&ctx, digest);
}

void reunix_pbkdf2_sha256(const char *password, const unsigned char *salt,
                          size_t salt_length, unsigned rounds,
                          unsigned char output[REUNIX_AUTH_HASH_BYTES])
{
    unsigned char u[REUNIX_AUTH_HASH_BYTES];
    unsigned char t[REUNIX_AUTH_HASH_BYTES];
    unsigned char message[64];
    size_t password_length = strlen(password);
    size_t i;
    unsigned round;

    if (rounds == 0) {
        rounds = 1;
    }
    if (salt_length > 48) {
        salt_length = 48;
    }
    memcpy(message, salt, salt_length);
    message[salt_length] = 0;
    message[salt_length + 1] = 0;
    message[salt_length + 2] = 0;
    message[salt_length + 3] = 1;

    hmac_sha256((const unsigned char *)password, password_length,
                message, salt_length + 4, u);
    memcpy(t, u, sizeof(t));
    for (round = 1; round < rounds; round++) {
        hmac_sha256((const unsigned char *)password, password_length,
                    u, sizeof(u), u);
        for (i = 0; i < sizeof(t); i++) {
            t[i] ^= u[i];
        }
    }
    memcpy(output, t, REUNIX_AUTH_HASH_BYTES);
}

/* ---- Hash format ----------------------------------------------------- */

static const char hex_digits[] = "0123456789abcdef";

static int hex_value(int ch)
{
    if (ch >= '0' && ch <= '9') {
        return ch - '0';
    }
    if (ch >= 'a' && ch <= 'f') {
        return ch - 'a' + 10;
    }
    if (ch >= 'A' && ch <= 'F') {
        return ch - 'A' + 10;
    }
    return -1;
}

static int decode_hex(const char *text, size_t text_length,
                      unsigned char *out, size_t capacity)
{
    size_t i;

    if (text_length % 2 != 0 || text_length / 2 > capacity) {
        return -1;
    }
    for (i = 0; i < text_length / 2; i++) {
        int high = hex_value((unsigned char)text[i * 2]);
        int low = hex_value((unsigned char)text[i * 2 + 1]);
        if (high < 0 || low < 0) {
            return -1;
        }
        out[i] = (unsigned char)((high << 4) | low);
    }
    return (int)(text_length / 2);
}

int reunix_make_password_hash(const char *password,
                              const unsigned char salt[REUNIX_AUTH_SALT_BYTES],
                              char *out, size_t out_capacity)
{
    unsigned char digest[REUNIX_AUTH_HASH_BYTES];
    char salt_hex[REUNIX_AUTH_SALT_BYTES * 2 + 1];
    char hash_hex[REUNIX_AUTH_HASH_BYTES * 2 + 1];
    size_t i;
    int written;

    reunix_pbkdf2_sha256(password, salt, REUNIX_AUTH_SALT_BYTES,
                         REUNIX_AUTH_ROUNDS, digest);
    for (i = 0; i < REUNIX_AUTH_SALT_BYTES; i++) {
        salt_hex[i * 2] = hex_digits[(salt[i] >> 4) & 0x0f];
        salt_hex[i * 2 + 1] = hex_digits[salt[i] & 0x0f];
    }
    salt_hex[REUNIX_AUTH_SALT_BYTES * 2] = '\0';
    for (i = 0; i < REUNIX_AUTH_HASH_BYTES; i++) {
        hash_hex[i * 2] = hex_digits[(digest[i] >> 4) & 0x0f];
        hash_hex[i * 2 + 1] = hex_digits[digest[i] & 0x0f];
    }
    hash_hex[REUNIX_AUTH_HASH_BYTES * 2] = '\0';

    written = snprintf(out, out_capacity, "$r1$%u$%s$%s",
                       (unsigned)REUNIX_AUTH_ROUNDS, salt_hex, hash_hex);
    if (written < 0 || (size_t)written >= out_capacity) {
        return -1;
    }
    return 0;
}

int reunix_password_locked(const char *stored)
{
    if (stored == NULL || stored[0] == '\0') {
        return 1;
    }
    return stored[0] == '!' || stored[0] == '*';
}

int reunix_verify_password(const char *password, const char *stored)
{
    const char *cursor;
    const char *salt_start;
    const char *salt_end;
    const char *hash_start;
    const char *hash_end;
    unsigned char salt[32];
    unsigned char expected[REUNIX_AUTH_HASH_BYTES];
    unsigned char digest[REUNIX_AUTH_HASH_BYTES];
    unsigned rounds = 0;
    unsigned round_digits = 0;
    int salt_length;
    int hash_length;
    size_t i;
    unsigned char difference = 0;

    if (password == NULL || stored == NULL || reunix_password_locked(stored)) {
        return 0;
    }
    if (strncmp(stored, "$r1$", 4) != 0) {
        return 0;
    }
    cursor = stored + 4;
    salt_start = strchr(cursor, '$');
    if (salt_start == NULL) {
        return 0;
    }
    while (cursor < salt_start && *cursor >= '0' && *cursor <= '9') {
        rounds = rounds * 10U + (unsigned)(*cursor - '0');
        if (rounds > 1000000U) {
            return 0;
        }
        round_digits++;
        cursor++;
    }
    if (round_digits == 0 || rounds == 0) {
        return 0;
    }
    salt_start++;
    salt_end = strchr(salt_start, '$');
    if (salt_end == NULL) {
        return 0;
    }
    hash_start = salt_end + 1;
    hash_end = hash_start + strlen(hash_start);
    salt_length = decode_hex(salt_start, (size_t)(salt_end - salt_start),
                             salt, sizeof(salt));
    hash_length = decode_hex(hash_start, (size_t)(hash_end - hash_start),
                             expected, sizeof(expected));
    if (salt_length <= 0 || hash_length != REUNIX_AUTH_HASH_BYTES) {
        return 0;
    }
    reunix_pbkdf2_sha256(password, salt, (size_t)salt_length,
                         rounds, digest);
    for (i = 0; i < REUNIX_AUTH_HASH_BYTES; i++) {
        difference |= (unsigned char)(expected[i] ^ digest[i]);
    }
    return difference == 0;
}

/* ---- Account database ------------------------------------------------ */

static const char *etc_dir(void)
{
    if (etc_override_allowed()) {
        const char *value = getenv("REUNIX_ETC");
        if (value != NULL && value[0] != '\0') {
            return value;
        }
    }
    return "/etc";
}

static int read_file(const char *path, char *buffer, size_t capacity)
{
    FILE *fp = fopen(path, "r");
    size_t length = 0;
    int ch;

    if (fp == NULL) {
        buffer[0] = '\0';
        return -1;
    }
    while ((ch = fgetc(fp)) != EOF && length + 1 < capacity) {
        buffer[length++] = (char)ch;
    }
    fclose(fp);
    buffer[length] = '\0';
    return (int)length;
}

static int write_file(const char *path, const char *buffer, size_t length)
{
    FILE *fp = fopen(path, "w");

    if (fp == NULL) {
        return -1;
    }
    if (length > 0 && fwrite(buffer, 1, length, fp) != length) {
        fclose(fp);
        return -1;
    }
    if (fclose(fp) != 0) {
        return -1;
    }
    return 0;
}

static int parse_int_field(const char *text, int *value)
{
    int sign = 1;
    long result = 0;

    if (*text == '-') {
        sign = -1;
        text++;
    }
    if (*text < '0' || *text > '9') {
        return 0;
    }
    while (*text >= '0' && *text <= '9') {
        result = result * 10 + (*text - '0');
        if (result > 100000000L) {
            return 0;
        }
        text++;
    }
    *value = (int)(result * sign);
    return 1;
}

static size_t line_length(const char *cursor)
{
    const char *end = strchr(cursor, '\n');

    return end != NULL ? (size_t)(end - cursor) : strlen(cursor);
}

static void copy_field(const char *start, size_t length, char *out,
                       size_t capacity)
{
    if (length >= capacity) {
        length = capacity - 1;
    }
    memcpy(out, start, length);
    out[length] = '\0';
}

/* Splits a passwd/group style line in place into up to max_fields fields. */
static int split_fields(char *line, char **fields, int max_fields)
{
    int count = 0;
    char *cursor = line;

    fields[count++] = cursor;
    while (*cursor != '\0' && count < max_fields) {
        if (*cursor == '\n') {
            *cursor = '\0';
            break;
        }
        if (*cursor == ':') {
            *cursor = '\0';
            fields[count++] = cursor + 1;
        }
        cursor++;
    }
    return count;
}

static int parse_passwd_line(char *line, struct reunix_account *out)
{
    char *fields[8];
    int count = split_fields(line, fields, 8);

    if (count < 7 || fields[0][0] == '\0') {
        return 0;
    }
    if (!parse_int_field(fields[2], &out->uid) ||
        !parse_int_field(fields[3], &out->gid)) {
        return 0;
    }
    snprintf(out->name, sizeof(out->name), "%s", fields[0]);
    snprintf(out->password, sizeof(out->password), "%s", fields[1]);
    snprintf(out->home, sizeof(out->home), "%s", fields[5]);
    snprintf(out->shell, sizeof(out->shell), "%s", fields[6]);
    if (out->home[0] == '\0') {
        snprintf(out->home, sizeof(out->home), "/");
    }
    if (out->shell[0] == '\0') {
        snprintf(out->shell, sizeof(out->shell), "/bin/sh");
    }
    if (out->uid < 0 || out->gid < 0) {
        return 0;
    }
    return 1;
}

int reunix_find_account(const char *name, struct reunix_account *out)
{
    char path[AUTH_LINE_CAPACITY];
    char database[AUTH_DB_CAPACITY];
    const char *cursor;

    if (name == NULL || name[0] == '\0') {
        return 0;
    }
    snprintf(path, sizeof(path), "%s/passwd", etc_dir());
    if (read_file(path, database, sizeof(database)) < 0) {
        return 0;
    }
    cursor = database;
    while (*cursor != '\0') {
        size_t length = line_length(cursor);
        char line[AUTH_LINE_CAPACITY];

        copy_field(cursor, length, line, sizeof(line));
        if (line[0] != '#' && line[0] != '\0') {
            char *colon = strchr(line, ':');
            if (colon != NULL &&
                (size_t)(colon - line) == strlen(name) &&
                strncmp(line, name, strlen(name)) == 0) {
                return parse_passwd_line(line, out);
            }
        }
        cursor += length;
        if (*cursor == '\n') {
            cursor++;
        }
    }
    return 0;
}

int reunix_find_account_uid(int uid, struct reunix_account *out)
{
    char path[AUTH_LINE_CAPACITY];
    char database[AUTH_DB_CAPACITY];
    const char *cursor;

    snprintf(path, sizeof(path), "%s/passwd", etc_dir());
    if (read_file(path, database, sizeof(database)) < 0) {
        return 0;
    }
    cursor = database;
    while (*cursor != '\0') {
        size_t length = line_length(cursor);
        char line[AUTH_LINE_CAPACITY];
        struct reunix_account candidate;

        copy_field(cursor, length, line, sizeof(line));
        if (line[0] != '#' && line[0] != '\0' &&
            parse_passwd_line(line, &candidate) && candidate.uid == uid) {
            *out = candidate;
            return 1;
        }
        cursor += length;
        if (*cursor == '\n') {
            cursor++;
        }
    }
    return 0;
}

int reunix_get_shadow_hash(const char *name, char *out, size_t capacity)
{
    char path[AUTH_LINE_CAPACITY];
    char database[AUTH_DB_CAPACITY];
    const char *cursor;

    if (name == NULL || name[0] == '\0' || capacity == 0) {
        return 0;
    }
    snprintf(path, sizeof(path), "%s/shadow", etc_dir());
    if (read_file(path, database, sizeof(database)) < 0) {
        return 0;
    }
    cursor = database;
    while (*cursor != '\0') {
        size_t length = line_length(cursor);
        char line[AUTH_LINE_CAPACITY];

        copy_field(cursor, length, line, sizeof(line));
        if (line[0] != '#' && line[0] != '\0') {
            char *fields[8];
            int count = split_fields(line, fields, 8);
            if (count >= 2 && strcmp(fields[0], name) == 0) {
                snprintf(out, capacity, "%s", fields[1]);
                return 1;
            }
        }
        cursor += length;
        if (*cursor == '\n') {
            cursor++;
        }
    }
    return 0;
}

struct shadow_entry {
    char hash[AUTH_LINE_CAPACITY];
    int last_change;
    int min_days;
    int max_days;
    int warn_days;
    int fail_count;
    int lock_until;
};

static int parse_optional_int(const char *text, int *value)
{
    long result = 0;

    if (text == NULL || text[0] == '\0') {
        return 0;
    }
    if (text[0] < '0' || text[0] > '9') {
        return 0;
    }
    for (; *text != '\0'; text++) {
        if (*text < '0' || *text > '9') {
            return 0;
        }
        result = result * 10 + (*text - '0');
        if (result > 2147483647L) {
            return 0;
        }
    }
    *value = (int)result;
    return 1;
}

static void shadow_entry_defaults(struct shadow_entry *entry)
{
    memset(entry, 0, sizeof(*entry));
    entry->max_days = REUNIX_AUTH_MAX_DAYS;
    entry->warn_days = 7;
}

static int shadow_entry_read(const char *name, struct shadow_entry *entry)
{
    char path[AUTH_LINE_CAPACITY];
    char database[AUTH_DB_CAPACITY];
    const char *cursor;

    shadow_entry_defaults(entry);
    if (name == NULL || name[0] == '\0') {
        return 0;
    }
    snprintf(path, sizeof(path), "%s/shadow", etc_dir());
    if (read_file(path, database, sizeof(database)) < 0) {
        return 0;
    }
    cursor = database;
    while (*cursor != '\0') {
        size_t length = line_length(cursor);
        char line[AUTH_LINE_CAPACITY];

        copy_field(cursor, length, line, sizeof(line));
        if (line[0] != '#' && line[0] != '\0') {
            char *fields[10];
            int count = split_fields(line, fields, 10);
            if (count >= 2 && strcmp(fields[0], name) == 0) {
                int value;
                snprintf(entry->hash, sizeof(entry->hash), "%s", fields[1]);
                if (count > 2 && parse_optional_int(fields[2], &value)) {
                    entry->last_change = value;
                }
                if (count > 3 && parse_optional_int(fields[3], &value)) {
                    entry->min_days = value;
                }
                if (count > 4 && parse_optional_int(fields[4], &value)) {
                    entry->max_days = value;
                }
                if (count > 5 && parse_optional_int(fields[5], &value)) {
                    entry->warn_days = value;
                }
                if (count > 6 && parse_optional_int(fields[6], &value)) {
                    entry->fail_count = value;
                }
                if (count > 7 && parse_optional_int(fields[7], &value)) {
                    entry->lock_until = value;
                }
                return 1;
            }
        }
        cursor += length;
        if (*cursor == '\n') {
            cursor++;
        }
    }
    return 0;
}

static int shadow_entry_write(const char *name, const struct shadow_entry *entry)
{
    char path[AUTH_LINE_CAPACITY];
    char database[AUTH_DB_CAPACITY];
    char updated[AUTH_DB_CAPACITY];
    const char *cursor;
    size_t out_length = 0;
    int found = 0;
    int written;

    if (name == NULL || name[0] == '\0') {
        return -1;
    }
    snprintf(path, sizeof(path), "%s/shadow", etc_dir());
    if (read_file(path, database, sizeof(database)) < 0) {
        database[0] = '\0';
    }
    cursor = database;
    while (*cursor != '\0') {
        size_t length = line_length(cursor);
        char line[AUTH_LINE_CAPACITY];
        size_t copy_length = length;

        copy_field(cursor, length, line, sizeof(line));
        if (line[0] != '#' && line[0] != '\0') {
            char *colon = strchr(line, ':');
            if (colon != NULL &&
                (size_t)(colon - line) == strlen(name) &&
                strncmp(line, name, strlen(name)) == 0) {
                written = snprintf(updated + out_length,
                                   sizeof(updated) - out_length,
                                   "%s:%s:%d:%d:%d:%d:%d:%d:\n", name,
                                   entry->hash, entry->last_change,
                                   entry->min_days, entry->max_days,
                                   entry->warn_days, entry->fail_count,
                                   entry->lock_until);
                if (written < 0 ||
                    (size_t)written >= sizeof(updated) - out_length) {
                    return -1;
                }
                out_length += (size_t)written;
                found = 1;
                goto next;
            }
        }
        if (out_length + copy_length + 1 >= sizeof(updated)) {
            return -1;
        }
        memcpy(updated + out_length, cursor, copy_length);
        out_length += copy_length;
        updated[out_length++] = '\n';
    next:
        cursor += length;
        if (*cursor == '\n') {
            cursor++;
        }
    }
    if (!found) {
        written = snprintf(updated + out_length, sizeof(updated) - out_length,
                           "%s:%s:%d:%d:%d:%d:%d:%d:\n", name, entry->hash,
                           entry->last_change, entry->min_days,
                           entry->max_days, entry->warn_days,
                           entry->fail_count, entry->lock_until);
        if (written < 0 || (size_t)written >= sizeof(updated) - out_length) {
            return -1;
        }
        out_length += (size_t)written;
    }
    updated[out_length] = '\0';
    if (write_file(path, updated, out_length) != 0) {
        return -1;
    }
#if REUNIX_FREESTANDING
    (void)v7_chmod(path, 0600);
#endif
    return 0;
}

static int auth_now_seconds(void)
{
#if REUNIX_FREESTANDING
    return (int)v7_time(NULL);
#else
    return (int)time(NULL);
#endif
}

int reunix_set_shadow_hash(const char *name, const char *hash)
{
    struct shadow_entry entry;

    if (name == NULL || name[0] == '\0' || hash == NULL) {
        return -1;
    }
    (void)shadow_entry_read(name, &entry);
    snprintf(entry.hash, sizeof(entry.hash), "%s", hash);
    entry.last_change = auth_now_seconds() / 86400;
    entry.fail_count = 0;
    entry.lock_until = 0;
    return shadow_entry_write(name, &entry);
}

int reunix_shadow_status(const char *name, struct reunix_shadow_status *out)
{
    struct shadow_entry entry;

    if (out == NULL || !shadow_entry_read(name, &entry)) {
        return 0;
    }
    out->last_change = entry.last_change;
    out->min_days = entry.min_days;
    out->max_days = entry.max_days;
    out->warn_days = entry.warn_days;
    out->fail_count = entry.fail_count;
    out->lock_until = entry.lock_until;
    return 1;
}

int reunix_shadow_set_aging(const char *name, int min_days, int max_days)
{
    struct shadow_entry entry;

    if (min_days < 0 || max_days < 0 ||
        min_days > REUNIX_AUTH_MAX_DAYS || max_days > REUNIX_AUTH_MAX_DAYS) {
        return -1;
    }
    if (max_days != 0 && min_days > max_days) {
        return -1;
    }
    if (!shadow_entry_read(name, &entry)) {
        return -1;
    }
    entry.min_days = min_days;
    entry.max_days = max_days;
    return shadow_entry_write(name, &entry);
}

int reunix_shadow_expire(const char *name)
{
    struct shadow_entry entry;

    if (!shadow_entry_read(name, &entry)) {
        return -1;
    }
    entry.last_change = 0;
    if (entry.max_days <= 0) {
        entry.max_days = 1;
    }
    return shadow_entry_write(name, &entry);
}

int reunix_password_expired(const char *name, int now)
{
    struct shadow_entry entry;
    int days;

    if (!shadow_entry_read(name, &entry)) {
        return 0;
    }
    if (entry.max_days <= 0) {
        return 0;
    }
    days = now > 0 ? now / 86400 : 0;
    if (entry.last_change < 0) {
        return 1;
    }
    if (days < entry.last_change) {
        return 0;
    }
    return (days - entry.last_change) >= entry.max_days;
}

int reunix_password_change_allowed(const char *name, int now)
{
    struct shadow_entry entry;
    int days;

    if (!shadow_entry_read(name, &entry)) {
        return 1;
    }
    if (entry.min_days <= 0) {
        return 1;
    }
    days = now > 0 ? now / 86400 : 0;
    if (days - entry.last_change < entry.min_days) {
        return 0;
    }
    return 1;
}

int reunix_login_is_locked(const char *name, int now, int *retry_after)
{
    struct shadow_entry entry;

    if (!shadow_entry_read(name, &entry)) {
        return 0;
    }
    if (entry.lock_until > now) {
        if (retry_after != NULL) {
            *retry_after = entry.lock_until - now;
        }
        return 1;
    }
    return 0;
}

int reunix_login_record_failure(const char *name, int now, int *locked)
{
    struct shadow_entry entry;

    if (!shadow_entry_read(name, &entry)) {
        return 0;
    }
    if (entry.lock_until != 0 && now >= entry.lock_until) {
        entry.fail_count = 0;
        entry.lock_until = 0;
    }
    if (entry.lock_until <= now) {
        entry.fail_count++;
        if (entry.fail_count >= REUNIX_AUTH_MAX_FAILS) {
            entry.lock_until = now + REUNIX_AUTH_LOCK_SECONDS;
        }
    }
    if (shadow_entry_write(name, &entry) != 0) {
        if (locked != NULL) {
            *locked = 0;
        }
        return 0;
    }
    if (locked != NULL) {
        *locked = entry.lock_until > now;
    }
    return 1;
}

int reunix_login_clear_failures(const char *name)
{
    struct shadow_entry entry;

    if (!shadow_entry_read(name, &entry)) {
        return 0;
    }
    if (entry.fail_count == 0 && entry.lock_until == 0) {
        return 0;
    }
    entry.fail_count = 0;
    entry.lock_until = 0;
    return shadow_entry_write(name, &entry) == 0 ? 1 : 0;
}

int reunix_remove_shadow_entry(const char *name)
{
    char path[AUTH_LINE_CAPACITY];
    char database[AUTH_DB_CAPACITY];
    char updated[AUTH_DB_CAPACITY];
    const char *cursor;
    size_t out_length = 0;
    int removed = 0;

    if (name == NULL || name[0] == '\0') {
        return -1;
    }
    snprintf(path, sizeof(path), "%s/shadow", etc_dir());
    if (read_file(path, database, sizeof(database)) < 0) {
        return 0;
    }
    cursor = database;
    while (*cursor != '\0') {
        size_t length = line_length(cursor);
        char line[AUTH_LINE_CAPACITY];
        char *colon;

        copy_field(cursor, length, line, sizeof(line));
        colon = strchr(line, ':');
        if (colon != NULL && (size_t)(colon - line) == strlen(name) &&
            strncmp(line, name, strlen(name)) == 0) {
            removed = 1;
        } else {
            if (out_length + length + 1 >= sizeof(updated)) {
                return -1;
            }
            memcpy(updated + out_length, cursor, length);
            out_length += length;
            updated[out_length++] = '\n';
        }
        cursor += length;
        if (*cursor == '\n') {
            cursor++;
        }
    }
    if (!removed) {
        return 0;
    }
    updated[out_length] = '\0';
    if (write_file(path, updated, out_length) != 0) {
        return -1;
    }
#if REUNIX_FREESTANDING
    (void)v7_chmod(path, 0600);
#endif
    return 0;
}

#if !REUNIX_FREESTANDING
int reunix_verify_crypt_password(const char *password, const char *stored)
{
    const char *computed;
    char local[256];
    size_t length;
    unsigned char difference = 0;

    if (password == NULL || stored == NULL || reunix_password_locked(stored)) {
        return 0;
    }
    if (stored[0] != '$' && strlen(stored) != 13) {
        return 0;
    }
#if defined(__linux__)
    {
        struct crypt_data data;

        memset(&data, 0, sizeof(data));
        computed = crypt_r(password, stored, &data);
        if (computed == NULL) {
            return 0;
        }
        snprintf(local, sizeof(local), "%s", computed);
        computed = local;
    }
#else
    computed = crypt(password, stored);
    if (computed == NULL) {
        return 0;
    }
    snprintf(local, sizeof(local), "%s", computed);
    computed = local;
#endif
    length = strlen(stored);
    if (strlen(computed) != length) {
        return 0;
    }
    for (size_t index = 0; index < length; index++) {
        difference |= (unsigned char)(stored[index] ^ computed[index]);
    }
    return difference == 0;
}
#endif

static int reunix_verify_stored(const char *password, const char *stored)
{
    if (strncmp(stored, "$r1$", 4) == 0) {
        return reunix_verify_password(password, stored);
    }
#if !REUNIX_FREESTANDING
    return reunix_verify_crypt_password(password, stored);
#else
    return 0;
#endif
}

int reunix_check_login(const char *name, const char *password)
{
    struct reunix_account account;
    char stored[AUTH_LINE_CAPACITY];

    if (!reunix_find_account(name, &account)) {
        return 0;
    }
    if (strcmp(account.password, "x") == 0) {
        if (!reunix_get_shadow_hash(name, stored, sizeof(stored))) {
            return 0;
        }
    } else if (strncmp(account.password, "$r1$", 4) == 0 ||
               account.password[0] == '$' || strlen(account.password) == 13) {
        snprintf(stored, sizeof(stored), "%s", account.password);
    } else {
        return 0;
    }
    return reunix_verify_stored(password, stored);
}

int reunix_list_accounts(struct reunix_account *out, int max_accounts)
{
    char path[AUTH_LINE_CAPACITY];
    char database[AUTH_DB_CAPACITY];
    const char *cursor;
    int count = 0;

    if (out == NULL || max_accounts <= 0) {
        return 0;
    }
    snprintf(path, sizeof(path), "%s/passwd", etc_dir());
    if (read_file(path, database, sizeof(database)) < 0) {
        return 0;
    }
    cursor = database;
    while (*cursor != '\0' && count < max_accounts) {
        size_t length = line_length(cursor);
        char line[AUTH_LINE_CAPACITY];
        struct reunix_account account;

        copy_field(cursor, length, line, sizeof(line));
        if (line[0] != '#' && line[0] != '\0' && parse_passwd_line(line, &account)) {
            out[count++] = account;
        }
        cursor += length;
        if (*cursor == '\n') {
            cursor++;
        }
    }
    return count;
}

int reunix_group_membership(const char *name, int *gids, int max_gids)
{
    char path[AUTH_LINE_CAPACITY];
    char database[AUTH_DB_CAPACITY];
    const char *cursor;
    int count = 0;

    if (name == NULL || name[0] == '\0' || gids == NULL || max_gids <= 0) {
        return 0;
    }
    snprintf(path, sizeof(path), "%s/group", etc_dir());
    if (read_file(path, database, sizeof(database)) < 0) {
        return 0;
    }
    cursor = database;
    while (*cursor != '\0' && count < max_gids) {
        size_t length = line_length(cursor);
        char line[AUTH_LINE_CAPACITY];
        char *fields[8];
        int field_count;
        int gid;

        copy_field(cursor, length, line, sizeof(line));
        if (line[0] != '#' && line[0] != '\0') {
            field_count = split_fields(line, fields, 8);
            if (field_count >= 4 && parse_int_field(fields[2], &gid) &&
                gid >= 0) {
                const char *member = fields[3];
                size_t name_length = strlen(name);
                while (*member != '\0') {
                    const char *comma = strchr(member, ',');
                    size_t member_length = comma != NULL
                                               ? (size_t)(comma - member)
                                               : strlen(member);
                    if (member_length == name_length &&
                        strncmp(member, name, name_length) == 0) {
                        int duplicate = 0;
                        for (int index = 0; index < count; index++) {
                            if (gids[index] == gid) {
                                duplicate = 1;
                                break;
                            }
                        }
                        if (!duplicate) {
                            gids[count++] = gid;
                        }
                        break;
                    }
                    if (comma == NULL) {
                        break;
                    }
                    member = comma + 1;
                }
            }
        }
        cursor += length;
        if (*cursor == '\n') {
            cursor++;
        }
    }
    return count;
}

int reunix_add_account(const char *name, int uid, int gid, const char *home,
                       const char *shell)
{
    char path[AUTH_LINE_CAPACITY];
    char database[AUTH_DB_CAPACITY];
    char updated[AUTH_DB_CAPACITY];
    struct reunix_account existing;
    size_t length;
    int written;

    if (name == NULL || name[0] == '\0' || uid < 0 || gid < 0) {
        return -1;
    }
    if (reunix_find_account(name, &existing)) {
        return 0;
    }
    snprintf(path, sizeof(path), "%s/passwd", etc_dir());
    if (read_file(path, database, sizeof(database)) < 0) {
        database[0] = '\0';
    }
    length = strlen(database);
    if (length > 0 && database[length - 1] != '\n' && length + 1 < sizeof(database)) {
        database[length++] = '\n';
        database[length] = '\0';
    }
    written = snprintf(updated, sizeof(updated), "%s%s:x:%d:%d:ReUnix Account:%s:%s\n",
                       database, name, uid, gid, home != NULL ? home : "/",
                       shell != NULL ? shell : "/bin/sh");
    if (written < 0 || (size_t)written >= sizeof(updated)) {
        return -1;
    }
    if (write_file(path, updated, (size_t)written) != 0) {
        return -1;
    }
    if (reunix_set_shadow_hash(name, "!locked") != 0) {
        return -1;
    }
    return 0;
}

int reunix_set_password(const char *name, const char *password)
{
    unsigned char salt[REUNIX_AUTH_SALT_BYTES];
    char hash[160];
    uint32_t state;

    if (name == NULL || password == NULL || password[0] == '\0') {
        return -1;
    }
#if REUNIX_FREESTANDING
    state = (uint32_t)v7_time(NULL);
    state ^= (uint32_t)v7_getpid() << 16;
#else
    state = (uint32_t)time(NULL);
    state ^= (uint32_t)getpid() << 16;
#endif
    state ^= (uint32_t)((uintptr_t)&state);
    state += 0x9e3779b9U;
    for (size_t index = 0; index < REUNIX_AUTH_SALT_BYTES; index++) {
        state = state * 1664525U + 1013904223U;
        salt[index] = (unsigned char)(state >> 24);
    }
    if (reunix_make_password_hash(password, salt, hash, sizeof(hash)) != 0) {
        return -1;
    }
    return reunix_set_shadow_hash(name, hash);
}
