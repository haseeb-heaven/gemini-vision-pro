/* ReUnix project code; not part of original Research Unix V7. */

#ifndef REUNIX_USER_V7_AUTH_H
#define REUNIX_USER_V7_AUTH_H

#include <stddef.h>

#define REUNIX_AUTH_ROUNDS 5000
#define REUNIX_AUTH_SALT_BYTES 12
#define REUNIX_AUTH_HASH_BYTES 32
#define REUNIX_AUTH_MAX_FAILS 5
#define REUNIX_AUTH_LOCK_SECONDS 300
#define REUNIX_AUTH_MAX_DAYS 99999

#define REUNIX_ACCOUNT_NAME_MAX 32
#define REUNIX_ACCOUNT_PATH_MAX 64
#define REUNIX_ACCOUNT_FIELD_MAX 16

struct reunix_account {
    char name[REUNIX_ACCOUNT_NAME_MAX];
    char password[REUNIX_ACCOUNT_FIELD_MAX];
    int uid;
    int gid;
    char home[REUNIX_ACCOUNT_PATH_MAX];
    char shell[REUNIX_ACCOUNT_PATH_MAX];
};

/* Pure PBKDF2-HMAC-SHA256 (RFC 8018) producing one 32-byte block. */
void reunix_pbkdf2_sha256(const char *password, const unsigned char *salt,
                          size_t salt_length, unsigned rounds,
                          unsigned char output[REUNIX_AUTH_HASH_BYTES]);

/* Formats "$r1$<rounds>$<salthex>$<hashhex>". */
int reunix_make_password_hash(const char *password,
                              const unsigned char salt[REUNIX_AUTH_SALT_BYTES],
                              char *out, size_t out_capacity);

/* Returns 1 when password matches a "$r1$..." hash, 0 otherwise. */
int reunix_verify_password(const char *password, const char *stored);

/* Returns 1 for locked/empty stored password fields. */
int reunix_password_locked(const char *stored);

/* /etc/passwd and /etc/shadow lookups. */
int reunix_find_account(const char *name, struct reunix_account *out);
int reunix_find_account_uid(int uid, struct reunix_account *out);
int reunix_get_shadow_hash(const char *name, char *out, size_t capacity);
int reunix_set_shadow_hash(const char *name, const char *hash);
int reunix_remove_shadow_entry(const char *name);

/* Extended /etc/shadow entry state: aging (days) plus login throttling. */
struct reunix_shadow_status {
    int last_change;
    int min_days;
    int max_days;
    int warn_days;
    int fail_count;
    int lock_until;
};

/* Reads the extended fields of an existing shadow entry. 1 = found. */
int reunix_shadow_status(const char *name, struct reunix_shadow_status *out);
int reunix_shadow_set_aging(const char *name, int min_days, int max_days);
int reunix_shadow_expire(const char *name);
int reunix_password_expired(const char *name, int now);
int reunix_password_change_allowed(const char *name, int now);
int reunix_login_is_locked(const char *name, int now, int *retry_after);
int reunix_login_record_failure(const char *name, int now, int *locked);
int reunix_login_clear_failures(const char *name);

/* 1 = accepted, 0 = rejected (missing account, locked, wrong password). */
int reunix_check_login(const char *name, const char *password);

/* Classic crypt(3) hash verification (hosted builds only). */
int reunix_verify_crypt_password(const char *password, const char *stored);

/* Lists passwd accounts; returns the number stored (never more than max_accounts). */
int reunix_list_accounts(struct reunix_account *out, int max_accounts);

/* Adds a locked account (passwd + shadow) if it is missing. 0 = success. */
int reunix_add_account(const char *name, int uid, int gid, const char *home,
                       const char *shell);

/* Generates a fresh salted hash and stores it in shadow. 0 = success. */
int reunix_set_password(const char *name, const char *password);

/* Supplementary gids listed for `name` in /etc/group members field.
 * Returns the number stored (never more than max_gids). */
int reunix_group_membership(const char *name, int *gids, int max_gids);

#endif
