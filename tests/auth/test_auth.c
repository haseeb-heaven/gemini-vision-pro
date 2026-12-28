/* ReUnix project code; not part of original Research Unix V7. */
#define _POSIX_C_SOURCE 200809L
#define _XOPEN_SOURCE 700
#define _DARWIN_C_SOURCE 1
/* Host tests for PBKDF2-HMAC-SHA256 password hashing and shadow accounts. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <v7_auth.h>

static int failures = 0;

static void expect(int condition, const char *message)
{
    if (!condition) {
        fprintf(stderr, "FAIL %s\n", message);
        failures++;
    }
}

static void print_hex(const unsigned char *data, size_t length)
{
    for (size_t i = 0; i < length; i++) {
        printf("%02x", data[i]);
    }
}

static void check_vector(const char *password, const char *salt,
                         unsigned rounds, const char *expected)
{
    unsigned char digest[REUNIX_AUTH_HASH_BYTES];
    char hex[REUNIX_AUTH_HASH_BYTES * 2 + 1];
    static const char digits[] = "0123456789abcdef";

    reunix_pbkdf2_sha256(password, (const unsigned char *)salt,
                         strlen(salt), rounds, digest);
    for (size_t i = 0; i < REUNIX_AUTH_HASH_BYTES; i++) {
        hex[i * 2] = digits[digest[i] >> 4];
        hex[i * 2 + 1] = digits[digest[i] & 0x0f];
    }
    hex[REUNIX_AUTH_HASH_BYTES * 2] = '\0';
    if (strcmp(hex, expected) != 0) {
        fprintf(stderr, "FAIL pbkdf2 rounds=%u got %s\n", rounds, hex);
        failures++;
    }
}

static void test_hash(void)
{
    const unsigned char salt[REUNIX_AUTH_SALT_BYTES] = {
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05,
        0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b
    };
    char hash[160];
    char other[160];

    check_vector("password", "salt", 1,
                 "120fb6cffcf8b32c43e7225256c4f837a86548c92ccc35480805987cb70be17b");
    check_vector("password", "salt", 2,
                 "ae4d0c95af6b46d32d0adff928f06dd02a303f8ef3c251dfd6e2d85a95474c43");
    check_vector("password", "salt", 4096,
                 "c5e478d59288c841aa530db6845c4c8d962893a001ce4e11a4963873aa98134a");

    expect(reunix_make_password_hash("hello", salt, hash, sizeof(hash)) == 0,
           "make hash");
    expect(strncmp(hash, "$r1$5000$000102030405060708090a0b$", 34) == 0,
           "hash format prefix");
    expect(reunix_verify_password("hello", hash) == 1, "verify correct password");
    expect(reunix_verify_password("wrong", hash) == 0, "verify wrong password");
    expect(reunix_password_locked("!locked") == 1, "locked marker");
    expect(reunix_password_locked("*") == 1, "asterisk marker");
    expect(reunix_password_locked("") == 1, "empty marker");

    expect(reunix_make_password_hash("hello", salt, other, sizeof(other)) == 0 &&
           strcmp(hash, other) == 0, "deterministic salt");
    print_hex(salt, REUNIX_AUTH_SALT_BYTES);
    printf("\n");
}

static void test_accounts(void)
{
    char path[256];
    char root[64];
    char hash[160];
    const unsigned char salt[REUNIX_AUTH_SALT_BYTES] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    struct reunix_account account;
    FILE *fp;

    snprintf(root, sizeof(root), "/tmp/reunix-auth-test-%ld", (long)getpid());
    (void)rmdir(root);
    expect(mkdir(root, 0700) == 0, "mkdir temp");
    snprintf(path, sizeof(path), "%s/passwd", root);
    fp = fopen(path, "w");
    expect(fp != NULL, "write passwd");
    if (fp != NULL) {
        fputs("root:x:0:0:Root:/:/bin/sh\n", fp);
        fputs("alice:x:1000:1000:Alice:/home/alice:/bin/sh\n", fp);
        fclose(fp);
    }
    expect(reunix_make_password_hash("secret", salt, hash, sizeof(hash)) == 0,
           "make alice hash");
    setenv("REUNIX_ETC", root, 1);
    expect(reunix_find_account("alice", &account) == 1, "find alice");
    expect(account.uid == 1000 && account.gid == 1000, "alice ids");
    expect(strcmp(account.home, "/home/alice") == 0, "alice home");
    expect(reunix_find_account_uid(1000, &account) == 1, "find uid 1000");
    expect(reunix_set_shadow_hash("alice", hash) == 0, "set shadow");
    expect(reunix_check_login("alice", "secret") == 1, "alice login ok");
    expect(reunix_check_login("alice", "bad") == 0, "alice login bad");
    expect(reunix_check_login("nobody", "secret") == 0, "missing account");
    expect(reunix_set_shadow_hash("alice", "!locked") == 0, "lock alice");
    expect(reunix_check_login("alice", "secret") == 0, "locked login denied");
    expect(reunix_remove_shadow_entry("alice") == 0, "remove shadow");
    {
        char line[128];
        int found = 0;
        snprintf(path, sizeof(path), "%s/shadow", root);
        fp = fopen(path, "r");
        if (fp != NULL) {
            while (fgets(line, sizeof(line), fp) != NULL) {
                if (strncmp(line, "alice:", 6) == 0) {
                    found = 1;
                }
            }
            fclose(fp);
        }
        expect(!found, "alice shadow entry removed");
    }
    snprintf(path, sizeof(path), "%s/shadow", root);
    (void)unlink(path);
    snprintf(path, sizeof(path), "%s/passwd", root);
    (void)unlink(path);
    (void)rmdir(root);
}

static void write_text(const char *path, const char *text)
{
    FILE *fp = fopen(path, "w");
    if (fp != NULL) {
        fputs(text, fp);
        fclose(fp);
    }
    expect(fp != NULL, "write test file");
}

static void test_hash_edges(void)
{
    const unsigned char salt[REUNIX_AUTH_SALT_BYTES] = {
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05,
        0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b
    };
    char hash[160];
    char small[8];

    expect(reunix_make_password_hash("hello", salt, hash, sizeof(hash)) == 0,
           "edge make hash");
    expect(reunix_make_password_hash("hello", salt, small, sizeof(small)) != 0,
           "short output rejected");
    expect(reunix_password_locked(NULL) == 1, "locked NULL");
    expect(reunix_verify_password(NULL, hash) == 0, "verify NULL password");
    expect(reunix_verify_password("hello", NULL) == 0, "verify NULL hash");
    expect(reunix_verify_password("hello", "!locked") == 0, "verify locked");
    expect(reunix_verify_password("hello", "plain") == 0, "verify plain");
    expect(reunix_verify_password("hello", "$r1$5000$000102030405060708090a0b") == 0,
           "verify missing hash part");
    expect(reunix_verify_password("hello", "$r1$5000") == 0, "verify malformed");
    expect(reunix_verify_password("hello", "$r1$abc$000102030405060708090a0b$00") == 0,
           "verify non-numeric rounds");
    expect(reunix_verify_password("hello", "$r1$0$000102030405060708090a0b$00") == 0,
           "verify zero rounds");
    expect(reunix_verify_password("hello", "$r1$1000001$000102030405060708090a0b$00") == 0,
           "verify excessive rounds");
    expect(reunix_verify_password("hello", "$r1$5000$000102030405060708090a0b$") == 0,
           "verify empty hash");
    expect(reunix_verify_password("hello", "$r1$5000$zz0102030405060708090a0b$00") == 0,
           "verify bad hex salt");
    expect(reunix_verify_password("hello", "$r1$5000$000102030405060708090a0b$00") == 0,
           "verify short hash");
    expect(reunix_verify_password("hello", "$r1$5000$000102030405060708090a0b$c08b713dfbe4f78295012b865562c0cf31d0cc1eebdd5d748e61f8ce75f1a776") == 1,
           "verify known hash");
    expect(reunix_verify_password("hello", "$r1$5000$000102030405060708090a0bz$c08b713dfbe4f78295012b865562c0cf31d0cc1eebdd5d748e61f8ce75f1a776") == 0,
           "verify odd salt hex length");
}

static void test_account_edges(void)
{
    char root[256];
    char passwd[300];
    char shadow[300];
    char stored[256];
    struct reunix_account account;

    snprintf(root, sizeof(root), "/tmp/reunix-auth-edge-%ld", (long)getpid());
    (void)rmdir(root);
    expect(mkdir(root, 0700) == 0, "mkdir edge root");
    snprintf(passwd, sizeof(passwd), "%s/passwd", root);
    snprintf(shadow, sizeof(shadow), "%s/shadow", root);
    setenv("REUNIX_ETC", root, 1);

    expect(reunix_find_account("alice", &account) == 0, "missing passwd file");
    expect(reunix_find_account_uid(0, &account) == 0, "missing passwd uid");
    expect(reunix_find_account(NULL, &account) == 0, "NULL account name");
    expect(reunix_find_account("", &account) == 0, "empty account name");
    expect(reunix_get_shadow_hash("alice", stored, sizeof(stored)) == 0, "missing shadow");
    expect(reunix_get_shadow_hash(NULL, stored, sizeof(stored)) == 0, "NULL shadow name");
    expect(reunix_get_shadow_hash("alice", stored, 0) == 0, "zero shadow capacity");
    expect(reunix_remove_shadow_entry("alice") == 0, "remove missing shadow");
    expect(reunix_remove_shadow_entry(NULL) == -1, "remove NULL shadow");
    expect(reunix_set_shadow_hash(NULL, "x") == -1, "set NULL shadow name");
    expect(reunix_set_shadow_hash("alice", NULL) == -1, "set NULL shadow hash");

    write_text(passwd,
               "# comment line\n"
               "\n"
               "malformed:x:notnum:1000:B:M:/:/bin/sh\n"
               "negative:x:-1:1000:Neg:/:/bin/sh\n"
               "short:x:10:10\n"
               "emptyhome:x:1000:1000::/:/bin/sh\n");
    expect(reunix_find_account("malformed", &account) == 0, "malformed uid rejected");
    expect(reunix_find_account("negative", &account) == 0, "negative uid rejected");
    expect(reunix_find_account("short", &account) == 0, "short passwd line rejected");
    expect(reunix_find_account("comment line", &account) == 0, "comment skipped");
    expect(reunix_find_account("emptyhome", &account) == 1, "empty home account");
    expect(strcmp(account.home, "/") == 0 && strcmp(account.shell, "/bin/sh") == 0,
           "empty home/shell defaults");
    expect(reunix_find_account_uid(1000, &account) == 1, "find uid 1000 edge");
    expect(reunix_find_account_uid(4242, &account) == 0, "missing uid");
    expect(reunix_check_login("emptyhome", "x") == 0, "plain password rejected");

    write_text(passwd,
               "shadowed:x:1201:1201:Shadow:/:/bin/sh\n"
               "plain:plaintext:1202:1202:Plain:/:/bin/sh\n");
    expect(reunix_check_login("plain", "plaintext") == 0, "plaintext password rejected");
    expect(reunix_check_login("shadowed", "pw") == 0, "shadow missing entry");
    expect(reunix_check_login("nobody", "pw") == 0, "missing account login");

    write_text(shadow,
               "# shadow comment\n"
               "\n"
               "malformedline\n"
               "shadowed:!locked:0:0:99999:7:::\n");
    expect(reunix_get_shadow_hash("shadowed", stored, sizeof(stored)) == 1, "get shadow hash");
    expect(strcmp(stored, "!locked") == 0, "shadow hash value");
    expect(reunix_check_login("shadowed", "pw") == 0, "locked shadow login");
    expect(reunix_remove_shadow_entry("noentry") == 0, "remove absent entry");
    expect(reunix_set_shadow_hash("shadowed", "replaced") == 0, "update shadow entry");
    expect(reunix_get_shadow_hash("shadowed", stored, sizeof(stored)) == 1 &&
           strcmp(stored, "replaced") == 0, "updated shadow value");

    /* set_shadow_hash when the shadow file does not exist creates it. */
    (void)unlink(shadow);
    expect(reunix_set_shadow_hash("fresh", "hash") == 0, "create shadow file");
    expect(reunix_get_shadow_hash("fresh", stored, sizeof(stored)) == 1 &&
           strcmp(stored, "hash") == 0, "fresh shadow entry");

    /* Write failure: shadow path points to a missing directory. */
    {
        char missing[320];
        snprintf(missing, sizeof(missing), "%s/no-such-dir", root);
        setenv("REUNIX_ETC", missing, 1);
        expect(reunix_set_shadow_hash("x", "y") == -1, "set shadow write failure");
        setenv("REUNIX_ETC", root, 1);
    }

    (void)unlink(shadow);
    (void)unlink(passwd);
    (void)rmdir(root);
}


static void test_account_management(void)
{
    char root[256];
    char passwd[300];
    char shadow[300];
    struct reunix_account accounts[8];
    struct reunix_account account;

    snprintf(root, sizeof(root), "reunix-auth-manage-XXXXXX");
    expect(mkdtemp(root) != NULL, "mkdtemp manage root");
    snprintf(passwd, sizeof(passwd), "%s/passwd", root);
    snprintf(shadow, sizeof(shadow), "%s/shadow", root);
    setenv("REUNIX_ETC", root, 1);

    expect(reunix_add_account("bob", 1000, 1000, "/home/bob", "/bin/sh") == 0,
           "add bob account");
    expect(reunix_find_account("bob", &account) == 1, "find added bob");
    expect(account.uid == 1000 && account.gid == 1000, "bob ids");
    expect(strcmp(account.home, "/home/bob") == 0, "bob home");
    expect(strcmp(account.shell, "/bin/sh") == 0, "bob shell");
    expect(reunix_check_login("bob", "anything") == 0, "new account is locked");
    expect(reunix_add_account("bob", 1001, 1001, "/home/bob2", "/bin/sh") == 0,
           "add existing account is a no-op");
    expect(reunix_find_account("bob", &account) == 1 && account.uid == 1000,
           "existing account unchanged");
    expect(reunix_add_account(NULL, 1, 1, "/", "/bin/sh") == -1, "add NULL account");
    expect(reunix_add_account("", 1, 1, "/", "/bin/sh") == -1, "add empty account");

    expect(reunix_set_password("bob", "") == -1, "empty password rejected");
    expect(reunix_set_password("bob", "bobpw") == 0, "set bob password");
    expect(reunix_check_login("bob", "bobpw") == 1, "bob login after set");
    expect(reunix_check_login("bob", "wrong") == 0, "bob wrong password");
    expect(reunix_set_password("bob", "bobpw2") == 0, "reset bob password");
    expect(reunix_check_login("bob", "bobpw") == 0, "old bob password rejected");
    expect(reunix_check_login("bob", "bobpw2") == 1, "new bob password accepted");

    expect(reunix_list_accounts(accounts, 8) == 1, "list one account");
    expect(strcmp(accounts[0].name, "bob") == 0 && accounts[0].uid == 1000,
           "listed account fields");
    expect(reunix_list_accounts(accounts, 0) == 0, "list zero accounts");
    expect(reunix_list_accounts(NULL, 8) == 0, "list NULL output");

    (void)unlink(shadow);
    (void)unlink(passwd);
    (void)rmdir(root);
}


static void test_group_membership(void)
{
    char root[256];
    char path[300];
    int gids[8];
    FILE *fp;

    snprintf(root, sizeof(root), "reunix-auth-groups-XXXXXX");
    expect(mkdtemp(root) != NULL, "mkdtemp group root");
    snprintf(path, sizeof(path), "%s/group", root);
    fp = fopen(path, "w");
    expect(fp != NULL, "write group file");
    if (fp != NULL) {
        fputs("wheel:*:0:root,alice\n", fp);
        fputs("dev:*:1200:alice,bob\n", fp);
        fputs("dup:*:1200:alice\n", fp);
        fputs("empty:*:1300:\n", fp);
        fputs("malformed-line-without-colons\n", fp);
        fputs("# comment:*:1400:alice\n", fp);
        fclose(fp);
    }
    setenv("REUNIX_ETC", root, 1);
    expect(reunix_group_membership("alice", gids, 8) == 2 &&
           gids[0] == 0 && gids[1] == 1200, "alice supplementary groups");
    expect(reunix_group_membership("bob", gids, 8) == 1 && gids[0] == 1200,
           "bob supplementary groups");
    expect(reunix_group_membership("ali", gids, 8) == 0,
           "prefix name is not a group member");
    expect(reunix_group_membership("alice", gids, 1) == 1 && gids[0] == 0,
           "group membership truncates to max");
    expect(reunix_group_membership(NULL, gids, 8) == 0, "NULL group user");
    expect(reunix_group_membership("alice", NULL, 8) == 0, "NULL group output");
    expect(reunix_group_membership("alice", gids, 0) == 0, "zero group capacity");
    (void)unlink(path);
    (void)rmdir(root);
}

static void test_lockout_and_aging(void)
{
    char root[256];
    char passwd[300];
    char shadow[300];
    struct reunix_account account;
    struct reunix_shadow_status status;
    int now = (int)time(NULL);
    int locked = 0;
    int retry = 0;
    int i;
    FILE *fp;

    snprintf(root, sizeof(root), "reunix-auth-lockout-XXXXXX");
    expect(mkdtemp(root) != NULL, "mkdtemp lockout root");
    snprintf(passwd, sizeof(passwd), "%s/passwd", root);
    snprintf(shadow, sizeof(shadow), "%s/shadow", root);
    fp = fopen(passwd, "w");
    expect(fp != NULL, "write lockout passwd");
    if (fp != NULL) {
        fputs("carol:x:1002:1002:Carol:/home/carol:/bin/sh\n", fp);
        fclose(fp);
    }
    setenv("REUNIX_ETC", root, 1);
    expect(reunix_set_password("carol", "carolpw") == 0, "set carol password");
    expect(reunix_find_account("carol", &account) == 1, "find carol");
    expect(reunix_shadow_status("carol", &status) == 1, "read carol shadow status");
    expect(status.min_days == 0 && status.max_days == REUNIX_AUTH_MAX_DAYS &&
           status.fail_count == 0 && status.lock_until == 0,
           "default aging and no lockout");
    expect(status.last_change == now / 86400, "password change day recorded");
    expect(reunix_password_expired("carol", now) == 0, "fresh password not expired");
    expect(reunix_password_change_allowed("carol", now) == 1,
           "no minimum age allows immediate change");

    for (i = 0; i < REUNIX_AUTH_MAX_FAILS - 1; i++) {
        locked = 0;
        expect(reunix_login_record_failure("carol", now, &locked) == 1 &&
               locked == 0, "failure below threshold keeps account open");
    }
    locked = 0;
    expect(reunix_login_record_failure("carol", now, &locked) == 1 &&
           locked == 1, "threshold failure locks account");
    expect(reunix_login_is_locked("carol", now, &retry) == 1 &&
           retry == REUNIX_AUTH_LOCK_SECONDS, "locked account reports retry");
    expect(reunix_check_login("carol", "carolpw") == 1,
           "lockout is enforced by login policy, not hash verification");
    expect(reunix_login_is_locked("carol", now + REUNIX_AUTH_LOCK_SECONDS + 1,
                                  &retry) == 0, "lock expires after window");
    locked = 0;
    expect(reunix_login_record_failure("carol",
                                       now + REUNIX_AUTH_LOCK_SECONDS + 1,
                                       &locked) == 1 && locked == 0,
           "expired lock resets failure count");
    (void)reunix_login_clear_failures("carol");
    expect(reunix_shadow_status("carol", &status) == 1 &&
           status.fail_count == 0 && status.lock_until == 0,
           "clear failures resets lockout state");
    expect(reunix_login_clear_failures("carol") == 0,
           "clear failures is a no-op when clean");

    expect(reunix_shadow_set_aging("carol", 1, 30) == 0, "set aging policy");
    expect(reunix_shadow_set_aging("carol", 5, 2) == -1, "min above max rejected");
    expect(reunix_shadow_set_aging("carol", -1, 2) == -1, "negative min rejected");
    expect(reunix_shadow_set_aging("carol", 1, 200000) == -1, "huge max rejected");
    expect(reunix_shadow_status("carol", &status) == 1 &&
           status.min_days == 1 && status.max_days == 30, "aging policy stored");
    expect(reunix_password_expired("carol", now) == 0, "password within max age");
    expect(reunix_password_expired("carol", now + 30 * 86400) == 1,
           "password expires at max age");
    expect(reunix_password_change_allowed("carol", now) == 0,
           "minimum age blocks immediate change");
    expect(reunix_password_change_allowed("carol", now + 2 * 86400) == 1,
           "minimum age elapses after min days");
    expect(reunix_shadow_expire("carol") == 0, "expire password");
    expect(reunix_password_expired("carol", now) == 1,
           "expired password requires change");
    expect(reunix_set_password("carol", "carolpw2") == 0,
           "password change after expiry");
    expect(reunix_password_expired("carol", now) == 0,
           "password change clears expiry");

    locked = 0;
    expect(reunix_login_record_failure("ghost", now, &locked) == 0,
           "unknown account does not create shadow state");
    {
        char line[256];
        int found = 0;

        fp = fopen(shadow, "r");
        if (fp != NULL) {
            while (fgets(line, sizeof(line), fp) != NULL) {
                if (strncmp(line, "ghost:", 6) == 0) {
                    found = 1;
                }
            }
            fclose(fp);
        }
        expect(!found, "unknown account shadow entry not created");
    }
    (void)unlink(shadow);
    (void)unlink(passwd);
    (void)rmdir(root);
}

static void test_hash_fuzz(void)
{
    const unsigned char salt[REUNIX_AUTH_SALT_BYTES] = {
        0x11, 0x22, 0x33, 0x44, 0x55, 0x66,
        0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc
    };
    char hash[160];
    char mutated[160];
    unsigned int state = 0x5740c0deU;
    int i;
    int j;

    expect(reunix_make_password_hash("secret", salt, hash, sizeof(hash)) == 0,
           "fuzz base hash");
    expect(reunix_verify_password("secret", hash) == 1, "fuzz base verify");

    /* Every single-character corruption of the stored hash must reject. */
    for (i = 0; hash[i] != '\0' && i < 80; i++) {
        snprintf(mutated, sizeof(mutated), "%s", hash);
        if (mutated[i] >= '0' && mutated[i] <= '9') {
            mutated[i] = 'a';
        } else if (mutated[i] >= 'a' && mutated[i] <= 'f') {
            mutated[i] = '0';
        } else if (mutated[i] == '$') {
            mutated[i] = '!';
        } else {
            mutated[i] = 'x';
        }
        expect(reunix_verify_password("secret", mutated) == 0,
               "corrupted stored hash rejected");
    }
    /* Truncations, malformed templates and random strings. */
    for (i = 0; i < (int)strlen(hash); i += 7) {
        snprintf(mutated, sizeof(mutated), "%.*s", i, hash);
        expect(reunix_verify_password("secret", mutated) == 0,
               "truncated hash rejected");
    }
    expect(reunix_verify_password("secret", "$r1$") == 0, "bare template rejected");
    expect(reunix_verify_password("secret", "$r1$abc$d") == 0, "short template rejected");
    expect(reunix_verify_password("secret", "$r1$5000$zz") == 0, "non-hex salt rejected");
    expect(reunix_verify_password("secret", "") == 0, "empty stored hash rejected");
    expect(reunix_verify_password(NULL, hash) == 0, "NULL password rejected");
    expect(reunix_verify_password("secret", NULL) == 0, "NULL stored hash rejected");
    for (i = 0; i < 60; i++) {
        char random_text[96];
        int length = 0;

        state = state * 1664525U + 1013904223U;
        length = (int)(state % 90U);
        for (j = 0; j < length && j < (int)sizeof(random_text) - 1; j++) {
            state = state * 1664525U + 1013904223U;
            random_text[j] = (char)(32 + (state % 95U));
        }
        random_text[j] = '\0';
        if (i % 3 == 0) {
            char prefixed[160];
            snprintf(prefixed, sizeof(prefixed), "$r1$%d$%s", 1 + i, random_text);
            expect(reunix_verify_password("secret", prefixed) == 0,
                   "random prefixed hash rejected");
        } else {
            expect(reunix_verify_password(random_text, random_text) == 0,
                   "random stored hash rejected");
        }
    }
}

int main(void)
{
    test_hash();
    test_hash_edges();
    test_accounts();
    test_account_edges();
    test_account_management();
    test_group_membership();
    test_lockout_and_aging();
    test_hash_fuzz();
    if (failures != 0) {
        fprintf(stderr, "FAIL auth tests: %d failures\n", failures);
        return 1;
    }
    printf("PASS auth\n");
    return 0;
}
