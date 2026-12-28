/* ReUnix project code; not part of original Research Unix V7.
 * Guest-side auth parity check: shadow aging policy and login lockout on the
 * real /etc/passwd and /etc/shadow inside a booted ReUnix image. */

#include <stdio.h>
#include <string.h>

#include <v7_sys.h>
#include <v7_auth.h>

#define TEST_ACCOUNT "s574auth"

static int failures;

static void expect(int condition, const char *label)
{
    if (condition) {
        printf("PASS %s\n", label);
    } else {
        printf("FAIL %s\n", label);
        failures++;
    }
}

static int run_passwd(const char *a1, const char *a2, const char *a3,
                      const char *a4)
{
    int pid = v7_fork();
    int status = 0;

    if (pid == 0) {
        char *argv[6];
        int n = 0;

        argv[n++] = (char *)"/bin/passwd";
        if (a1 != NULL) {
            argv[n++] = (char *)a1;
        }
        if (a2 != NULL) {
            argv[n++] = (char *)a2;
        }
        if (a3 != NULL) {
            argv[n++] = (char *)a3;
        }
        if (a4 != NULL) {
            argv[n++] = (char *)a4;
        }
        argv[n] = NULL;
        (void)v7_execve("/bin/passwd", argv, NULL);
        v7_exit(127);
    }
    if (pid < 0) {
        return -1;
    }
    (void)v7_wait(&status);
    return (status >> 8) & 0xff;
}

int main(void)
{
    struct reunix_account account;
    struct reunix_shadow_status status;
    int now = (int)v7_time(NULL);
    int locked = 0;
    int retry = 0;
    int i;

    expect(reunix_add_account(TEST_ACCOUNT, 1099, 1099, "/tmp", "/bin/sh") == 0,
           "auth parity: add test account");
    expect(reunix_set_password(TEST_ACCOUNT, "paritypw1") == 0,
           "auth parity: set password");
    expect(reunix_check_login(TEST_ACCOUNT, "paritypw1") == 1,
           "auth parity: verify new password");
    expect(reunix_check_login(TEST_ACCOUNT, "wrong") == 0,
           "auth parity: reject wrong password");
    expect(reunix_find_account(TEST_ACCOUNT, &account) == 1 &&
           account.uid == 1099, "auth parity: account database entry");

    expect(reunix_shadow_status(TEST_ACCOUNT, &status) == 1,
           "auth parity: shadow status readable");
    expect(status.min_days == 0 && status.max_days == REUNIX_AUTH_MAX_DAYS &&
           status.fail_count == 0 && status.lock_until == 0,
           "auth parity: default aging and lockout fields");

    for (i = 0; i < REUNIX_AUTH_MAX_FAILS - 1; i++) {
        locked = 0;
        expect(reunix_login_record_failure(TEST_ACCOUNT, now, &locked) == 1 &&
               locked == 0, "auth parity: failures below threshold");
    }
    locked = 0;
    expect(reunix_login_record_failure(TEST_ACCOUNT, now, &locked) == 1 &&
           locked == 1, "auth parity: failure threshold locks account");
    expect(reunix_login_is_locked(TEST_ACCOUNT, now, &retry) == 1 &&
           retry == REUNIX_AUTH_LOCK_SECONDS,
           "auth parity: locked account reports retry window");
    expect(reunix_login_is_locked(TEST_ACCOUNT,
                                  now + REUNIX_AUTH_LOCK_SECONDS + 1,
                                  &retry) == 0,
           "auth parity: lock expires after window");
    expect(run_passwd("-u", TEST_ACCOUNT, NULL, NULL) == 0,
           "auth parity: passwd -u exits 0");
    expect(reunix_login_is_locked(TEST_ACCOUNT, now, &retry) == 0,
           "auth parity: passwd -u unlocks the account");
    expect(reunix_login_clear_failures(TEST_ACCOUNT) == 0,
           "auth parity: clear failures is a no-op when clean");

    expect(run_passwd("-m", "1", TEST_ACCOUNT, NULL) == 0,
           "auth parity: passwd -m exits 0");
    expect(run_passwd("-M", "30", TEST_ACCOUNT, NULL) == 0,
           "auth parity: passwd -M exits 0");
    expect(reunix_shadow_status(TEST_ACCOUNT, &status) == 1 &&
               status.min_days == 1 && status.max_days == 30,
           "auth parity: passwd CLI stores aging policy");
    expect(reunix_shadow_set_aging(TEST_ACCOUNT, 5, 2) == -1,
           "auth parity: reject min above max");
    expect(reunix_password_expired(TEST_ACCOUNT, now) == 0,
           "auth parity: password valid within max age");
    expect(reunix_password_expired(TEST_ACCOUNT, now + 30 * 86400) == 1,
           "auth parity: password expires at max age");
    expect(reunix_password_change_allowed(TEST_ACCOUNT, now) == 0,
           "auth parity: minimum age blocks immediate change");
    expect(reunix_password_change_allowed(TEST_ACCOUNT, now + 2 * 86400) == 1,
           "auth parity: minimum age passes later");
    expect(run_passwd("-e", TEST_ACCOUNT, NULL, NULL) == 0,
           "auth parity: passwd -e exits 0");
    expect(reunix_password_expired(TEST_ACCOUNT, now) == 1,
           "auth parity: passwd -e expires password");
    expect(reunix_set_password(TEST_ACCOUNT, "paritypw2") == 0,
           "auth parity: change expired password");
    expect(reunix_password_expired(TEST_ACCOUNT, now) == 0,
           "auth parity: change clears expiry");
    expect(reunix_check_login(TEST_ACCOUNT, "paritypw2") == 1,
           "auth parity: changed password verifies");

    locked = 0;
    expect(reunix_login_record_failure("s574ghost", now, &locked) == 0,
           "auth parity: unknown account is not written to shadow");

    if (failures == 0) {
        printf("AUTH PARITY PASSED\n");
    } else {
        printf("AUTH PARITY FAILED failures=%d\n", failures);
    }
    return failures == 0 ? 0 : 1;
}
