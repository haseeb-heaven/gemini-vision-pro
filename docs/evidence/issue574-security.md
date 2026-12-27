# Issue #574 security evidence (ReUnix V7 IA-32 guest)

Image tested: `build-x86/reunix-v10-0.2.1-x86.img` (sha256
`51fff3e0fa6ef40b38beadfa68d93be2898ebcd0297f775c20eb0ad71ec9aea0`).
All runs used QEMU `-M pc -m 1024 -rtc base=utc` on the real V7 guest.

| Command | Result |
|---|---|
| `ctest --test-dir build --output-on-failure` | 44/44 tests passed |
| `tests/security/run-qemu-issue574-acceptance.sh` | `PASS issue574-acceptance (92 PASS lines)` |
| `tests/auth/run-qemu-auth-acceptance.sh` | `PASS auth-acceptance` (wrong-password rejections, supplementary group 1200, `/etc/shadow`, `/etc/passwd` protection, password change survives reboot) |
| `tests/security/run-qemu-graphical-session.sh` | `PASS graphical-session-acceptance` |
| `tests/security/run-qemu-integrity.sh` | `PASS integrity-clean-boot`, `PASS integrity-tampered-binary`, `PASS integrity-forged-signature`, `PASS integrity-acceptance` |
| `tests/kernel/run-qemu-security-tests.sh` | `PASS kernel-security-guard` (legacy issue #54 regression) |
| `tests/security/run-qemu-security-acceptance.sh` | `PASS kernel-security-acceptance` (legacy issue #54 regression) |

Guest suite markers (`build-x86/issue574-security-qemu.log`):

```text
ISSUE574 GUEST SECURITY START
PASS group: supplementary group reads 0640 file
PASS group: supplementary group reads 0640 device node
PASS group: nonmember denied 0640 file
PASS group: nonmember denied 0640 device node
...
92 PASS lines, zero FAIL lines
```

Graphical session markers (`build-x86/ude-session-security-qemu.log`):

```text
REUNIX_SESSION_PRIV_DROPPED user=reunix uid=1000 gid=1000 groups=1
REUNIX_SESSION_SHADOW_DENIED user=reunix
REUNIX_SESSION_HOME_WRITABLE user=reunix
REUNIX_SESSION_LOCKED user=reunix
REUNIX_SESSION_UNLOCK_DENIED user=reunix
REUNIX_SESSION_UNLOCKED user=reunix
REUNIX_SESSION_LOGOUT user=reunix
REUNIX_SESSION_PRIV_DROPPED user=guest uid=1001 gid=1001 groups=1
REUNIX_SESSION_SHADOW_DENIED user=guest
REUNIX_SESSION_HOME_WRITABLE user=guest
REUNIX_SESSION_LOGIN user=guest uid=1001 gid=1001
REUNIX_SESSION_LOGOUT user=guest
```

Boot integrity markers: clean boot prints `REUNIX_INTEGRITY_OK files=6`;
tampering with `/bin/login` yields `hash_mismatch` and panic
`integrity verification failed`; a forged `/etc/integrity` signature yields
`bad_signature` and the same fail-closed panic.
