# ReUnix security audit

Working audit for issue #54 (OS security, safety and filesystem integrity).
The historical V7 source stays pristine in `kernel/`; all fixes are in the
downstream C11 tree under `os/` and `gui/`.

## Method

1. Read the downstream syscall implementations in `os/kernel/sys/` and the
   device interfaces in `os/kernel/reunix/`.
2. Compare each destructive operation with the issue's phases.
3. Fix in the kernel, not in UDE.
4. Verify with host CTest and a guest test binary run in QEMU through a serial
   shell (`-m 1024`, V7 IA-32 image).

## Fixed and verified

| # | Hardening gap | Location | Fix | Evidence |
|---|---|---|---|---|
| 1 | Root could unlink `/`, filesystem roots and top-level system directories | `os/kernel/sys/sys4.c` | `EPERM` for root inode, mounted roots and protected root entries | QEMU: `/etc` `EPERM`, `/` `ENOENT` |
| 2 | `unlink(".")` / `unlink("..")` corrupted the directory tree | `os/kernel/sys/sys4.c` | Explicit `EPERM` | QEMU: both `EPERM` |
| 3 | Even root could unlink a non-empty directory | `os/kernel/sys/sys4.c` | `EEXIST` after scanning the directory | QEMU: `EEXIST` |
| 4 | `/etc/passwd`, `/etc/group`, `/unix`, `/bin/*`, `/dev/*`, `/boot/*` were deletable | `os/kernel/sys/sys4.c`, `os/kernel/sys/main.c` | Inode table resolved at boot; `unlink` refuses them | QEMU: all `EPERM` |
| 5 | `chmod`/`chown` could weaken protected objects | `os/kernel/sys/sys4.c` | `EPERM` for protected inodes | QEMU: `/etc` and `/etc/passwd` `EPERM`, `/tmp` allowed |
| 6 | Hard links could alias protected objects | `os/kernel/sys/sys2.c` | `EPERM` for protected inodes | QEMU: `link("/etc/passwd")` `EPERM` |
| 7 | `kill` could signal `init`, `SSYS` kernel processes, zombies or idle slots | `os/kernel/sys/sys4.c` | `EPERM`, and kernel/init slots skipped | QEMU: PID 1 `EPERM`, zombie `ESRCH` |
| 8 | A process-group `kill(0)` aborted at the first protected member | `os/kernel/sys/sys4.c` | Continue scanning for group signals | Code review; not exercised in QEMU |
| 9 | UMonitor selected a row index that re-sorting could change, so End Proc could signal a different process | `system-monitor/ui/process_view.c`, `system-monitor/core/monitor.c` | Selection stored and re-resolved by PID | Host tests |
| 10 | V7 rename deleted the destination before knowing the move would succeed | `gui/ude/platform_v7.c` | Refuse an existing destination; never copy a directory as a file; remove a partial copy | Build and code review |
| 11 | Free memory undercounted at the first empty `coremap` slot | `os/kernel/reunix/dev_fb.c` | Sum every slot | QEMU: `vmstat` shows real values |
| 12 | Unnamed processes were all labelled `kernel` | `os/kernel/reunix/dev_fb.c` | `swapper`, `init`, `idle`, `ude`, `proc` | QEMU `ps` |
| 13 | Sustained serial output reset the machine (recursive TX interrupts overflowed the kernel stack) | `os/kernel/dev/sr.c` | Drain the output queue synchronously; receive-only UART interrupts | QEMU: `seq 1 300` and `ls /bin` complete |
| 14 | Any user could hard-link another user's file | `os/kernel/sys/sys2.c` | Non-root callers may only link files they own | QEMU: uid 5 linking `/bin/sh` `EPERM`; own file and root allowed |
| 15 | Any user could delete another user's file in a shared directory | `os/kernel/sys/sys4.c` | Sticky-directory semantics: only root, the file owner or the directory owner may unlink in a 1777 directory | QEMU: uid 6 `EPERM` in sticky `/tmp`, owner succeeds, uid 6 succeeds in a non-sticky 777 directory |
| 16 | `mount`/`umount` did not check the caller (relied on device permissions) | `os/kernel/sys/sys3.c` | Require `suser()` in both calls | QEMU: uid 5 gets `EPERM` from both |
| 17 | UDE desktop ran as UID 0 (`root`) | `gui/mw/mw_session.c`, `os/user/v7_syscalls.S` | Open `/dev/fb0`/`/dev/mouse`/`/dev/kbd`, then drop privileges via `v7_setgid(1000)` + `v7_setuid(1000)` to `reunix` | QEMU: `UMonitor` Processes tab & desktop widget show `uid=1000` (`reunix`) |
| 18 | No `/etc/shadow` or salted SHA-256 password verification; no per-user `/home` isolation | `gui/mw/mw_auth.c`, `tools/build-reunix-image.sh` | Salted SHA-256 `$5$<salt>$<hex>` in `/etc/shadow` (`0600`), locked `root` (`!locked`), `/home/reunix` & `/home/guest` (`0700`), per-user `~/.ude.conf` | CTest `mw-auth` (`16/16`+); QEMU reboot persistence of `/home/reunix/.ude.conf` |
| 19 | UMonitor process selection & termination | `system-monitor/core/process.c`, `gui/mw/mw_sysmon.c` | Selection tracked by PID; `umon_process_can_terminate` enforces UID/admin & guards `SSYS`/PID 0/1 | CTest `umonitor-process` (`22/22`); QEMU `Processes` tab |

## Open

| Area | Risk | Status |
|---|---|---|
| Login/session | `mwsession` drops privileges to `reunix` (`uid=1000`) automatically; no interactive graphical login/logout/user-switch greeter yet | Open |
| Supplementary groups | Kernel tracks primary `uid`/`gid` only; no multi-group `setgroups()` list | Open |
| Account CLI parity | Host/V10 `useradd`/`userdel` exist in userland, but interactive V7 `/etc/shadow` rotation tools are not yet wired in the desktop | Open |
| Syscall audit | Only the destructive paths above were reviewed; no complete audit or fuzzing of all V7 calls | Open |
| Kernel memory safety | No sanitizer is possible on this freestanding kernel; V7 segmentation is the isolation boundary | Open |
| Boot integrity | `/unix` and `/boot` are not verified before execution | Open |

## Verification commands

```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

The guest checks are automated:

```sh
tools/build-reunix-image.sh          # builds the kernel, UDE and the image
tests/kernel/run-qemu-security-tests.sh
```

`tests/kernel/security_guard.c` runs inside ReUnix and checks unlink, chmod,
chown, link, kill and setprio protections. The runner installs it into a copy of
the image, boots QEMU with a serial shell, and fails unless
`SECURITY TESTS PASSED` appears in the log. It needs `clang`, `ld.lld` and
`qemu-system-i386`.

## Honest status

Issue #54 is **partially complete**. Kernel destructive-filesystem/process-signal
protections, the unprivileged `reunix` (`uid=1000`) desktop session, `/etc/shadow`
(`0600`) salted SHA-256 verification, `/home/<user>` (`0700`) isolation, and
per-user `~/.ude.conf` persistence are implemented and verified. Interactive
graphical login/logout/user-switching, supplementary groups, complete syscall
fuzzing, memory-safety tooling, and boot integrity remain open.

## Enforcement audit update (issue #54 security acceptance)

Full identity model, enforcement-point table, QEMU acceptance matrix, and the
remaining-holes list are in `docs/SECURITY_ARCHITECTURE.md`.

Additional kernel defects fixed in the same sweep:

| # | Hardening gap | Location | Fix | Evidence |
|---|---|---|---|---|
| 20 | Non-root `mknod()` skipped `namei()` and could reach `maknode()` with a stale parent inode | `os/kernel/sys/sys2.c` | `suser()` required before lookup/creation | QEMU UID 1050 `mknod` -> `EPERM` |
| 21 | Trailing slash resolved files and allowed creating files through `name/` | `os/kernel/sys/nami.c` | Trailing slash requires a directory (`ENOTDIR`) | QEMU `open("/etc/passwd/")`, `creat(".../")` -> `ENOTDIR` |
| 22 | `..` could climb out of a `chroot()` root | `os/kernel/sys/nami.c` | Clamp `..` at `u_rdir`/`rootdir` | QEMU jailed process `../../etc/passwd` blocked |
| 23 | Non-root could open raw block devices (`/dev/hd*`) and bypass file permissions | `os/kernel/sys/fio.c` | `openi()` requires `suser()` for `IFBLK`/`IFMPB` | QEMU UID 1050 open -> `EPERM` |
| 24 | `/dev/mem` and `/dev/kmem` accessible by non-root when node mode allows | `os/kernel/dev/mem.c` | Driver requires `suser()` for minor != 2 | QEMU UID 1050 read/write -> `EPERM` with nodes chmod 0666 |

Verification:

```sh
tests/security/run-qemu-security-acceptance.sh   # PASS kernel-security-acceptance
tests/kernel/run-qemu-security-tests.sh          # PASS kernel-security-guard
ctest --test-dir build --output-on-failure       # 34/34
tools/verify-provenance.sh                        # OK
```

Still open: no authenticated login or shadow-password verifier, the desktop
session starts as root with a cosmetic plaintext login overlay, historical
setuid helper audit, filesystem TOCTOU races, and kernel memory-safety tooling.

## Issue #574: authenticated graphical sessions, kernel groups, audit and boot integrity

The security/authentication gaps from issue #574 were closed on the real V7
IA-32 guest. All guest tests below run on `build-x86/reunix-v10-0.2.1-x86.img`.

| # | Hardening gap | Location | Fix | Evidence |
|---|---|---|---|---|
| 25 | `copyout()` never loaded its byte-count argument before calling `cposu()`, corrupting user copies under some call paths | `os/kernel/conf/mch.S` | Load `0xc(%esp)` into `%ecx` before `cposu()` | Guest suite PASS; `open`/`write`/`read` across the suite |
| 26 | Kernel permission checks used only the primary gid; supplementary groups from `/etc/group` were ignored | `os/kernel/h/user.h`, `os/kernel/sys/fio.c`, `os/kernel/sys/sys_socket.c`, `os/kernel/sys/sysent.c`, `os/kernel/reunix/sys_groups.c` | Appended `u_ngroups`/`u_groups[16]` to `struct user`; `groupmember()` used by `access()` and socket checks; syscalls 76 `setgroups` and 77 `getgroups` | Guest: supplementary group reads a 0640 device node, nonmember gets `EACCES`; `sec_probe groups 1200` via `/etc/group` |
| 27 | IPC objects had no owner/permission model; malformed message sizes could slip through | `os/kernel/reunix/posix_ext.c` | uid/gid ownership and mode checks (`ipc_permitted`, `ipc_owner_or_root`); reject negative `msgsz` and out-of-range bounds | Guest suite creator/other-user IPC cases PASS |
| 28 | Framebuffer, mouse and keyboard devices were world-accessible; mode changes unguarded | `tools/build-reunix-image.sh`, `os/kernel/reunix/dev_fb.c` | Device nodes created `0600`; `REUNIX_FB_IOCTL_SET_MODE` requires `suser()` | Guest: non-root fb mode change denied via driver; image node modes checked by runner |
| 29 | UDE desktop had no authenticated greeter; sessions started as root or were pre-dropped without authentication | `os/user/ude_main.c`, `gui/ude/accounts.c`, `gui/ude/desktop.c`, `gui/ude/platform_v7.c`, `gui/ude/include/ude/ude_session_ipc.h` | Root greeter reads `/etc/shadow`, throttles after 3 failures (5 s), clears fields; forks a child that calls `setgroups`/`setgid`/`setuid` before drawing; lock/unlock re-authenticates through a two-pipe IPC to the root parent; logout returns to greeter; per-user `/home/<user>/.ude.conf` | `tests/security/run-qemu-graphical-session.sh`: PASS; markers prove password drop (`uid=1000/gid=1000`), `/etc/shadow` denied, home writable, lock denied/unlocked, logout, guest uid 1001 |
| 30 | `/unix`, `/boot` and critical `/bin` programs were unverified at boot | `os/kernel/reunix/integrity.c`, `os/kernel/sys/main.c`, `src/reunix_integrity.c`, `tools/build-reunix-image.sh` | Kernel verifies a SHA-256 HMAC manifest (`/etc/integrity`) before init and panics on mismatch; host signer verifies/signs the image | `tests/security/run-qemu-integrity.sh`: clean boot OK (`files=6`), tampered `/bin/login` -> `hash_mismatch`, forged signature -> `bad_signature` (all PASS) |
| 31 | Login CLI did not establish supplementary groups before dropping privilege | `user/commands/login.c`, `os/user/v7_auth.c`, `os/user/v7_auth.h`, `os/user/posix_shim.c` | `login` calls `setgroups()` before `setgid`/`setuid`; userland `v7_setgroups`/`v7_getgroups` and `reunix_group_membership` wrappers added | `tests/auth/run-qemu-auth-acceptance.sh`: PASS including `/bin/sec_probe groups 1200`, and password change survives reboot |
| 32 | No adversarial/fuzz guest coverage for auth, parsers, IPC and names | `tests/security/sec_issue574.c`, `tests/security/sec_probe.c`, `tests/auth/test_auth.c` | Guest security suite plus host hash/group fuzz tests | `tests/security/run-qemu-issue574-acceptance.sh`: PASS with 92 PASS lines; host CTest 44/44 |

### Verification for #574

```sh
cmake -S . -B build && cmake --build build
ctest --test-dir build --output-on-failure          # 44/44 PASS
tests/security/run-qemu-issue574-acceptance.sh      # PASS (92 PASS lines)
tests/auth/run-qemu-auth-acceptance.sh              # PASS auth-acceptance
tests/security/run-qemu-graphical-session.sh        # PASS graphical-session-acceptance
tests/security/run-qemu-integrity.sh                # 3 scenarios + PASS integrity-acceptance
tools/verify-provenance.sh                          # OK
```

The issue #574 guest log is retained at `build-x86/issue574-security-qemu.log`;
the graphical session log is at `build-x86/ude-session-security-qemu.log`.

### Status of the previously open items

| Area | Status after #574 |
|---|---|
| Login/session | **Fixed.** Root-owned graphical greeter and uid-dropped desktop session with lock/unlock re-auth, logout and per-user prefs are verified in QEMU. |
| Supplementary groups | **Fixed.** Kernel `groupmember()` checks and `setgroups`/`getgroups` syscalls verified in QEMU. |
| Boot integrity | **Fixed for the signed manifest set.** Kernel verifies SHA-256 HMAC at boot and fails closed; tamper/forgery tests PASS. |
| Account CLI parity | Still open: interactive V7 shadow rotation tools are not wired into the desktop. |
| Syscall audit | Narrowed: privileged device, group, IPC and parser paths audited; exhaustive syscall fuzzing remains open. |
| Kernel memory safety | Still open: freestanding V7 kernel has no sanitizer; segmentation is the isolation boundary. |

**Trust boundary note:** the boot-integrity root of trust is the HMAC-SHA-256
key compiled into the kernel plus the read-only distribution media that holds
the manifest; a party able to rebuild or replace the kernel already controls the
machine.

## Campaign 2026-12-28 — security and authentication residuals

The remaining #54/#574 gaps were revisited. The table below records every
fix, the test evidence, and the items deliberately left open with a written
justification (no critical or high issue is left unrecorded).

### 1. Boot integrity — caller-visible measurement and trust root

- The kernel now prints `REUNIX_INTEGRITY_DIGEST <64 hex>` after a successful
  manifest verification. The digest is the SHA-256 over the signed manifest
  lines (the same bytes covered by the HMAC signature).
- The host signer (`build/reunix-integrity`) emits the identical line on
  stderr; `tools/build-reunix-image.sh` stores it beside the image in
  `build-x86/integrity-digest.txt`, so a caller can compare the boot log
  against the published digest even if the manifest or binaries were replaced.
  The QEMU acceptance test now fails unless the clean boot prints the exact
  published digest and the tampered images fail closed.
- Manifest coverage: `/unix`, `/boot`, `/bin/login`, `/bin/passwd`, `/bin/getty`,
  `/bin/logout` (`files=6`). These are the files on the root filesystem that
  run before or as part of authentication.

**Justification of the trust root for this target.** This is a 32-bit x86
Research Unix V7 target with no TPM, no secure boot and no hardware root of
trust. The kernel binary that runs the verifier is loaded from the distribution
media; anyone who can replace the kernel controls the machine. Therefore the
only honest software root is the booted kernel plus the boot media, and the
HMAC key compiled into the kernel is a tamper-detection key, not a secret from
someone who can rewrite the image. What the scheme does provide, and what the
new digest makes externally checkable, is detection of post-build tampering of
the kernel, boot loader and setuid/login binaries relative to the kernel, plus
a caller-verifiable boot measurement that ties the running image to a specific
release digest. A future hardware-anchored or asymmetric-signature scheme
(e.g. a release key held outside the image) would be the next step; it is not
possible to make the current image forge-proof against an attacker who can
write both the kernel and the manifest without an out-of-band secret.

### 2. Password rotation and login lockout parity

`/etc/shadow` now carries the standard aging fields plus two ReUnix lockout
fields (`fail_count`, `lock_until`); older 2-field entries remain valid and
default to no aging/no lockout.

| Area | Implementation | Evidence |
|---|---|---|
| Lockout | After 5 consecutive failed logins for an existing account, `login(1)` records `lock_until = now + 300s` in the shadow entry; further attempts print `login: account locked, try again in N seconds` and are refused; successful login clears the state; the lock expires automatically after the window; unknown user names never create shadow entries | Host `reunix-auth` (`lockout` cases); guest `auth_parity` in `run-qemu-issue574-acceptance.sh` |
| Password aging | Shadow `last_change`/`min`/`max` days: `login(1)` forces a new password (prompt + retype + update) when `max` is reached; non-root `passwd(1)` refuses changes inside `min` days | Host + guest `auth_parity` |
| Rotation tools | `passwd -u name` (unlock attempts), `passwd -e name` (expire), `passwd -m days` / `-M days name` (root only); a password change records the change day and resets failures | Host tests; QEMU auth acceptance (unchanged password-change flow still PASS) |
| Defaults | New entries keep `min=0 max=99999` (no expiry); image accounts keep their documented bring-up passwords | Existing `run-qemu-auth-acceptance.sh` flow |

### 3. Privileged syscall audit (syscalls 0–77)

All entries in `os/kernel/sys/sysent.c` were reviewed; privileged operations
require `suser()` unless noted, and user pointers go through
`copyin`/`copyout`/`fubyte` (64 MiB user-window bounds).

| Syscalls | Privilege / validation | Status |
|---|---|---|
| `mknod`, `mount`, `umount`, `stime`, `acct`, `sysphys`, `syslock`, `chroot` | `suser()` required | Verified non-root `EPERM` (QEMU `issue574` + `security-acceptance`) |
| `setuid`, `setgid` | caller real id or root; new range check rejects negative or > 32767 values so 16-bit kernel credentials cannot wrap | Fixed this sweep; tested |
| `setgroups`, `getgroups` | `setgroups` root-only; range check now rejects gids > 32767 (previously truncated into the 16-bit supplementary array) | Fixed this sweep; tested |
| `chmod`, `chown`, `utime` | owner or root (`chown` root only); protected inodes refused | Existing tests |
| `link`, `unlink` | owner/root link rule, protected inodes, sticky dirs, `.`/`..` and root protection | Existing tests |
| `kill`, `setprio` | matching uid or root, PID 0/1/`SSYS`/zombie refused | Existing tests |
| `ptrace` | only a stopped direct child (`p_ppid` check); tracing suppresses setuid/setgid on exec (`STRC`) | Reviewed, no privilege escalation found |
| `profil` | **fixed**: profile buffer base/size must lie inside the 64 MiB user window when scaling is enabled; `addupc` writes directly in kernel mode so an unchecked base could increment kernel memory | Fixed this sweep; guest test rejects kernel base and accepts a valid user buffer |
| `mmap`, `munmap`, `mprotect` | page-count cap, alignment, prot mask, overlap checks; page-table bounds | Existing fuzz tests |
| `futex` | non-null aligned user address mapped in the current process (`physaddr` != 0); ops validated | Reviewed |
| `ioctl` | char-device dispatch; per-driver validation (table below) | Reviewed + new ioctl tests |
| `socketcall` | fd/size/family checks; AF_UNIX owner permission checks; fuzzed | Existing fuzz suite |
| `ipccall` | owner/mode permission checks for msg/sem/shm; bounds on sizes; fuzzed | Existing tests |
| `w5sys` | read-only device inventory; power requires `suser()`; rlimits are per-process; `GETPROCS` counts only the caller's uid | Reviewed |
| `rtcall` | `clock_settime` requires root (and rejects non-REALTIME clocks); timers are owned by the creating pid (`rt_find`) | Reviewed + non-root `EPERM` test |
| `symlink`, `readlink`, `lstat` | symlink target/length bounded (512), depth capped at 8 (`ELOOP`), absolute targets resolve from the process root; `..` is clamped at the chroot root. Added tests prove symlinks cannot escape a chroot and that in-jail absolute symlinks resolve | Fixed/verified this sweep |
| `execve`, `fork`, `read`, `write`, `open`, `stat`, ... | existing permission, pointer and ELF-bound checks; fuzz suite | Existing tests |

### 4. Device ioctl audit

| Device | Node mode | Handlers and checks | Result |
|---|---|---|---|
| `/dev/fb0` (8) | `0600` root | `GET_INFO`, `GET_MODES`, `GET_MEM_INFO`, `GET_TIME_INFO`, `WAIT_TICK`, `GET_CPU_STAT`, `GET_PROCS`, `GET_MOUNTS` use `copyout`; `SET_MODE` requires `suser()`; `BLIT_RECT` validates dimensions, stride and pointer before clipped copy; unknown -> `ENOTTY` | Root-only node; bad-pointer ioctls return `EFAULT`, zero-dimension blit `EINVAL` (QEMU) |
| `/dev/mouse` (9), `/dev/kbd` (10) | `0600` root | open checks minor; reads bounded by queue capacity; no ioctl handler | Root-only node |
| `/dev/console` (0), `/dev/sr0` (3) | console/standalone tty | `ttioccomm`: GET/SET params via `copyin`/`copyout`, line discipline index bounds, posted baud index bounds; unknown -> `ENOTTY` | Reviewed |
| `/dev/ptym*`, `/dev/ptys*` (11) | `0666` | index/minor validated; `TIOCGWINSZ`/`TIOCSWINSZ` use `copyin`/`copyout`; unknown -> `ENOTTY` | Bad pointer `EFAULT`, unknown `ENOTTY` (QEMU) |
| `/dev/pcaudio` (12) | `0666` | frequency range validated before programming the PIT; state copyout | Reviewed |
| `/dev/lp` (13) | `0666` | status copyout; unknown -> `EINVAL` | Reviewed |
| `/dev/mem`, `/dev/kmem` (1) | any | `suser()` in the driver regardless of node mode; offsets validated by `mmvaloff` | Existing QEMU tests |
| raw block `/dev/hd*` | any | `openi()` requires `suser()` for `IFBLK`/`IFMPB` | Existing QEMU tests |

### 5. Deeper adversarial coverage added

- `tests/security/sec_issue574.c`: non-root privileged syscall matrix (`chroot`,
  `mount`, `umount`, `stime`, `mknod`, `sysphys`, `syslock`, `clock_settime`,
  `w5sys` power off/reset), symlink-mediated attack on a protected inode
  (`link`/`chmod`/`chown` via a symlink to `/etc/passwd`), chroot escape via
  absolute and relative symlinks, `profil` kernel-address rejection, credential
  range checks, and pty/framebuffer ioctl argument validation.
- `tests/auth/auth_parity.c`: guest-side lockout and aging parity suite on the
  real `/etc/shadow`.
- `tests/auth/test_auth.c`: host-side lockout expiry, failure reset, aging
  minimum/maximum, expiry and unknown-account non-creation cases.

### 6. Open items with justification

| Area | Severity | Status / reason |
|---|---|---|
| Global symlink path buffer in `namei.c` (`symlink_pathbuf`, `symlink_ptr`) | Medium | The kernel is non-preemptive except while sleeping in `bread()`; two processes resolving symlinks concurrently could interleave the shared 512-byte buffer. Fix requires moving the buffer into the per-process `u` area (struct layout is referenced by fixed assembly offsets), so it is recorded here rather than risking an ABI break in this sweep. |
| Historical V7 filesystem TOCTOU (`namei` -> operation not locked) | Low/Medium | Inherent to the V7 ABI (no rename syscall); documented in the security architecture. |
| Kernel memory-safety tooling | Medium | No sanitizer exists for the freestanding 32-bit kernel; validation relies on `copyin`/`copyout` bounds, the syscall fuzz suite and the new range checks. |
| Boot media / kernel replacement | High if attacker has disk write | Trusted by design; see trust-root justification in section 1. |
| Resource exhaustion (fork bombs, disk filling, CPU hogs) | Low | Out of scope for this workstream; rlimits exist for nofile/nproc/fsize. |
| Historical setuid helper audit | Medium | `/bin/passwd` is the C11 ReUnix binary; historical `/bin/su`, `/bin/mkdir`/`rmdir` remain unaudited legacy binaries. |
| `ptrace` of same-uid children | Low | The stopped-child restriction and setuid suppression keep the debugger within its own privilege domain (historical V7 semantics). |
| `login` lockout is per-account (local DoS via failed attempts) | Low | Bounded to 300 seconds and clearable by root with `passwd -u`; chosen to stop online guessing on the single console. |

### 7. Verification for this sweep

```sh
cmake -S . -B build && cmake --build build
ctest --test-dir build --output-on-failure                  # 49/49 PASS
tools/verify-provenance.sh                                  # OK
tests/security/run-qemu-integrity.sh                        # clean digest + tamper + forged signature PASS
tests/security/run-qemu-issue574-acceptance.sh              # guest security suite + auth parity PASS
tests/auth/run-qemu-auth-acceptance.sh                      # login/passwd/logout/reboot PASS
```

The earlier statements that "V7 has no symlink ABI" are superseded: ReUnix
provides POSIX `symlink`/`readlink`/`lstat` as extension syscalls 69/71/72, and
their resolution, chroot clamping and loop limits are now covered by the guest
suite.
