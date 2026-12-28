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
