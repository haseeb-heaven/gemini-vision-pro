# UNIX Application Compatibility

Assessment date: 2026-12-27; userland re-verified 2026-12-28 against
`develop` 67217fb9. Scope: what real software builds and runs
unmodified, with compatibility patches, or fails on the ReUnix Original
(Research Unix V7/V10) IA-32 guest at commit `c37d8e8b` (`develop` `7c86e5f1`
plus conformance fixes; image SHA-256
`40b9c85162e553d46cb745b38f90bb554037b716e8a03f155dbad9912c6e7921`).
The 2026-12-28 re-verification rebuilt the ReUnix Original image from develop,
ran the userland and application integration tests, and fixed the utility
defects listed in section 2a.

Method: probes were cross-compiled with the in-repo sysroot compiler
(`build-x86/sysroot/bin/i386-trueunix-cc`, clang targeting
`i386-unknown-none-elf`) and run inside the QEMU guest, or executed as guest
shell commands for utilities and original binaries. Raw evidence is in
`docs/evidence/posix-conformance/`.

## 1. Build/run results

| Application / program class | Source | Builds without modification? | Runs in guest? | Evidence |
| --- | --- | --- | --- | --- |
| In-tree C11 word-count app (`applications.conf_wc`) | ReUnix test, uses open/read/isspace/rename | Yes | Yes — word count 5, rename works | `applications.conf_wc` PASS |
| Dynamic-loading client (`sus.dlopen`) | C11 program using dlopen/dlsym | Yes | Yes — loads `/usr/lib/libutest.so`, calls `utest_add(17,25)=42` | `sus.dlopen` PASS |
| Original V7 Bourne shell and utilities in image | Preserved Research Unix V7 binaries | N/A (prebuilt in image) | Yes — sh, ed, sort, grep, sed, awk, cc, make, ar, csh all functional | `historical.*` 10/10 PASS |
| POSIX C program using process/file/memory/socket subset | Project C11 probes in `tests/conformance/cases/` | Yes | Yes — all 117 non-shell probes pass | 117 PASS tests in `results.json` |
| Program using POSIX signal API (`sigaction`, `sigprocmask`, `raise`) | Project probe | Yes | Yes | `process.signal_api` PASS |
| Program using `pthread_create`/`pthread_join`/rwlock | Project probe | Yes | Yes — user-space pthreads with preemption | `threads.pthread_create`, `threads.rwlock`, `threads.pthread_preempt` PASS |
| Program using termios / job control / `posix_openpt` | Project probes | Yes | Yes | `terminal.*` 4/4 PASS |
| Program using SysV IPC (`<sys/ipc.h>`, shmget/msgget/semget) | Project probes | Yes | Yes | `memory.sysv_shm`, `ipc.sysv_ipc` PASS |
| Program using DNS/address lookup (`getaddrinfo`) | Project probe | Yes | Yes | `networking.getaddrinfo` PASS |
| Program using `select()` | Project probe | Yes | Yes | `ipc.select_compat` PASS |
| Program using wide characters (`<wchar.h>`, `wcslen`) | Project probe | Yes | Yes | `sus.wide_char` PASS |
| Program using POSIX realtime clock (`clock_gettime`) | Project probe | Yes | Yes | `sus.realtime` PASS |
| Program using POSIX `setenv`/`unsetenv`, `symlink`, `mkfifo`, `getcwd`, `rmdir`, `link`, fcntl locks | Project probes | Yes | Yes | corresponding probes PASS |
| POSIX shell script using `$(...)`, `$((...))`, `${var:-word}`, `${#var}`, `${var#pat}`, `${var%pat}`, functions, `command -v`, `set -C`, or POSIX pipeline status | Preserved V7 `/bin/sh` | N/A | **No** — authentic V7 shell lacks these POSIX features | 11 `shell.*` FAIL (see `POSIX_CONFORMANCE_MATRIX.md` section 3.7) |
| Full upstream MATE desktop | Upstream MATE (SysV track) | **No** on UnixWare 1.0 | Not running | `C_DESKTOP_EVALUATION.md`, `docs/evidence/sysv-cde-eval/` |
| KDE 1.1.2 and Xfce 3.8 desktop sessions | Upstream third-party, SysV track | Built with compatibility work | Run on the UnixWare 1.0 (SVR4.2) track | `SYSV_KDE_TRACK.md`, release assets v0.1.1-kde112 / v0.1.2-sysv-desktop |

## 2. Utility and shell status

| Item | Status in guest |
| --- | --- |
| `grep -E` | PASS — ReUnix clean-room C11 `grep` accepts extended regular expressions |
| `od` | PASS — ReUnix clean-room C11 `od` handles valid input |
| `getconf`, `locale`, `mkfifo`, `env` | PASS — present in the image |
| POSIX shell /bin/sh | The preserved V7 Bourne shell passes 17/28 shell probes and fails 11 POSIX-only syntax probes (deliberate V7 behaviour — see `POSIX_CONFORMANCE_MATRIX.md`) |
| `grep` regex features | PASS — empty pattern, ERE `{m,n}` and BRE `\{m,n\}` repetition, POSIX `[[:class:]]`, `-x`, `-w` (2026-12-28) |
| `printf` formatting | PASS — `%d %s %c %o %x %X`, widths, precision and `%f %e %g` are formatted by the utility itself because the freestanding V7 libc has no precision or float conversions (2026-12-28) |
| `seq`, `tail` edge cases | PASS — two-operand `seq FIRST LAST` uses increment 1 and prints nothing when `FIRST > LAST`; `tail` keeps lines longer than its 32 KiB ring buffer (2026-12-28) |

## 2a. Application integration evidence (2026-12-28)

- `tests/apps/test_userland_apps.sh` (CTest `apps-userland-integration`) runs
  the host-built clean-room commands as applications: regex filtering of a log,
  multi-stage `grep | cut | sort | uniq -c | sort -rn | head | expand` pipeline,
  `xargs` driving `printf`, float and precision formatting, and long-line
  `tail`. It passes.
- `tests/apps/run-qemu-apps-test.sh` (suite `apps-qemu`) boots the ReUnix
  Original image, repeats the utility checks in the preserved V7 shell, builds
  a C word-count application on target with `cc` and `make`, runs it in the
  log-analysis pipeline, and confirms the UDE binary and its compiled-in
  application labels (`Terminal`, `Calculator`, `System Monitor`) are present.
  The result of each run is recorded in the CTest/suite report; a suite is only
  counted as PASS when the guest emits every marker. The recorded guest
  transcript is in `docs/evidence/userland/apps-qemu.txt`.
- `tests/e2e/run-e2e-v10.sh` provides the full desktop launch evidence:
  Terminal, Files, Editor, Calculator and System Monitor windows are opened
  from the UDE dock/menu and exercised (`docs/evidence/e2e/v10.checks.tsv`).
  Re-running that harness on 2026-12-28 reached `REUNIX_GREETER_READY` but not
  `REUNIX_UDE_READY`: after the authenticated greeter landed in #574, the
  harness still waits for `REUNIX_UDE_READY` before sending the sign-in input.
  That harness step needs to be updated (owned by the e2e/security work) before
  the desktop e2e can pass on the current image.

## 3. Interpretation

- **What works today:** original V7 software and development tools (cc, make,
  ar, ed, sh, text utilities) from the historical image; C11 programs using the
  implemented POSIX subset (process, signals, files, links, FIFOs, locks, mmap,
  pipes, AF_UNIX and loopback AF_INET sockets, poll/select, SysV IPC, termios,
  PTY, job control, pthreads, realtime clock, wide characters, dynamic
  loading) now compile and run against the sysroot (0 UNSUPPORTED probes).
- **What does not run:** POSIX shell scripts relying on syntax missing from the
  preserved V7 `/bin/sh`, full locale/iconv databases, and applications that
  need features the kernel stack deliberately omits (IPv4 fragmentation and
  reassembly, TCP congestion control, out-of-order reassembly; see
  `NETWORKING.md`). External networking over the emulated NE2000 NIC, DNS and
  DHCP is implemented and covered by the `networking-*` QEMU suites, so the
  earlier loopback-only limitation no longer applies. The broader upstream
  application corpus is still not compiled and executed; the present result is
  an honest engineering measurement of the probe suite, not a claim of broad
  application compatibility. The SysV track separately runs genuine AT&T
  SVR4.2 userland where KDE 1.1.2 and Xfce 3.8 were already verified.
