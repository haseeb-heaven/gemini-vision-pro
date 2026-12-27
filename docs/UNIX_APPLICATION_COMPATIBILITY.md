# UNIX Application Compatibility

Assessment date: 2026-12-25/26. Scope: what real software builds and runs
unmodified, with compatibility patches, or fails on the ReUnix V7 IA-32 guest
at commit `0cba1c3` (image SHA-256
`fe1094acd5fdfa74bfe1fee38bdab9417f9a1a9fa4fbff153b890630d82e0ece`).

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
| POSIX C program using process/file/memory/socket subset | Project C11 probes in `tests/conformance/cases/` | Yes | Yes — fork/exec/wait, file I/O, stat, mmap/mprotect, pipes, AF_UNIX, loopback TCP/UDP, mutex/cond/TLS | 85 PASS tests in `results.json` |
| Program using POSIX signal API (`sigaction`, `sigprocmask`, `raise`) | Project probe | **No** — not declared in sysroot | Not run | `process.signal_api` UNSUPPORTED |
| Program using `pthread_create`/`pthread_join`/rwlock | Project probe | **No** — no `pthread_t`/`pthread_rwlock_t` | Not run | `threads.pthread_create`, `threads.rwlock` UNSUPPORTED |
| Program using termios / job control / `posix_openpt` | Project probes | **No** — `<termios.h>` absent | Not run | `terminal.*` UNSUPPORTED |
| Program using SysV IPC (`<sys/ipc.h>`, shmget/msgget/semget) | Project probes | **No** — no SysV IPC headers | Not run | `memory.sysv_shm`, `ipc.sysv_ipc` UNSUPPORTED |
| Program using DNS/address lookup (`getaddrinfo`) | Project probe | **No** — `<netdb.h>` absent | Not run | `networking.getaddrinfo` UNSUPPORTED |
| Program using `select()` | Project probe | **No** — `<sys/select.h>` absent | Not run | `ipc.select_compat` UNSUPPORTED |
| Program using wide characters (`<wchar.h>`, `wcslen`) | Project probe | **No** — header absent | Not run | `sus.wide_char` UNSUPPORTED |
| Program using POSIX realtime clock (`clock_gettime`) | Project probe | **No** — symbol not declared | Not run | `sus.realtime` UNSUPPORTED |
| Program using POSIX `setenv`/`unsetenv`, `symlink`, `mkfifo`, `getcwd`, `rmdir`, `link`, fcntl locks | Project probes | **No** — not declared | Not run | corresponding UNSUPPORTED results |
| Full upstream MATE desktop | Upstream MATE (SysV track) | **No** on UnixWare 1.0 | Not running | `C_DESKTOP_EVALUATION.md`, `docs/evidence/sysv-cde-eval/` |
| KDE 1.1.2 and Xfce 3.8 desktop sessions | Upstream third-party, SysV track | Built with compatibility work | Run on the UnixWare 1.0 (SVR4.2) track | `SYSV_KDE_TRACK.md`, release assets v0.1.1-kde112 / v0.1.2-sysv-desktop |

## 2. Functional defects in utilities

| Utility | Issue in guest |
| --- | --- |
| `grep -E` | Extended regular expressions rejected (`utilities.grep_extended` FAIL); V7 `grep` and ReUnix `/usr/bin/grep` do not accept `-E` |
| `od` | Returns an error status for valid input (`utilities.od` FAIL) |
| `getconf`, `locale`, `mkfifo`, `env` | Not present in the image (`UNSUPPORTED`); POSIX mandates them |
| Shell /bin/sh | POSIX expansions and functions absent (11 shell probes FAIL — see `POSIX_CONFORMANCE_MATRIX.md`) |

## 3. Interpretation

- **What works today:** original V7 software and development tools (cc, make,
  ar, ed, sh, text utilities) from the historical image; C11 programs that use
  only the implemented subset (process, basic files, mmap, pipes, AF_UNIX and
  loopback AF_INET sockets, poll, mutex/cond/TLS, dynamic loading).
- **What does not build/run:** any unmodified modern C/POSIX application that
  needs the POSIX signals API, POSIX threads, termios/job control, SysV IPC,
  `select`, DNS resolution, wide characters, realtime clocks, getcwd/rmdir,
  symlinks, FIFOs, fcntl locks or `setenv`. These are common requirements in
  upstream applications.
- **Not yet done:** a curated upstream application corpus (for example
  sbase/coreutils-style programs, small network tools, X11/GTK clients on the
  V7 track) has not been compiled and executed yet. The present result is an
  honest baseline, not a claim of broad application compatibility. The
  comparison is also target-specific: the SysV track runs genuine AT&T SVR4.2
  userland where KDE 1.1.2 and Xfce 3.8 were already verified.
