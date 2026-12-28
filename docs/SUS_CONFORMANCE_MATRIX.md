# Single UNIX Specification Conformance Matrix

Assessment date: 2026-12-27. Target: ReUnix Original (Research Unix V7/V10)
IA-32 guest built from `develop` `0affae33` plus the realtime/i18n changes
(same run as `POSIX_CONFORMANCE_MATRIX.md`, image SHA-256
`1cdd5db5d932f2c5a8be35e40a7957551b39c5cf88023e42cb7ade304b427b35`).

**Applicable baseline:** Single UNIX Specification Version 4 / POSIX.1-2017,
Base Specifications Issue 7 — the only specification currently backing a
certifiable UNIX mark (UNIX V7). SUSv5 / POSIX.1-2024 / ISO/IEC/IEEE 9945:2026
is published but has no approved UNIX certification mode yet
(see `CERTIFICATION_TARGET.md`).

Statuses below use only measured results: **PASS** (executed probe passed),
**FAIL** (executed probe failed), **UNSUPPORTED** (interface absent from target
sysroot or not present in the image), **NOT TESTED** (not exercised by this
run; never counted as passing). A function name existing is not treated as
conformance.

**Verdict: ReUnix is not SUS conformant and is not UNIX certified.** The
project-authored 131-probe suite now passes 120 and fails 11; all 11 failures
are the preserved Research Unix V7 `/bin/sh` lacking POSIX shell syntax. The
suite is still a subset of SUSv4 and no authorized test campaign has run.

## 1. Mandatory requirement areas (UNIX V7 product standard)

| Area | SUSv4 requirement (summary) | Evidence from the ReUnix run | Status |
| --- | --- | --- | --- |
| Internationalised System Calls and Libraries Extended V4 (VSX4/VSX5) | Full POSIX.1-2017 system interface set incl. signals, job control, terminal control, SysV IPC, realtime, threads option as applicable | 131-probe subset: 120 PASS / 11 FAIL / 0 UNSUPPORTED. Every probed system-interface area passes (process signals and groups, filesystem incl. links/FIFOs/locks, memory, SysV IPC, sockets, select/poll, termios/PTY/job control, pthreads, realtime clock, wide characters, XSI headers). Only a subset of mandatory interfaces and semantics was probed; the 11 FAIL are confined to the preserved V7 `/bin/sh` | **Not demonstrated** (no authorized test campaign) |
| Commands and Utilities V5 (VSC5) | POSIX shell and mandated utilities, options and exit codes | Shell probes: 17 PASS / 11 FAIL (all preserved V7 `/bin/sh` syntax: `$(...)`, `$((...))`, `${var:-…}`, `${#var}`, `#`/`%` expansions, functions, `set --`, `command -v`, `set -C`, pipeline status); utilities: 38 PASS / 0 FAIL / 0 UNSUPPORTED (incl. `grep -E`, `od`, `getconf`, `locale`, `mkfifo`, `env`) | **Not conformant** (POSIX shell gap) |
| C Language V2 | Validated ISO C compiler and C library behaviour on the target | Target build uses clang for cross-compilation; the guest image has original V7 `/bin/cc` (K&R C) and no validated ISO C compiler/test report; libc is a minimal freestanding subset (C99 stdint/snprintf probes pass, but no full headers). Verified in guest: K&R compiles, ISO `const` rejected, `<stdint.h>` missing (see `C_COMPILER_ON_TARGET.md` and `evidence/posix-conformance/compiler-probe.txt`) | **Not demonstrated** |
| Internationalised Terminal Interfaces V2 | termios, PTY management, job control, terminal databases | PTY device nodes, `termios`, `posix_openpt`, and `tcsetpgrp`/`tcgetpgrp` probes all PASS over the V7 tty/PTY driver; no terminal database (terminfo/termcap) validation | **Not demonstrated** |

## 2. Additional / conditional areas

| SUS area | ReUnix measured state |
| --- | --- |
| XSI extensions | `xsi_headers` PASS (`<sys/ipc.h>` etc.); `getconf` utility PASS. Not a full XSI audit |
| Required C interfaces and headers | Probed POSIX headers are present in `os/user/sysroot/include` and all 131 probes compile: `unistd.h`, `fcntl.h`, `signal.h`, `termios.h`, `sys/stat.h`, `sys/mman.h`, `sys/socket.h`, `sys/select.h`, `sys/ipc.h`, `sys/msg.h`, `sys/sem.h`, `sys/shm.h`, `netdb.h`, `wchar.h`, `poll.h`, `pthread.h`, `dirent.h`, `time.h`, `locale.h`, `limits.h`, `sys/resource.h`, `ulimit.h`. The full SUS-required header/constant set has not been validated |
| System interfaces | Probed interfaces all PASS: fork/exec/wait, env mutation, process groups/sessions, sigaction/raise/sigprocmask, file I/O, stat/fstat, chmod, opendir/readdir, dup2, `/./` and `/../` paths, link/symlink/readlink/lstat, mkfifo, fcntl locks, getcwd/rmdir, mmap/munmap/mprotect, malloc, shm/msg/sem IPC, pipes, AF_UNIX sockets, AF_INET loopback sockets, poll and select, getaddrinfo, termios, posix_openpt, job control, pthread_create/join/mutex/cond/rwlock/TLS/preemption, clock_gettime, wide-character helpers, dlopen |
| Shell and utilities | Utilities 38/38 PASS. POSIX shell conformance not achieved: the preserved V7 `/bin/sh` fails 11 syntax/semantics probes (deliberate authentic V7 behaviour; see `POSIX_CONFORMANCE_MATRIX.md` section 3.7) |
| Networking interfaces | Loopback AF_INET TCP and UDP, AF_UNIX socket/bind/accept/socketpair, and `getaddrinfo` PASS. No external networking or full TCP/IP protocol stack in this image run (`-nic none`) |
| Terminal interfaces | PTY devices and POSIX terminal interfaces (termios, posix_openpt, job control) PASS; terminal database not tested |
| Thread interfaces | User-space pthread_t/pthread_create/pthread_join, mutex, condvar, rwlock, TLS, and timer-tick preemption PASS on the V7 kernel |
| Realtime interfaces | `clock_gettime`, `clock_getres`, `nanosleep`, `clock_nanosleep` and POSIX timers (`timer_create/settime/gettime/delete/getoverrun`, SIGEV_SIGNAL, SIGEV_NONE) PASS with 60 Hz tick resolution; `clock_settime` only for root; realtime queued-signal/SA_SIGINFO delivery not implemented |
| Dynamic linking and loading | `dlopen`/`dlsym`/`dlclose` work in the guest (PASS); a single local shared object test, not full SUS dynamic-linking semantics |
| Internationalisation and localisation | Real C/POSIX locale data records back `setlocale`, `localeconv`, `nl_langinfo` (all standard items), locale-driven ctype/case mapping and `strftime` (PASS); iconv UTF-8/ASCII/Latin-1/UTF-16LE/BE PASS incl. EILSEQ/EINVAL; wide-character helpers PASS. Locale databases beyond C/POSIX (e.g. `en_US.UTF-8`) are not provided |
| Required headers and constants | Probed headers present; `getconf` works; full mandatory header/constant set not audited |
| Required application behaviour | Not established: only the 131-probe subset was exercised (error semantics, EINTR, FD flags, signal edge cases, etc. remain only partially probed) |

## 3. Status summary

| Question | Answer |
| --- | --- |
| Tested with an authorized SUS test suite? | No |
| Mandatory areas demonstrated conformant? | 0 of 4 product-standard areas |
| Partial capabilities present? | Process/file/memory/IPC/socket/terminal/thread subset, dynamic loading, realtime clocks and POSIX timers, C/POSIX locale data + iconv, wide-character helpers, 38 utilities; POSIX shell syntax absent from the preserved V7 shell |
| Certified? | **No** — not certified UNIX, not certified POSIX |

The detailed requirement-by-requirement gap plan is in
`UNIX_CERTIFICATION_ROADMAP.md`. The project's C probes are an engineering
measurement, not a substitute for VSX-PCTS2016/VSC-PCTS2016 or the Northwood
suites.
