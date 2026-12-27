# POSIX Conformance Matrix

Assessment date: 2026-12-27. Target: **ReUnix Original (Research Unix
V7/V10) IA-32 guest image** `build-x86/reunix-v10-0.2.1-x86.img` (SHA-256
`1cdd5db5d932f2c5a8be35e40a7957551b39c5cf88023e42cb7ade304b427b35`), built
from `develop` `0affae33` plus the realtime/i18n changes on this branch,
executed inside QEMU (`qemu-system-i386` 11.2.0, 1024 MiB, headless serial,
`-nic none`). No host mocks were used:
every C probe was cross-compiled for IA-32 with the ReUnix sysroot and
executed inside the actual ReUnix guest.

- Baseline standard for this audit: **POSIX.1-2017 (Base Specifications Issue 7)**.
- Method: `tests/conformance/runner/run-conformance.sh` builds each probe
  independently, injects it into a copy of the bootable image, boots the guest,
  and records exit status and output. A probe that does not compile against the
  target sysroot (missing header, type or function) is classified
  **UNSUPPORTED**; a compiled probe returning nonzero is **FAIL**; only exit 0
  is **PASS**. Nothing untested is counted as passing.
- Evidence:
  - [results.json](evidence/posix-conformance/results.json)
  - [results.md](evidence/posix-conformance/results.md)
  - [results.html](evidence/posix-conformance/results.html)
  - [journal.log](evidence/posix-conformance/journal.log) (guest serial journal)
  - [build.log](evidence/posix-conformance/build.log) (compiler output per probe)
  - [meta.json](evidence/posix-conformance/meta.json) (image SHA-256 and commit)
- Reproduce: `tests/conformance/runner/run-conformance.sh --no-build`

These are project-authored C11 probes, not The Open Group's VSX-PCTS2016 /
VSC-PCTS2016. They do not establish POSIX certification.

## 1. Summary

| Metric | Value |
| --- | ---: |
| Total probe results | 131 |
| PASS | 120 |
| FAIL | 11 |
| UNSUPPORTED (did not compile against target sysroot) | 0 |
| NOT_RUN | 0 |
| Pass rate over all 131 probes | 91.60% |
| Pass rate over executed probes (PASS + FAIL = 131) | 91.60% |

`UNSUPPORTED` is never counted as a pass. All 11 remaining failures are the
`shell.*` probes running the **preserved Research Unix V7 `/bin/sh`** (the
original Bourne shell). They are authentic V7 shell behaviours, not defects in
ReUnix-authored code; see section 3.7 and section 9.6 for the per-probe
classification. No probe in the suite now fails because of ReUnix C11 code.

## 2. Results by category

| Category | PASS | FAIL | UNSUPPORTED | NOT_RUN |
| --- | ---: | ---: | ---: | ---: |
| process | 8 | 0 | 0 | 0 |
| filesystem | 11 | 0 | 0 | 0 |
| memory | 5 | 0 | 0 | 0 |
| threads | 6 | 0 | 0 | 0 |
| ipc | 6 | 0 | 0 | 0 |
| networking | 4 | 0 | 0 | 0 |
| terminal | 4 | 0 | 0 | 0 |
| shell (preserved V7 `/bin/sh`) | 17 | 11 | 0 | 0 |
| utilities | 38 | 0 | 0 | 0 |
| sus (selected interface areas) | 9 | 0 | 0 | 0 |
| xsi | 1 | 0 | 0 | 0 |
| historical | 10 | 0 | 0 | 0 |
| applications | 1 | 0 | 0 | 0 |

## 3. Detailed results

### 3.1 Process and execution

| Probe | What it checks | Result |
| --- | --- | --- |
| `process.fork_wait` | fork, getpid, waitpid exit status 42, second wait returns ECHILD, wait(7) | PASS |
| `process.fd_inherit` | Child writes through a file descriptor inherited across fork | PASS |
| `process.execve` | execve `/bin/sh -c 'exit 7'` produces exit status 7 | PASS |
| `process.env_getenv` | getenv(PATH), absent variable NULL, envp passed to execve | PASS |
| `process.env_mutation` | setenv / unsetenv | PASS |
| `process.kill_signal` | kill(SIGTERM) default termination and ESRCH for invalid pid | PASS |
| `process.pgroups_sessions` | getpgrp / setpgid / setsid | PASS — kernel process groups and sessions, via POSIX extensions |
| `process.signal_api` | sigaction, raise, sigprocmask, sigset_t | PASS |

**Not measured here:** full signal delivery corner cases, FD_CLOEXEC,
realtime signal queueing, overrun notification delivery.

### 3.2 Filesystem

| Probe | What it checks | Result |
| --- | --- | --- |
| `filesystem.file_io` | open O_CREAT/RDWR, read/write, lseek, ENOENT, O_EXCL EEXIST, O_APPEND, unlink | PASS |
| `filesystem.stat_fstat` | stat/fstat type, size 12, inode match, uid, EBADF | PASS |
| `filesystem.chmod_stat` | chmod 0755/0644 reflected in stat, access | PASS |
| `filesystem.dir_ops` | mkdir, chdir, opendir("."), readdir finds file | PASS |
| `filesystem.dup2` | dup2 to fd 9 and write through duplicate | PASS |
| `filesystem.path_semantics` | paths containing `/./` and `/../`, relative paths, ENOENT | PASS |
| `filesystem.hardlink` | link() and st_nlink | PASS |
| `filesystem.symlink` | symlink()/readlink()/lstat() | PASS |
| `filesystem.fifo` | mkfifo and S_ISFIFO | PASS |
| `filesystem.fcntl_lock` | fcntl F_SETLK record locking (`struct flock`) | PASS |
| `filesystem.rmdir_getcwd` | getcwd and rmdir | PASS |

Because the guest boots as root, permission-denial semantics (EACCES) were not
exercised.

### 3.3 Memory

| Probe | What it checks | Result |
| --- | --- | --- |
| `memory.mmap_anon` | mmap MAP_PRIVATE\|MAP_ANON, read/write, munmap | PASS |
| `memory.mprotect` | mprotect PROT_READ; child write faults with SIGSEGV | PASS |
| `memory.shared_mmap` | MAP_SHARED\|MAP_ANON visible across fork | PASS |
| `memory.malloc_basic` | malloc/calloc zeroing/realloc contents/free | PASS |
| `memory.sysv_shm` | shmget/shmat/shmctl (`<sys/ipc.h>`) | PASS |

### 3.4 Threads and synchronization

| Probe | What it checks | Result |
| --- | --- | --- |
| `threads.mutex` | pthread_mutex_init/lock/unlock/destroy | PASS |
| `threads.condvar` | mutex + condition variable across fork with MAP_SHARED memory | PASS |
| `threads.tls` | pthread_key_create/setspecific/getspecific | PASS |
| `threads.pthread_create` | pthread_t, pthread_create, pthread_join | PASS — user-space threads over setjmp/longjmp stacks |
| `threads.rwlock` | pthread_rwlock_* | PASS |
| `threads.pthread_preempt` | timer-tick preemption, mutex-protected counter, per-thread TLS | PASS |

User-space pthreads are implemented in `os/user/v7_threads.c` (clone-like
malloc'd stacks, setjmp/longjmp contexts) with `os/user/setjmp_i386.S`; locks
yield cooperatively and syscall 74 `sys_thrtick` delivers SIGUSR1 from the V7
clock tick so CPU-bound threads are preempted. See `HISTORICAL_CHANGES.md`.
The `pthread_attr_t` stack size now reaches the thread layer
(`os/user/v7_posix_extra.c`).

### 3.5 IPC and networking

| Probe | What it checks | Result |
| --- | --- | --- |
| `ipc.pipe_io` | pipe, fork writer, read payload, EOF | PASS |
| `ipc.unix_socketpair` | socketpair AF_UNIX STREAM, send/recv, shutdown, SO_PEERCRED | PASS |
| `ipc.unix_bind_connect` | bind/listen/accept/connect over AF_UNIX path | PASS |
| `ipc.poll_semantics` | poll timeout 0/short returns 0; POLLIN after write | PASS |
| `ipc.select_compat` | select() and `<sys/select.h>` | PASS |
| `ipc.sysv_ipc` | msgget/semget/shared IPC headers and calls | PASS |
| `networking.tcp_loopback` | AF_INET SOCK_STREAM bind/listen/accept/connect/send/recv on 127.0.0.1 | PASS |
| `networking.udp_loopback` | AF_INET SOCK_DGRAM bind/sendto/recvfrom on 127.0.0.1 | PASS |
| `networking.inet_addr` | inet_addr valid/invalid input | PASS |
| `networking.getaddrinfo` | getaddrinfo/freeaddrinfo (`<netdb.h>`) | PASS |

AF_INET is loopback-only in this kernel; no external network or DNS was
tested (`-nic none`). No full TCP/IP stack presence is established.

### 3.6 Terminal and devices

| Probe | What it checks | Result |
| --- | --- | --- |
| `terminal.pty_devices` | open /dev/ptym0 and /dev/ptys0, write master, read slave | PASS |
| `terminal.termios_api` | tcgetattr and `<termios.h>` | PASS |
| `terminal.posix_openpt` | posix_openpt/grantpt/unlockpt/ptsname | PASS |
| `terminal.job_control` | tcsetpgrp/tcgetpgrp | PASS |

PTYs work at the private `/dev/ptym*`/`/dev/ptys*` device level and the POSIX
terminal API is provided as an abstraction over the V7 tty/PTY driver. No
terminal-database (terminfo/termcap) conformance claim is made.

### 3.7 POSIX shell behaviour

Probes run `/bin/sh`, the **preserved Research Unix V7 Bourne shell** (original
AT&T Bell Labs shell source under `shell/`, installed from the historical V7
image). It is kept authentic and is not a POSIX.1-2017 shell.

| Probe | Result | Classification and reason |
| --- | --- | --- |
| `shell.backtick_substitution` | PASS | Historical backquote substitution |
| `shell.case_statement` | PASS | Historical `case` |
| `shell.while_loop` | PASS | Historical `while` |
| `shell.set_e` | PASS | Historical `-e` option |
| `shell.read_builtin` | PASS | Historical `read` |
| `shell.redirection` | PASS | Historical redirection |
| `shell.trap_exit` | PASS | Historical `trap` |
| `shell.export_env` | PASS | Historical `export` |
| `shell.dot_source` | PASS | Historical `.` |
| `shell.exit_status` | PASS | Historical `exit` status |
| `shell.false_exit` | PASS | Historical exit status |
| `shell.quoting` | PASS | Historical quoting |
| `shell.printf_builtin` | PASS | Historical `printf` utility |
| `shell.test_builtin` | PASS | Historical `test` utility |
| `shell.heredoc` | PASS | Historical here-document |
| `shell.umask_builtin` | PASS | Historical `umask` |
| `shell.special_params` | PASS | Historical `$$`, `$0` |
| `shell.dollar_paren_substitution` | **FAIL** | **Preserved V7 behaviour** — V7 sh has only backquote command substitution; `$(` is not recognised. POSIX `$(...)` postdates V7. |
| `shell.arithmetic_expansion` | **FAIL** | **Preserved V7 behaviour** — V7 sh has no `$((...))` arithmetic expansion (it uses `expr`). |
| `shell.parameter_default` | **FAIL** | **Preserved V7 behaviour** — V7 sh supports `${name-word}`, `${name=word}`, `${name?word}`, `${name+word}`; the colon form `${name:-word}` and the `unset` builtin are not in V7. |
| `shell.parameter_length` | **FAIL** | **Preserved V7 behaviour** — `${#name}` length expansion is not in the V7 shell. |
| `shell.parameter_strip_prefix` | **FAIL** | **Preserved V7 behaviour** — `${name#pattern}` is not in the V7 shell. |
| `shell.parameter_strip_suffix` | **FAIL** | **Preserved V7 behaviour** — `${name%pattern}` is not in the V7 shell. |
| `shell.positional_params` | **FAIL** | **Preserved V7 behaviour** — V7 `options()` (`shell/args.c`) accepts only single-dash flag clusters; `set -- a b c` is rejected as `bad option(s)` (the V7 idiom is `set a b c`). |
| `shell.functions` | **FAIL** | **Preserved V7 behaviour** — the V7 Bourne shell has no user-defined functions. |
| `shell.command_builtin` | **FAIL** | **Preserved V7 behaviour** — V7 sh has no `command` builtin (`shell/msg.c` builtin table); `command -v` postdates V7. |
| `shell.pipeline_status` | **FAIL** | **Preserved V7 behaviour** — V7 `await()` (`shell/service.c`) returns a nonzero status if any pipeline child failed, rather than POSIX's last-command status. |
| `shell.noclobber` | **FAIL** | **Preserved V7 behaviour** — V7 sh has no `-C` noclobber option (`shell/args.c` flag table). |

All 11 failures are in the historical shell source, not in ReUnix-authored C11
code. Keeping them is deliberate: the project preserves the V7 shell verbatim
(see `ATT_UNIX_AUTHENTICITY_AUDIT.md` and the manifest checks). Closing the
POSIX shell gap is tracked in `UNIX_CERTIFICATION_ROADMAP.md` item 4 as future
work (a POSIX-conformant plain C shell alongside the historical V7 shell).

### 3.8 POSIX command-line utilities

Run in the guest with `PATH=/usr/bin:/bin` (original V7 commands in `/bin`,
modern ReUnix/V10-inspired commands in `/usr/bin`):

| Result | Utilities |
| --- | --- |
| PASS (38) | cat, cp, mv, rm, mkdir/rmdir, ln, chmod, expr, wc, head, tail, sort, uniq, tr, cut, paste, sed, grep (basic and extended), find, xargs, basename, dirname, date, pwd, id, getconf, locale, mkfifo, tee, touch, printf, awk, cmp, diff, od, sleep, env |

### 3.9 Selected POSIX-era C/library areas

| Probe | Result |
| --- | --- |
| `sus.c99_stdint` | PASS — int32_t/int64_t/long long/snprintf |
| `sus.dlopen` | PASS — dlopen/dlsym/dlclose with `/usr/lib/libutest.so` |
| `sus.unistd_access` | PASS — access F_OK/R_OK/W_OK and ENOENT |
| `sus.locale` | PASS — supported locales accepted; unsupported locale returns NULL |
| `sus.locale_data` | PASS — C/POSIX locale data, `nl_langinfo` items, `localeconv`, ctype classification and case conversion, `strftime` locale names |
| `sus.realtime` | PASS — clock_gettime |
| `sus.rt_timers` | PASS — `clock_gettime`/`clock_getres` (tick resolution), `nanosleep`, `clock_nanosleep`, `timer_create`/`timer_settime`/`timer_gettime`/`timer_delete`, SIGEV_SIGNAL delivery, SIGEV_NONE silence |
| `sus.iconv_test` | PASS — UTF-8, Latin-1, ASCII and UTF-16LE conversions, EILSEQ/EINVAL error paths |
| `sus.wide_char` | PASS — `<wchar.h>` helpers |
| `xsi.xsi_headers` | PASS — XSI/SysV IPC headers |

## 4. Interpretation

- **What works:** all 120 non-shell probes pass: process creation/execution,
  process groups/sessions, signal API, file I/O and stat, directory streams,
  permissions, links, symlinks, FIFOs, fcntl locks, anonymous/shared mmap and
  memory protection, pipes, AF_UNIX sockets, poll/select, SysV IPC (shm/msg/sem),
  AF_INET loopback sockets, `getaddrinfo`, PTY device nodes, termios,
  `posix_openpt`, job control, mutex/condvar/rwlock/TLS/user-space pthreads with
  preemption, dynamic loading, realtime clock and POSIX timers, nanosleep,
  locale data and iconv, wide characters, and the 38 utility probes.
- **Remaining FAIL:** the 11 `shell.*` probes listed in section 3.7, all
  preserved V7 Bourne-shell behaviours. They are intentionally not fixed by
  weakening or rewriting the probes and not by altering the historical shell.
- **No claim of POSIX conformance or certification** is made. This matrix is an
  engineering measurement on a 131-probe subset; many mandatory interfaces and
  error semantics are not probed, the guest is single-user root, networking is
  loopback-only, and no authorized VSX-PCTS2016/Northwood suite has been run.
  The next step for formal testing remains the authorized campaign in
  `UNIX_CERTIFICATION_ROADMAP.md`.

## 9. Remediation history

### 9.1 Phase 2 remediation (2026-12-26)

Branch `feat/posix-conformance-fixes` fixed the measured defects and added the
missing POSIX subsystems in C11 on the V7 kernel track.

| Metric | Baseline (develop 72c827b) | Phase 2 |
| --- | ---: | ---: |
| Total | 127 | 127 |
| PASS | 85 | 115 |
| FAIL | 18 | 11 |
| UNSUPPORTED | 24 | 1 |
| NOT_RUN | 0 | 0 |
| Pass rate | 66.93% | 90.55% |

Regressions vs baseline: 0.

Fixed defects: `filesystem.dir_ops` (mkdir dot entries + `opendir(".")`),
`filesystem.dup2` (V7 two-argument `dup` encoding), `filesystem.path_semantics`
(`/./` and `/../` resolution; probe path typo corrected), `ipc.poll_semantics`
(pipe readability from buffered data or closed writer), `sus.locale`
(unsupported locale returns NULL), `utilities.grep_extended` (clean-room C11
`grep` with BRE/ERE) and `utilities.od` (clean-room C11 `od`).

Added subsystems: kernel POSIX extensions (syscalls 64-72: process groups and
sessions, signal masks, fcntl locks, symlinks, SysV IPC), symbolic links and
FIFOs in the V7 filesystem, termios/PTY/job-control wrappers over the existing
driver, and userland wrappers/headers for select, setenv, getcwd, rmdir, link,
clock_gettime, getaddrinfo, getrlimit, rwlocks, wide-character helpers and the
`env`, `locale`, `getconf`, `mkfifo` utilities. Details are in earlier revisions
of this file and in `HISTORICAL_CHANGES.md`.

### 9.2 Phase 3 user-space pthreads (2026-12-27, PR #561)

`threads.pthread_create` and the new `threads.pthread_preempt` pass after the
user-space pthread layer (`os/user/v7_threads.c`, `sys_thrtick` syscall 74).

| Metric | Phase 2 | Phase 3 |
| --- | ---: | ---: |
| Total | 127 | 128 |
| PASS | 115 | 117 |
| FAIL | 12 | 11 |
| UNSUPPORTED | 0 | 0 |
| Pass rate | 90.55% | 91.41% |

### 9.3 Re-verification and shell failure triage (2026-12-27, branch `feature/conformance-shell-triage`)

Fresh build and QEMU run on the V10-track image from commit `c37d8e8b`
(`tests/conformance/runner/run-conformance.sh --no-build --baseline
docs/evidence/posix-conformance/results.json`):

| Metric | Value |
| --- | ---: |
| Total | 128 |
| PASS | 117 |
| FAIL | 11 |
| UNSUPPORTED | 0 |
| NOT_RUN | 0 |
| Pass rate | 91.41% |
| Regressions vs baseline | 0 |

Shell triage: all 11 failures are preserved V7 `/bin/sh` behaviours (section
3.7); none is a ReUnix-side defect and none was converted to a pass by changing
a probe. Two genuine ReUnix build gaps found while rebuilding the current tree
were fixed in C11: `tmpfile()` referenced `mkstemp()`, which lived only in the
POSIX extras object not linked by base V7 userland (moved into the base libc);
and `os/user/include/v7_pthread.h` carried a stale duplicate `v7_thread_create`
declaration that broke the userland build (removed, and `pthread_create` now
forwards the attribute stack size to the thread layer). The conformance runner
now derives the V10 image artifact name the same way `tools/build-reunix-image.sh`
does. Host `ctest` passes 44/44.

### 9.4 Realtime timers and locale data (2026-12-27, branch `feature/issue-576-rt-i18n`)

Fresh build and QEMU run on the V10-track image
(`build-x86/reunix-v10-0.2.1-x86.img`, SHA-256
`1cdd5db5d932f2c5a8be35e40a7957551b39c5cf88023e42cb7ade304b427b35`) from
`develop` `0affae33` plus the realtime/i18n changes:

| Metric | Before (baseline) | After |
| --- | ---: | ---: |
| Total | 128 | 131 |
| PASS | 117 | 120 |
| FAIL | 11 | 11 |
| UNSUPPORTED | 0 | 0 |
| NOT_RUN | 0 | 0 |
| Pass rate | 91.41% | 91.60% |
| Regressions vs baseline | — | 0 |

Added probes (all PASS): `sus.rt_timers` (clocks, nanosleep,
clock_nanosleep, POSIX timers with SIGEV_SIGNAL and SIGEV_NONE),
`sus.locale_data` (C/POSIX locale records, `nl_langinfo`, `localeconv`,
locale-driven ctype/case, `strftime`), and `sus.iconv_test` (UTF-8, Latin-1,
ASCII, UTF-16LE, EILSEQ/EINVAL). The 11 remaining failures are unchanged
preserved V7 `/bin/sh` probes. Host-side `clang` still cross-compiles the
probes; the on-target compiler probe is recorded in
`docs/evidence/posix-conformance/compiler-probe.txt` and assessed in
`docs/C_COMPILER_ON_TARGET.md`.
