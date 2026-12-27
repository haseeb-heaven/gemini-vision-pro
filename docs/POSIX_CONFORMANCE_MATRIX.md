# POSIX Conformance Matrix

Assessment date: 2026-12-27. Target: **ReUnix Original (Research Unix
V7/V10) IA-32 guest image** `build-x86/reunix-v10-0.2.2-x86.img` (SHA-256
`febeec01410e9c941d55eb3333fa31ea4d32890cb7a4be8fc39e86fddaaf9904`), built
from `develop` `5864532a` with the issue #576/#577 integration branch
(kernel reliability #587, POSIX realtime/locale #579, POSIX shell #581;
verified at commit `dc804da5`), executed inside QEMU (`qemu-system-i386`
11.2.0, 1024 MiB, headless serial, `-nic none`). No host mocks were used:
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
| Total probe results | 137 |
| PASS | 137 |
| FAIL | 0 |
| UNSUPPORTED (did not compile against target sysroot) | 0 |
| NOT_RUN | 0 |
| Pass rate over all 137 probes | 100.00% |
| Pass rate over executed probes (PASS + FAIL = 137) | 100.00% |

`UNSUPPORTED` is never counted as a pass. All 137 probes pass. The designated
POSIX shell is the ReUnix plain-C11 shell at `/usr/bin/posix-sh`; every `shell.*` probe invokes that shell explicitly. The
historical Research Unix V7 Bourne shell remains `/bin/sh`, is used by the
guest driver for the utility/historical scripts, and is tested directly by
`historical.v7_sh` (which runs `/bin/sh`). The historical V7 shell source under
`shell/` and `vendor/` was not modified.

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
| shell (ReUnix POSIX shell `/usr/bin/posix-sh`) | 34 | 0 | 0 | 0 |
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

**Not measured here:** full signal delivery corner cases, FD_CLOEXEC, POSIX
timers, realtime signal queueing.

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

Probes run the **ReUnix plain-C11 POSIX shell**
(`user/commands/posixsh.c`, linked against the V7 userland runtime), installed
as separate commands `/usr/bin/posix-sh` and `/bin/posixsh`. The historical
Research Unix V7 Bourne shell remains `/bin/sh` and is exercised directly by
`historical.v7_sh`; the historical source trees under `shell/` and `vendor/`
remain byte-identical. The guest-side driver (`tests/conformance/guest/*.sh`)
is executed by `/bin/sh`, while every `shell.*` probe below invokes the
designated POSIX shell path explicitly.

Implemented in plain C11, 32-bit x86: single/double quoting and backslash
escaping, parameter expansion (`${var}`, `${var:-word}`/`:=`/`:?`/`:+`,
`${#var}`, `${var#pat}`, `${var##pat}`, `${var%pat}`, `${var%%pat}`), command
substitution (`$(...)` and backquotes), arithmetic expansion (`$((...))`),
field splitting (IFS), pathname globbing, redirections (`<`, `>`, `>>`, `>|`,
`<&`, `>&`, `<>`, here-documents `<<`/`<<-`), noclobber (`set -C`), pipelines
returning the last command's status, `&&`/`||`, `!`, `if`/`elif`/`else`,
`while`/`until`, `for`, `case`, functions with positional parameters and
`return`, subshells, groups, background jobs, and the builtins `:`, `.`,
`break`, `cd`, `command`, `continue`, `echo`, `eval`, `exec`, `exit`, `export`,
`false`, `kill`, `local`, `printf`, `pwd`, `read`, `return`, `set`, `shift`,
`test`/`[`, `trap`, `true`, `type`, `umask`, `unset`, `wait`.

| Probe | Shell under test | Result | Feature exercised |
| --- | --- | --- | --- |
| `shell.backtick_substitution` | `/usr/bin/posix-sh` | PASS | Backquote command substitution |
| `shell.dollar_paren_substitution` | `/usr/bin/posix-sh` | PASS | `$(...)` command substitution |
| `shell.nested_substitution` | `/usr/bin/posix-sh` | PASS | Nested `$(echo $(...))` |
| `shell.arithmetic_expansion` | `/usr/bin/posix-sh` | PASS | `$((2 + 3))` |
| `shell.arithmetic_variables` | `/usr/bin/posix-sh` | PASS | Arithmetic variable evaluation |
| `shell.parameter_default` | `/usr/bin/posix-sh` | PASS | `${U:-def}` |
| `shell.parameter_length` | `/usr/bin/posix-sh` | PASS | `${#v}` |
| `shell.parameter_strip_prefix` | `/usr/bin/posix-sh` | PASS | `${v#prefix-}` |
| `shell.parameter_strip_suffix` | `/usr/bin/posix-sh` | PASS | `${v%-suffix}` |
| `shell.parameter_assign_default` | `/usr/bin/posix-sh` | PASS | `${Z:=set}` assignment |
| `shell.positional_params` | `/usr/bin/posix-sh` | PASS | `set -- a b c` |
| `shell.functions` | `/usr/bin/posix-sh` | PASS | Function definition, `return` status |
| `shell.function_arguments` | `/usr/bin/posix-sh` | PASS | Positional arguments inside functions |
| `shell.case_statement` | `/usr/bin/posix-sh` | PASS | `case` pattern matching |
| `shell.while_loop` | `/usr/bin/posix-sh` | PASS | `while` loop |
| `shell.set_e` | `/usr/bin/posix-sh` | PASS | `set -e` errexit |
| `shell.read_builtin` | `/usr/bin/posix-sh` | PASS | `read` builtin from stdin |
| `shell.redirection` | `/usr/bin/posix-sh` | PASS | `>`, `2>&1`, `>>` ordering |
| `shell.trap_exit` | `/usr/bin/posix-sh` | PASS | `trap ... 0` exit trap |
| `shell.export_env` | `/usr/bin/posix-sh` | PASS | `export` and child environment |
| `shell.command_builtin` | `/usr/bin/posix-sh` | PASS | `command -v` |
| `shell.dot_source` | `/usr/bin/posix-sh` | PASS | `. file` sourcing |
| `shell.exit_status` | `/usr/bin/posix-sh` | PASS | `exit 13` status |
| `shell.false_exit` | `/usr/bin/posix-sh` | PASS | `false` status 1 |
| `shell.quoting` | `/usr/bin/posix-sh` | PASS | Single/double quote literal handling |
| `shell.printf_builtin` | `/usr/bin/posix-sh` | PASS | `printf` formatting |
| `shell.test_builtin` | `/usr/bin/posix-sh` | PASS | `test` string/integer/file tests |
| `shell.heredoc` | `/usr/bin/posix-sh` | PASS | Here-document redirection |
| `shell.pipeline_status` | `/usr/bin/posix-sh` | PASS | Pipeline returns final command status |
| `shell.umask_builtin` | `/usr/bin/posix-sh` | PASS | `umask` builtin and file mode |
| `shell.special_params` | `/usr/bin/posix-sh` | PASS | `$$` and `$0` |
| `shell.noclobber` | `/usr/bin/posix-sh` | PASS | `set -C` fails on existing file |
| `shell.glob_expansion` | `/usr/bin/posix-sh` | PASS | `*.c` pathname expansion |
| `shell.subshell_isolation` | `/usr/bin/posix-sh` | PASS | Subshell variable isolation |

Historical shell authenticity: `historical.v7_sh` runs `/bin/sh -c 'echo
v7sh'`, proving the untouched V7 Bourne shell remains the default `/bin/sh`
alongside the modern `/usr/bin/posix-sh`; the historical `ed`, `sort`, `grep`,
`sed`, `awk`, `cc`, `make`, `ar` and `csh` probes all pass as well.

| Probe | Shell under test | Result | Feature exercised |
| --- | --- | --- | --- |
| `historical.v7_sh` | `/bin/sh` (preserved V7 Bourne shell) | PASS | Historical shell execution |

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
| `sus.realtime` | PASS — clock_gettime |
| `sus.rt_timers` | PASS — `clock_gettime`/`clock_getres` (tick resolution), `nanosleep`, `clock_nanosleep`, `timer_create`/`timer_settime`/`timer_gettime`/`timer_delete`, SIGEV_SIGNAL delivery, SIGEV_NONE silence |
| `sus.locale_data` | PASS — C/POSIX locale data, `nl_langinfo` items, `localeconv`, ctype classification and case conversion, `strftime` locale names |
| `sus.iconv_test` | PASS — UTF-8, Latin-1, ASCII and UTF-16LE conversions, EILSEQ/EINVAL error paths |
| `sus.wide_char` | PASS — `<wchar.h>` helpers |
| `xsi.xsi_headers` | PASS — XSI/SysV IPC headers |

## 4. Interpretation

- **What works:** all 137 probes pass: process creation/execution, process
  groups/sessions, signal API, file I/O and stat, directory streams,
  permissions, links, symlinks, FIFOs, fcntl locks, anonymous/shared mmap and
  memory protection, pipes, AF_UNIX sockets, poll/select, SysV IPC
  (shm/msg/sem), AF_INET loopback sockets, `getaddrinfo`, PTY device nodes,
  termios, `posix_openpt`, job control, mutex/condvar/rwlock/TLS/user-space
  pthreads with preemption, dynamic loading, realtime clock and POSIX timers,
  nanosleep, C/POSIX locale data, iconv, wide characters, the 38 utility
  probes, the 34 POSIX shell probes and the 10 historical probes.
- **Historical V7 shell preserved:** the original V7 Bourne shell remains
  `/bin/sh` untouched from the base image; historical source trees were not
  edited. The modern POSIX shell is ReUnix-authored plain C11 code
  (`user/commands/posixsh.c`) built with the same V7 runtime and installed as
  `/usr/bin/posix-sh` and `/bin/posixsh`.
- **Remaining FAIL:** none in this suite.
- **No claim of POSIX conformance or certification** is made. This matrix is an
  engineering measurement on a 137-probe subset; many mandatory interfaces and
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

### 9.4 POSIX shell gap closure (2026-12-27, issue #576)

A clean-room plain-C11 POSIX shell (`user/commands/posixsh.c`) is now built
into the modern layer and installed as separate commands `/usr/bin/posix-sh`
and `/bin/posixsh`. The base image's original Research Unix V7 Bourne shell
remains `/bin/sh`; `tools/build-reunix-image.sh` installs the new shell
alongside it without replacing it, and the historical source under `shell/`
and `vendor/` was not modified. Six regression probes were added to
`tests/conformance/guest/shell_posix.sh` (nested substitution, function
arguments, arithmetic variables, parameter assignment, glob expansion,
subshell isolation); all `shell.*` probes invoke `/usr/bin/posix-sh`, while
`historical.v7_sh` runs `/bin/sh`.

| Metric | Phase 3 | POSIX shell closure |
| --- | ---: | ---: |
| Total | 128 | 134 |
| PASS | 117 | 134 |
| FAIL | 11 | 0 |
| UNSUPPORTED | 0 | 0 |
| NOT_RUN | 0 | 0 |
| Pass rate | 91.41% | 100.00% |

Image SHA-256: `2ddd9459b8121b3ede892c72e9a1088d15e6e07597935ffdf6fa1949bec043f2`.
The 11 previously failing shell probes now pass on the ReUnix POSIX shell
`/usr/bin/posix-sh` without touching the historical V7 `/bin/sh` or its
sources.

### 9.5 Realtime timers and locale data (2026-12-27, issues #576/#577 integration)

The kernel realtime syscall (`sys_rtcall`, slot 75) and userland realtime/locale
support from #579 were merged with the kernel reliability (#587) and POSIX shell
(#581) work. Fresh build and QEMU conformance run on the combined tree
(`build-x86/reunix-v10-0.2.2-x86.img`, SHA-256
`febeec01410e9c941d55eb3333fa31ea4d32890cb7a4be8fc39e86fddaaf9904`, tested
commit `dc804da5`) gave 137 probes: 137 PASS, 0 FAIL, 0 UNSUPPORTED, 0 NOT_RUN
(100.00%). Added probes (all PASS): `sus.rt_timers`, `sus.locale_data`,
`sus.iconv_test`. The 11 previously failing shell probes originally recorded for
#579 all pass on the combined tree through the ReUnix POSIX shell
`/usr/bin/posix-sh` while `/bin/sh` remains the preserved V7 shell. Host-side
`clang` cross-compiles the probes; the on-target compiler probe is recorded in
`docs/evidence/posix-conformance/compiler-probe.txt` and assessed in
`docs/C_COMPILER_ON_TARGET.md`.
