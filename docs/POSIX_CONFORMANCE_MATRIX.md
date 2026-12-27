# POSIX Conformance Matrix

Assessment date: 2026-12-25/26. Target: **ReUnix V7 IA-32 guest image built from
`develop` commit `0cba1c3`**, executed inside QEMU
(`qemu-system-i386` 11.2.0, 1024 MiB, headless serial, `-nic none`). No host
mocks were used: every C probe was cross-compiled for IA-32 with the ReUnix
sysroot and executed inside the actual ReUnix guest.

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
- Reproduce: `tests/conformance/runner/run-conformance.sh`

These are project-authored C11 probes, not The Open Group's VSX-PCTS2016 /
VSC-PCTS2016. They do not establish POSIX certification.

## 1. Summary

| Metric | Value |
| --- | ---: |
| Total probe results | 127 |
| PASS | 85 |
| FAIL | 18 |
| UNSUPPORTED (did not compile against target sysroot) | 24 |
| NOT_RUN | 0 |
| Pass rate over all 127 probes | 66.93% |
| Pass rate over executed probes (PASS + FAIL = 103) | 82.52% |

`UNSUPPORTED` is never counted as a pass. Absence of an interface in the target
sysroot is a conformance gap, not an error in the host test harness.

## 2. Results by category

| Category | PASS | FAIL | UNSUPPORTED | NOT_RUN |
| --- | ---: | ---: | ---: | ---: |
| process | 5 | 0 | 3 | 0 |
| filesystem | 3 | 3 | 5 | 0 |
| memory | 4 | 0 | 1 | 0 |
| threads | 3 | 0 | 2 | 0 |
| ipc | 3 | 1 | 2 | 0 |
| networking | 3 | 0 | 1 | 0 |
| terminal | 1 | 0 | 3 | 0 |
| shell | 17 | 11 | 0 | 0 |
| utilities | 32 | 2 | 4 | 0 |
| sus (selected interface areas) | 3 | 1 | 2 | 0 |
| xsi | 0 | 0 | 1 | 0 |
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
| `process.kill_signal` | kill(SIGTERM) default termination and ESRCH for invalid pid | PASS |
| `process.env_mutation` | setenv / unsetenv | UNSUPPORTED — not declared in target headers |
| `process.pgroups_sessions` | getpgrp / setsid | UNSUPPORTED (compile) |
| `process.signal_api` | sigaction, raise, sigprocmask, sigset_t | UNSUPPORTED (compile) |

**Not measured here:** process groups/sessions, full signal delivery and
dispositions, FD_CLOEXEC, POSIX timers.

### 3.2 Filesystem

| Probe | What it checks | Result |
| --- | --- | --- |
| `filesystem.file_io` | open O_CREAT/RDWR, read/write, lseek, ENOENT, O_EXCL EEXIST, O_APPEND, unlink | PASS |
| `filesystem.stat_fstat` | stat/fstat type, size 12, inode match, uid, EBADF | PASS |
| `filesystem.chmod_stat` | chmod 0755/0644 reflected in stat, access | PASS |
| `filesystem.dir_ops` | mkdir, chdir, opendir("."), readdir finds file | **FAIL** — `opendir(".")` returned NULL, errno ENOENT |
| `filesystem.dup2` | dup2 to fd 9 and write through duplicate | **FAIL** — `dup2` failed, errno EBADF |
| `filesystem.path_semantics` | paths containing `/./` and `/../`, relative paths, ENOENT | **FAIL** — `/./` and `/../` paths failed ENOENT |
| `filesystem.hardlink` | link() and st_nlink | UNSUPPORTED — `link` not declared |
| `filesystem.symlink` | symlink()/readlink()/lstat() | UNSUPPORTED — not declared |
| `filesystem.fifo` | mkfifo and S_ISFIFO | UNSUPPORTED — `mkfifo` not declared |
| `filesystem.fcntl_lock` | fcntl F_SETLK record locking (needs `struct flock`) | UNSUPPORTED — `struct flock` absent |
| `filesystem.rmdir_getcwd` | getcwd and rmdir | UNSUPPORTED — `getcwd`/`rmdir` not declared |

Because the guest boots as root, permission-denial semantics (EACCES) were not
exercised.

### 3.3 Memory

| Probe | What it checks | Result |
| --- | --- | --- |
| `memory.mmap_anon` | mmap MAP_PRIVATE|MAP_ANON, read/write, munmap | PASS |
| `memory.mprotect` | mprotect PROT_READ; child write faults with SIGSEGV | PASS |
| `memory.shared_mmap` | MAP_SHARED|MAP_ANON visible across fork | PASS |
| `memory.malloc_basic` | malloc/calloc zeroing/realloc contents/free | PASS |
| `memory.sysv_shm` | shmget/shmat shmctl (`<sys/ipc.h>`) | UNSUPPORTED — header absent |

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

### 3.5 IPC and networking

| Probe | What it checks | Result |
| --- | --- | --- |
| `ipc.pipe_io` | pipe, fork writer, read payload, EOF | PASS |
| `ipc.unix_socketpair` | socketpair AF_UNIX STREAM, send/recv, shutdown, SO_PEERCRED | PASS |
| `ipc.unix_bind_connect` | bind/listen/accept/connect over AF_UNIX path | PASS |
| `ipc.poll_semantics` | poll timeout 0/short returns 0; POLLIN after write | **FAIL** — timeout cases returned incorrect result |
| `ipc.select_compat` | select() and `<sys/select.h>` | UNSUPPORTED — header absent |
| `ipc.sysv_ipc` | msgget/semget/shared IPC headers | UNSUPPORTED — `<sys/ipc.h>` absent |
| `networking.tcp_loopback` | AF_INET SOCK_STREAM bind/listen/accept/connect/send/recv on 127.0.0.1 | PASS |
| `networking.udp_loopback` | AF_INET SOCK_DGRAM bind/sendto/recvfrom on 127.0.0.1 | PASS |
| `networking.inet_addr` | inet_addr valid/invalid input | PASS |
| `networking.getaddrinfo` | getaddrinfo/freeaddrinfo (`<netdb.h>`) | UNSUPPORTED — header absent |

AF_INET is loopback-only in this kernel; no external network or DNS was
tested (`-nic none`). No full TCP/IP stack presence is established.

### 3.6 Terminal and devices

| Probe | What it checks | Result |
| --- | --- | --- |
| `terminal.pty_devices` | open /dev/ptym0 and /dev/ptys0, write master, read slave | PASS |
| `terminal.termios_api` | tcgetattr and `<termios.h>` | UNSUPPORTED — `<termios.h>` absent |
| `terminal.posix_openpt` | posix_openpt/grantpt/unlockpt/ptsname | UNSUPPORTED — not declared |
| `terminal.job_control` | tcsetpgrp/tcgetpgrp | UNSUPPORTED — `<termios.h>` absent |

PTYs work at the private `/dev/ptym*`/`/dev/ptys*` device level, but the POSIX
terminal API (termios, posix_openpt, job control) is absent.

### 3.7 POSIX shell behaviour

Probes run `/bin/sh` (the preserved V7 Bourne shell) in the guest:

| Probe | Result |
| --- | --- |
| `shell.backtick_substitution` | PASS |
| `shell.case_statement` | PASS |
| `shell.while_loop` | PASS |
| `shell.set_e` | PASS |
| `shell.read_builtin` | PASS |
| `shell.redirection` | PASS |
| `shell.trap_exit` | PASS |
| `shell.export_env` | PASS |
| `shell.dot_source` | PASS |
| `shell.exit_status` | PASS |
| `shell.false_exit` | PASS |
| `shell.quoting` | PASS |
| `shell.printf_builtin` | PASS |
| `shell.test_builtin` | PASS |
| `shell.heredoc` | PASS |
| `shell.umask_builtin` | PASS |
| `shell.special_params` | PASS |
| `shell.dollar_paren_substitution` | **FAIL** — `$(...)` not supported |
| `shell.arithmetic_expansion` | **FAIL** — `$((...))` not supported |
| `shell.parameter_default` | **FAIL** — `${VAR:-word}` not supported |
| `shell.parameter_length` | **FAIL** — `${#var}` not supported |
| `shell.parameter_strip_prefix` | **FAIL** — `${var#pat}` not supported |
| `shell.parameter_strip_suffix` | **FAIL** — `${var%pat}` not supported |
| `shell.positional_params` | **FAIL** — `set -- a b c` rejected ("bad option(s)") |
| `shell.functions` | **FAIL** — shell functions not supported |
| `shell.command_builtin` | **FAIL** — `command -v` not supported |
| `shell.pipeline_status` | **FAIL** — `false | true` returns 1 instead of last-command status |
| `shell.noclobber` | **FAIL** — `set -C` rejected |

The preserved V7 Bourne shell is authentic historical software but is not a
POSIX.1-2017 shell.

### 3.8 POSIX command-line utilities

Run in the guest with `PATH=/usr/bin:/bin` (original V7 commands in `/bin`,
modern ReUnix/V10-inspired commands in `/usr/bin`):

| Result | Utilities |
| --- | --- |
| PASS (32) | cat, cp, mv, rm, mkdir/rmdir, ln, chmod, expr, wc, head, tail, sort, uniq, tr, cut, paste, sed, grep (basic), find, xargs, basename, dirname, date, pwd, id, tee, touch, printf, awk, cmp, diff, sleep |
| FAIL (2) | `grep -E` (extended regular expressions rejected), `od` (returns error status on valid input) |
| UNSUPPORTED (4) | `getconf`, `locale`, `mkfifo`, `env` — binaries absent from the image |

### 3.9 Selected POSIX-era C/library areas

| Probe | Result |
| --- | --- |
| `sus.c99_stdint` | PASS — int32_t/int64_t/long long/snprintf |
| `sus.dlopen` | PASS — dlopen/dlsym/dlclose with `/usr/lib/libutest.so` |
| `sus.unistd_access` | PASS — access F_OK/R_OK/W_OK and ENOENT |
| `sus.locale` | **FAIL** — unsupported locale `en_US.UTF-8` accepted as `"C"` instead of NULL |
| `sus.realtime` | UNSUPPORTED — clock_gettime absent |
| `sus.wide_char` | UNSUPPORTED — `<wchar.h>` absent |
| `xsi.xsi_headers` | UNSUPPORTED — `<sys/ipc.h>` absent |

## 4. Interpretation

- **What works:** basic process creation and execution, file I/O and stat,
  permissions/chmod, anonymous/shared mmap and memory protection, pipes,
  AF_UNIX sockets, poll wake-ups, AF_INET loopback sockets, PTY device nodes,
  mutex/condvar/TLS primitives, dynamic loading, and a large portion of the V7
  utility set.
- **Confirmed defects:** directory streaming (`opendir`), `dup2`, `/./` and
  `/../` pathname components, `poll` timeout handling, locale fallback
  behaviour, `grep -E`, `od`.
- **Confirmed missing interfaces:** POSIX signals API, process groups/sessions,
  `setenv`/`unsetenv`, hard links/symlinks/FIFOs/Fcntl locks through the
  userland, `select`, SysV IPC (msg/sem/shm), `getaddrinfo`, POSIX sockets
  beyond AF_UNIX/AF_INET, termios/PTY POSIX API, job control, `pthread_create`/
  `pthread_join`/rwlocks, wide characters, realtime clocks, XSI headers, and
  POSIX shell features listed above.
- No claim of POSIX conformance or certification is made. This matrix is an
  engineering measurement on 127 probes; the next step is to run the authorized
  VSX-PCTS2016/VSC-PCTS2016 suites after closing the gaps in
  `UNIX_CERTIFICATION_ROADMAP.md`.

## 9. Phase 2 remediation (2026-12-26)

Branch `feat/posix-conformance-fixes` fixes the measured defects and adds the
missing POSIX subsystems in C11 on the V7 kernel track. Verified in the real
guest with the same runner and the original audit results as baseline:

```sh
tests/conformance/runner/run-conformance.sh --no-build \
  --baseline docs/evidence/posix-conformance/results.json
```

| Metric | Baseline (develop 72c827b) | Phase 2 | Delta |
| --- | ---: | ---: | ---: |
| Total | 127 | 127 | 0 |
| PASS | 85 | 115 | +30 |
| FAIL | 18 | 11 | -7 |
| UNSUPPORTED | 24 | 1 | -23 |
| NOT_RUN | 0 | 0 | 0 |
| Pass rate | 66.93% | 90.55% | +23.62 pp |

Regressions vs baseline: 0 (see `results.json` `regressions`).

### 9.1 Fixed defects

| Probe | Fix |
| --- | --- |
| `filesystem.dir_ops` | `mkdir()` now creates `.` and `..` entries (as V7 `mkdir(1)` does); `opendir(".")` works. |
| `filesystem.dup2` | `dup2()` uses the V7 two-argument `dup` encoding (`fd|0100` + target fd) instead of close+dup. |
| `filesystem.path_semantics` | `/./` and `/../` resolve after the `mkdir` dot-entry fix; the probe's malformed `confpath` path was corrected to `cfpath`. |
| `ipc.poll_semantics` | V7 pipe readability now checks buffered data or a closed writer (`i_count < 2`); a live empty pipe no longer reports `POLLIN`. |
| `sus.locale` | `setlocale()` accepts only `""`, `"C"` and `"POSIX"` and returns `NULL` for unsupported locales. |
| `utilities.grep_extended` | Clean-room C11 `grep(1)` with POSIX BRE/ERE (`-E`, `-F`, `-i`, `-v`, `-c`, `-n`, `-q`, `-l`, `-e`) installed at `/usr/bin/grep`. |
| `utilities.od` | Clean-room C11 `od(1)` (`-c/-b/-o/-d/-x`) installed at `/usr/bin/od`. |

### 9.2 Added subsystems

- Kernel POSIX extensions (`os/kernel/reunix/posix_ext.c`, syscalls 64-72):
  `getpgrp`/`setpgid`/`setsid` (with a new `p_sess` field), `sigprocmask` (a
  real blocked mask honored by `issig()`), `fcntl` (`F_DUPFD`, `F_GETFD`/
  `F_SETFD`, `F_GETFL`/`F_SETFL`, `F_GETLK`/`F_SETLK`/`F_SETLKW` whole-file
  advisory lock table), `symlink`/`readlink`/`lstat`, and multiplexed SysV IPC
  (`shmget/shmat/shmdt/shmctl`, `msgget/msgsnd/msgrcv/msgctl`,
  `semget/semop/semctl`).
- Kernel symbolic links (`IFLNK` inode type) with target storage in the inode
  and symlink traversal in `namei()`, including a chroot/loop guard.
- Named pipes (`IFIFO` inode type) via `mkfifo()`/`mknod`.
- Terminal/job control: `termios` over V7 `TIOCGETP`/`TIOCSETP`/`TIOCFLUSH`,
  `posix_openpt`/`grantpt`/`unlockpt`/`ptsname` over the existing PTY driver,
  and `TIOCGPGRP`/`TIOCSPGRP` foreground process-group ioctls.
- Userland headers and wrappers for `select` (over kernel `poll`),
  `setenv`/`unsetenv`/`putenv`, `getcwd`/`rmdir`, `link`, `clock_gettime`,
  `getaddrinfo`/`freeaddrinfo`, `getrlimit`/`ulimit`, `pthread_rwlock_*`,
  wide-character helpers, and `/usr/bin/{env,locale,getconf,mkfifo}`.

### 9.3 Remaining gaps

- `threads.pthread_create`: resolved in POSIX phase 3 (`os/user/v7_threads.c`,
  `sys_thrtick`); now PASS, along with the added `threads.pthread_preempt`
  probe.
- The 11 `shell.*` failures are the preserved Research Unix V7 `/bin/sh`
  (original Bourne shell), which intentionally remains authentic historical
  software and does not implement POSIX `$(...)`, `$((...))`, `${var:-word}`,
  functions, `command -v`, `set -C`, or last-command pipeline status.

### 9.4 Re-verification on develop HEAD (2026-12-26)

Re-ran the suite on `develop` commit
`3e25822e9f49f998d871abac75c0876f325b4e9d` after rebuilding the V7 image from
source (`./tools/build-reunix-image.sh`, image SHA-256
`5ce2972aa1202b3419cec5625370d464371cbcf5d2d9835c0c4dd90a734e1cfc`) and
executing `tests/conformance/runner/run-conformance.sh --baseline
docs/evidence/posix-conformance/results.json` in the QEMU guest:

| Metric | Phase 2 | develop 3e25822e9 | Delta |
| --- | ---: | ---: | ---: |
| Total | 127 | 127 | 0 |
| PASS | 115 | 115 | 0 |
| FAIL | 11 | 12 | +1 |
| UNSUPPORTED | 1 | 0 | -1 |
| NOT_RUN | 0 | 0 | 0 |
| Pass rate | 90.55% | 90.55% | 0 |

Regressions vs the committed baseline: 0 (`results.json` `regressions` is
empty). `threads.pthread_create` moved from UNSUPPORTED to FAIL because the
probe now compiles against the sysroot but `pthread_create` returns `ENOSYS`
(errno 38); PASS count is unchanged. The remaining 12 failures are the 11
authentic V7 `/bin/sh` gaps listed in 9.3 plus `threads.pthread_create`.
Evidence in `docs/evidence/posix-conformance/` was refreshed from this run.

### 9.5 Re-verification with user-space pthreads (2026-12-27)

Rebuilt the V7 image and re-ran `tests/conformance/runner/run-conformance.sh
--no-build` on the ReUnix Original (`v0.2.1-v10`) guest:

| Metric | Phase 2 | Phase 3 |
| --- | ---: | ---: |
| Total | 127 | 128 |
| PASS | 115 | 117 |
| FAIL | 12 | 11 |
| UNSUPPORTED | 0 | 0 |
| Pass rate | 90.55% | 91.41% |

`threads.pthread_create` and the new `threads.pthread_preempt` pass; the
remaining 11 failures are the preserved authentic V7 `/bin/sh` gaps. The image
build also now installs the ReUnix C11 utilities after the V10 set so
`head -n` retains POSIX option support (fixing `utilities.head`,
`utilities.sort`, and `historical.v7_sed`).
