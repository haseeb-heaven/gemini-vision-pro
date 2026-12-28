# POSIX Conformance Matrix

Assessment date: 2026-12-28. Target: **ReUnix Original (Research Unix V7/V10) IA-32 guest image** `build-x86/reunix-v10-0.2.2-x86.img` (SHA-256 `804e17bf2735e41a53f655c66ceed7d3c662587b17a24ab8e5c8e1b7a7a33b95`), built from branch `feature/agent-b-posix-conformance` on top of `develop` `9dc44d6f`, executed inside QEMU (`qemu-system-i386`, 1024 MiB, headless serial, `-nic none`). No host mocks were used: every C probe was cross-compiled for IA-32 with the ReUnix sysroot and executed inside the actual ReUnix guest.

- Baseline standard for this audit: **POSIX.1-2017 (Base Specifications Issue 7)**.
- Method: `tests/conformance/runner/run-conformance.sh` builds each probe independently, injects it into a copy of the bootable image, boots the guest, and records exit status and output. A probe that does not compile against the target sysroot is classified **UNSUPPORTED**; a compiled probe returning nonzero is **FAIL**; only exit 0 is **PASS**. A guest probe that explicitly reports an unavailable historical option as UNSUPPORTED is also counted as **UNSUPPORTED**. Nothing untested is counted as passing.
- Evidence in `docs/evidence/posix-conformance/`: [results.json](evidence/posix-conformance/results.json), [results.md](evidence/posix-conformance/results.md), [results.html](evidence/posix-conformance/results.html), [journal.log](evidence/posix-conformance/journal.log), [build.log](evidence/posix-conformance/build.log), [meta.json](evidence/posix-conformance/meta.json).
- Reproduce: `tests/conformance/runner/run-conformance.sh --no-build` (set `CONF_QEMU_TIMEOUT` if the host is busy).

These are project-authored C11 and shell probes, not The Open Group's VSX-PCTS2016 / VSC-PCTS2016. They do not establish POSIX or UNIX certification.

## 1. Summary

| Metric | Value |
| --- | ---: |
| Total probe results | 284 |
| PASS | 272 |
| FAIL | 6 |
| UNSUPPORTED | 6 |
| NOT_RUN | 0 |
| Pass rate over all probes (PASS / total) | 95.77% |
| Pass rate over executed probes (PASS / (PASS + FAIL)) | 97.84% |

UNSUPPORTED is never counted as a pass. The designated POSIX shell is the ReUnix plain-C11 shell at `/usr/bin/posix-sh`; every `shell.*` probe invokes that shell explicitly. The historical Research Unix V7 Bourne shell remains `/bin/sh`, is used by the guest driver for the utility/historical scripts, and is tested directly by `historical.v7_sh` (which runs `/bin/sh`). The historical V7 shell source under `shell/` and `vendor/` was not modified.

## 2. Remaining non-PASS probes

| Probe | Result | Cause / note |
| --- | --- | --- |
| `ipc.poll_hup` | FAIL | Kernel poll implementation does not report POLLHUP on EOF with a closed writer; requires a kernel change outside Agent B ownership. |
| `ipc.unix_dgram_pair` | FAIL | Kernel lacks AF_UNIX SOCK_DGRAM socketpair support (EINVAL). |
| `process.pgid_negkill` | FAIL | Kernel kill does not accept negative process-group ids (ESRCH). |
| `process.wait_nohang` | FAIL | Kernel lacks non-blocking WNOHANG wait; libc waitpid cannot observe a live child without blocking. |
| `terminal.isatty_pty` | FAIL | Kernel PTY driver does not implement tcsetpgrp/tcgetpgrp on the pty slave (ENOTTY). |
| `terminal.termios_roundtrip` | FAIL | Kernel PTY driver does not implement tcgetattr/tcsetattr/tcflush on /dev/ptys1 (ENOTTY). |
| `utilities.cat_u` | UNSUPPORTED | Historical V10 cat binary does not accept -u; utility source is outside Agent B ownership. |
| `utilities.cp_f` | UNSUPPORTED | Historical V10 cp binary does not accept -f; utility source is outside Agent B ownership. |
| `utilities.mv_f` | UNSUPPORTED | Historical V10 mv binary does not accept -f; utility source is outside Agent B ownership. |
| `utilities.mkdir_p` | UNSUPPORTED | Historical V10 mkdir binary does not accept -p; utility source is outside Agent B ownership. |
| `utilities.mkfifo_mode` | UNSUPPORTED | Historical V10 mkfifo binary does not accept a mode operand; utility source is outside Agent B ownership. |
| `utilities.touch_c` | UNSUPPORTED | Historical V10 touch binary does not accept -c; utility source is outside Agent B ownership. |

These 12 non-PASS items are explicit, classified gaps: six kernel interface gaps and six historical-utility option gaps. No probe ended without an explicit status (NOT_RUN = 0).

## 3. Results by category

| Category | PASS | FAIL | UNSUPPORTED | NOT_RUN |
| --- | ---: | ---: | ---: | ---: |
| process | 19 | 2 | 0 | 0 |
| filesystem | 25 | 0 | 0 | 0 |
| memory | 5 | 0 | 0 | 0 |
| threads | 14 | 0 | 0 | 0 |
| ipc | 16 | 2 | 0 | 0 |
| networking | 4 | 0 | 0 | 0 |
| terminal | 5 | 2 | 0 | 0 |
| shell | 80 | 0 | 0 | 0 |
| utilities | 73 | 0 | 6 | 0 |
| sus | 19 | 0 | 0 | 0 |
| xsi | 1 | 0 | 0 | 0 |
| historical | 10 | 0 | 0 | 0 |
| applications | 1 | 0 | 0 | 0 |

## 4. Detailed results

### process (21 probes)

| Probe | Result | Detail |
| --- | --- | --- |
| `process.alarm_signal` | PASS | binary exit 0 |
| `process.dup_fcntl` | PASS | binary exit 0 |
| `process.env_getenv` | PASS | binary exit 0 |
| `process.env_mutation` | PASS | binary exit 0 |
| `process.env_semantics` | PASS | binary exit 0 |
| `process.exec_errors` | PASS | binary exit 0 |
| `process.execve` | PASS | binary exit 0 |
| `process.fd_cloexec` | PASS | binary exit 0 |
| `process.fd_inherit` | PASS | binary exit 0 |
| `process.fork_wait` | PASS | binary exit 0 |
| `process.kill_signal` | PASS | binary exit 0 |
| `process.pgid_negkill` | FAIL | FAIL kill negative pgid (errno=3) |
| `process.pgroups_sessions` | PASS | binary exit 0 |
| `process.setsid_session` | PASS | binary exit 0 |
| `process.sig_cross` | PASS | binary exit 0 |
| `process.sig_ignore` | PASS | binary exit 0 |
| `process.sig_mask_pending` | PASS | binary exit 0 |
| `process.signal_api` | PASS | binary exit 0 |
| `process.umask_create` | PASS | binary exit 0 |
| `process.wait_any` | PASS | binary exit 0 |
| `process.wait_nohang` | FAIL | FAIL waitpid WNOHANG on live child returns 0 (errno=0) |

### filesystem (25 probes)

| Probe | Result | Detail |
| --- | --- | --- |
| `filesystem.chdir_errors` | PASS | binary exit 0 |
| `filesystem.chmod_fchmod` | PASS | binary exit 0 |
| `filesystem.chmod_stat` | PASS | binary exit 0 |
| `filesystem.dir_ops` | PASS | binary exit 0 |
| `filesystem.dir_stream` | PASS | binary exit 0 |
| `filesystem.dup2` | PASS | binary exit 0 |
| `filesystem.error_semantics` | PASS | binary exit 0 |
| `filesystem.fcntl_lock` | PASS | binary exit 0 |
| `filesystem.fifo` | PASS | binary exit 0 |
| `filesystem.file_io` | PASS | binary exit 0 |
| `filesystem.hardlink` | PASS | binary exit 0 |
| `filesystem.link_errors` | PASS | binary exit 0 |
| `filesystem.mkdir_errno` | PASS | binary exit 0 |
| `filesystem.open_trunc` | PASS | binary exit 0 |
| `filesystem.path_errors` | PASS | binary exit 0 |
| `filesystem.path_semantics` | PASS | binary exit 0 |
| `filesystem.rename_sem` | PASS | binary exit 0 |
| `filesystem.rmdir_getcwd` | PASS | binary exit 0 |
| `filesystem.stat_fstat` | PASS | binary exit 0 |
| `filesystem.statvfs_basic` | PASS | binary exit 0 |
| `filesystem.symlink` | PASS | binary exit 0 |
| `filesystem.symlink_loop` | PASS | binary exit 0 |
| `filesystem.truncate_sem` | PASS | binary exit 0 |
| `filesystem.utime_test` | PASS | binary exit 0 |
| `filesystem.write_read_only` | PASS | binary exit 0 |

### memory (5 probes)

| Probe | Result | Detail |
| --- | --- | --- |
| `memory.malloc_basic` | PASS | binary exit 0 |
| `memory.mmap_anon` | PASS | binary exit 0 |
| `memory.mprotect` | PASS | binary exit 0 |
| `memory.shared_mmap` | PASS | binary exit 0 |
| `memory.sysv_shm` | PASS | binary exit 0 |

### threads (14 probes)

| Probe | Result | Detail |
| --- | --- | --- |
| `threads.condvar` | PASS | binary exit 0 |
| `threads.mutex` | PASS | binary exit 0 |
| `threads.pthread_attr_sem` | PASS | binary exit 0 |
| `threads.pthread_cond_timed` | PASS | binary exit 0 |
| `threads.pthread_create` | PASS | binary exit 0 |
| `threads.pthread_key_del` | PASS | binary exit 0 |
| `threads.pthread_preempt` | PASS | binary exit 0 |
| `threads.pthread_recursive` | PASS | binary exit 0 |
| `threads.pthread_return` | PASS | binary exit 0 |
| `threads.pthread_rwlock_try` | PASS | binary exit 0 |
| `threads.pthread_self_once` | PASS | binary exit 0 |
| `threads.pthread_trylock` | PASS | binary exit 0 |
| `threads.rwlock` | PASS | binary exit 0 |
| `threads.tls` | PASS | binary exit 0 |

### ipc (18 probes)

| Probe | Result | Detail |
| --- | --- | --- |
| `ipc.pipe_io` | PASS | binary exit 0 |
| `ipc.pipe_nonblock` | PASS | binary exit 0 |
| `ipc.pipe_sigpipe` | PASS | binary exit 0 |
| `ipc.poll_hup` | FAIL | FAIL poll closed writer -> POLLHUP (errno=0) |
| `ipc.poll_out` | PASS | binary exit 0 |
| `ipc.poll_semantics` | PASS | binary exit 0 |
| `ipc.select_compat` | PASS | binary exit 0 |
| `ipc.select_ready` | PASS | binary exit 0 |
| `ipc.sendmsg_iovec` | PASS | binary exit 0 |
| `ipc.socket_errors` | PASS | binary exit 0 |
| `ipc.sockname_pair` | PASS | binary exit 0 |
| `ipc.sysv_ipc` | PASS | binary exit 0 |
| `ipc.sysv_msg_roundtrip` | PASS | binary exit 0 |
| `ipc.sysv_sem_ops` | PASS | binary exit 0 |
| `ipc.sysv_shm_shared` | PASS | binary exit 0 |
| `ipc.unix_bind_connect` | PASS | binary exit 0 |
| `ipc.unix_dgram_pair` | FAIL | FAIL socketpair DGRAM (errno=22) |
| `ipc.unix_socketpair` | PASS | binary exit 0 |

### networking (4 probes)

| Probe | Result | Detail |
| --- | --- | --- |
| `networking.getaddrinfo` | PASS | binary exit 0 |
| `networking.inet_addr` | PASS | binary exit 0 |
| `networking.tcp_loopback` | PASS | binary exit 0 |
| `networking.udp_loopback` | PASS | binary exit 0 |

The suite runs with `-nic none`, so these probes exercise the kernel loopback
path only. The bounded NE2000 ISA driver and IPv4/ARP/ICMP/UDP/TCP stack with a
DNS resolver and DHCP client (`docs/NETWORKING.md`) are verified by the
`networking-*` suites in `tests/suites.manifest`.

### terminal (7 probes)

| Probe | Result | Detail |
| --- | --- | --- |
| `terminal.isatty_pty` | FAIL | FAIL tcsetpgrp pty (errno=25) |
| `terminal.job_control` | PASS | binary exit 0 |
| `terminal.posix_openpt` | PASS | binary exit 0 |
| `terminal.pty_devices` | PASS | binary exit 0 |
| `terminal.pty_open_data` | PASS | binary exit 0 |
| `terminal.termios_api` | PASS | binary exit 0 |
| `terminal.termios_roundtrip` | FAIL | FAIL tcgetattr pty slave (errno=25) |

### shell (80 probes)

| Probe | Result | Detail |
| --- | --- | --- |
| `shell.backtick_substitution` | PASS |  |
| `shell.dollar_paren_substitution` | PASS |  |
| `shell.arithmetic_expansion` | PASS |  |
| `shell.parameter_default` | PASS |  |
| `shell.parameter_length` | PASS |  |
| `shell.parameter_strip_prefix` | PASS |  |
| `shell.parameter_strip_suffix` | PASS |  |
| `shell.positional_params` | PASS |  |
| `shell.functions` | PASS |  |
| `shell.case_statement` | PASS |  |
| `shell.while_loop` | PASS |  |
| `shell.set_e` | PASS |  |
| `shell.read_builtin` | PASS |  |
| `shell.redirection` | PASS |  |
| `shell.trap_exit` | PASS |  |
| `shell.export_env` | PASS |  |
| `shell.command_builtin` | PASS |  |
| `shell.dot_source` | PASS |  |
| `shell.exit_status` | PASS |  |
| `shell.false_exit` | PASS |  |
| `shell.quoting` | PASS |  |
| `shell.printf_builtin` | PASS |  |
| `shell.test_builtin` | PASS |  |
| `shell.heredoc` | PASS |  |
| `shell.pipeline_status` | PASS |  |
| `shell.umask_builtin` | PASS |  |
| `shell.special_params` | PASS |  |
| `shell.noclobber` | PASS |  |
| `shell.function_arguments` | PASS |  |
| `shell.nested_substitution` | PASS |  |
| `shell.arithmetic_variables` | PASS |  |
| `shell.parameter_assign_default` | PASS |  |
| `shell.glob_expansion` | PASS |  |
| `shell.subshell_isolation` | PASS |  |
| `shell.until_loop` | PASS |  |
| `shell.for_positional` | PASS |  |
| `shell.dollar_at_spaces` | PASS |  |
| `shell.dollar_star_ifs` | PASS |  |
| `shell.ifs_splitting` | PASS |  |
| `shell.param_alt` | PASS |  |
| `shell.param_remove_largest_prefix` | PASS |  |
| `shell.param_remove_largest_suffix` | PASS |  |
| `shell.param_error` | PASS |  |
| `shell.read_raw` | PASS |  |
| `shell.read_rest` | PASS |  |
| `shell.read_eof` | PASS |  |
| `shell.printf_width` | PASS |  |
| `shell.printf_strings` | PASS |  |
| `shell.command_not_found` | PASS |  |
| `shell.background_wait` | PASS |  |
| `shell.wait_status` | PASS |  |
| `shell.trap_term` | PASS |  |
| `shell.nounset` | PASS |  |
| `shell.shift_overflow` | PASS |  |
| `shell.set_clear` | PASS |  |
| `shell.arithmetic_precedence` | PASS |  |
| `shell.arithmetic_compare` | PASS |  |
| `shell.case_alternation` | PASS |  |
| `shell.for_list` | PASS |  |
| `shell.brace_group_env` | PASS |  |
| `shell.subshell_exit` | PASS |  |
| `shell.noclobber_override` | PASS |  |
| `shell.export_unset` | PASS |  |
| `shell.local_scope` | PASS |  |
| `shell.function_status` | PASS |  |
| `shell.stderr_redirect` | PASS |  |
| `shell.quoted_heredoc` | PASS |  |
| `shell.glob_bracket` | PASS |  |
| `shell.cmdsub_strip_newlines` | PASS |  |
| `shell.cd_home` | PASS |  |
| `shell.pwd_builtin` | PASS |  |
| `shell.colon_status` | PASS |  |
| `shell.exit_default_status` | PASS |  |
| `shell.command_bypass_function` | PASS |  |
| `shell.getopts_short` | PASS |  |
| `shell.readonly_guard` | PASS |  |
| `shell.test_file_ops` | PASS |  |
| `shell.pipeline_negate` | PASS |  |
| `shell.and_or_shortcircuit` | PASS |  |
| `shell.while_break_continue` | PASS |  |

### utilities (79 probes)

| Probe | Result | Detail |
| --- | --- | --- |
| `utilities.cat` | PASS |  |
| `utilities.cp` | PASS |  |
| `utilities.mv` | PASS |  |
| `utilities.rm` | PASS |  |
| `utilities.mkdir_rmdir` | PASS |  |
| `utilities.ln` | PASS |  |
| `utilities.chmod` | PASS |  |
| `utilities.expr` | PASS |  |
| `utilities.wc` | PASS |  |
| `utilities.head` | PASS |  |
| `utilities.tail` | PASS |  |
| `utilities.sort` | PASS |  |
| `utilities.uniq` | PASS |  |
| `utilities.tr` | PASS |  |
| `utilities.cut` | PASS |  |
| `utilities.paste` | PASS |  |
| `utilities.sed` | PASS |  |
| `utilities.grep_basic` | PASS |  |
| `utilities.grep_extended` | PASS |  |
| `utilities.find` | PASS |  |
| `utilities.xargs` | PASS |  |
| `utilities.basename` | PASS |  |
| `utilities.dirname` | PASS |  |
| `utilities.date` | PASS |  |
| `utilities.pwd` | PASS |  |
| `utilities.id` | PASS |  |
| `utilities.getconf` | PASS |  |
| `utilities.locale` | PASS |  |
| `utilities.mkfifo` | PASS |  |
| `utilities.tee` | PASS |  |
| `utilities.touch` | PASS |  |
| `utilities.printf` | PASS |  |
| `utilities.awk` | PASS |  |
| `utilities.cmp` | PASS |  |
| `utilities.diff` | PASS |  |
| `utilities.od` | PASS |  |
| `utilities.sleep` | PASS |  |
| `utilities.env` | PASS |  |
| `utilities.cat_u` | UNSUPPORTED |  |
| `utilities.cp_f` | UNSUPPORTED |  |
| `utilities.mv_f` | UNSUPPORTED |  |
| `utilities.rm_f` | PASS |  |
| `utilities.mkdir_p` | UNSUPPORTED |  |
| `utilities.ln_f` | PASS |  |
| `utilities.ln_s` | PASS |  |
| `utilities.chmod_mode` | PASS |  |
| `utilities.expr_ops` | PASS |  |
| `utilities.wc_flags` | PASS |  |
| `utilities.head_tail_n` | PASS |  |
| `utilities.tail_c` | PASS |  |
| `utilities.sort_nr` | PASS |  |
| `utilities.uniq_c` | PASS |  |
| `utilities.uniq_d` | PASS |  |
| `utilities.tr_d` | PASS |  |
| `utilities.tr_s` | PASS |  |
| `utilities.cut_options` | PASS |  |
| `utilities.paste_sd` | PASS |  |
| `utilities.sed_n_p` | PASS |  |
| `utilities.sed_global` | PASS |  |
| `utilities.grep_c_v` | PASS |  |
| `utilities.grep_nix` | PASS |  |
| `utilities.grep_q` | PASS |  |
| `utilities.grep_fixed` | PASS |  |
| `utilities.find_type` | PASS |  |
| `utilities.xargs_n` | PASS |  |
| `utilities.basename_suffix` | PASS |  |
| `utilities.date_format` | PASS |  |
| `utilities.id_flags` | PASS |  |
| `utilities.getconf_value` | PASS |  |
| `utilities.mkfifo_mode` | UNSUPPORTED |  |
| `utilities.tee_a` | PASS |  |
| `utilities.touch_c` | UNSUPPORTED |  |
| `utilities.printf_s` | PASS |  |
| `utilities.awk_field_sep` | PASS |  |
| `utilities.cmp_s` | PASS |  |
| `utilities.diff_q` | PASS |  |
| `utilities.od_flags` | PASS |  |
| `utilities.sleep_zero` | PASS |  |
| `utilities.env_i` | PASS |  |

### sus (19 probes)

| Probe | Result | Detail |
| --- | --- | --- |
| `sus.c99_stdint` | PASS | binary exit 0 |
| `sus.clock_abstime` | PASS | binary exit 0 |
| `sus.clock_monotonic` | PASS | binary exit 0 |
| `sus.ctype_locale` | PASS | binary exit 0 |
| `sus.dl_errors` | PASS | binary exit 0 |
| `sus.dl_flags` | PASS | binary exit 0 |
| `sus.dlopen` | PASS | binary exit 0 |
| `sus.iconv_test` | PASS | binary exit 0 |
| `sus.locale` | PASS | binary exit 0 |
| `sus.locale_conv` | PASS | binary exit 0 |
| `sus.locale_data` | PASS | binary exit 0 |
| `sus.nanosleep_sem` | PASS | binary exit 0 |
| `sus.realtime` | PASS | binary exit 0 |
| `sus.rt_timers` | PASS | binary exit 0 |
| `sus.time_epoch` | PASS | binary exit 0 |
| `sus.timer_one_shot` | PASS | binary exit 0 |
| `sus.timer_sigev_none` | PASS | binary exit 0 |
| `sus.unistd_access` | PASS | binary exit 0 |
| `sus.wide_char` | PASS | binary exit 0 |

### xsi (1 probes)

| Probe | Result | Detail |
| --- | --- | --- |
| `xsi.xsi_headers` | PASS | binary exit 0 |

### historical (10 probes)

| Probe | Result | Detail |
| --- | --- | --- |
| `historical.v7_sh` | PASS |  |
| `historical.v7_ed` | PASS |  |
| `historical.v7_sort` | PASS |  |
| `historical.v7_grep` | PASS |  |
| `historical.v7_sed` | PASS |  |
| `historical.v7_awk` | PASS |  |
| `historical.v7_cc` | PASS |  |
| `historical.v7_make` | PASS |  |
| `historical.v7_ar` | PASS |  |
| `historical.v7_csh` | PASS |  |

### applications (1 probes)

| Probe | Result | Detail |
| --- | --- | --- |
| `applications.conf_wc` | PASS | binary exit 0 |

## 5. Certification-readiness assessment

The expanded suite now measures 284 probes across POSIX APIs, error semantics, utility options and edge cases. ReUnix passes 272/284 (95.77% of all probes, 97.84% of executed probes). That is strong engineering evidence for the probed subset, but it is **not** POSIX or UNIX certification: these are project-authored probes, not an authorized test suite (VSX-PCTS2016/VSC-PCTS2016), and the remaining kernel gaps (poll hangup, AF_UNIX datagram socketpair, negative-pgid kill, non-blocking wait, PTY termios/job-control ioctls) plus historical utility option gaps are real conformance deficiencies. No certification claim is made.
