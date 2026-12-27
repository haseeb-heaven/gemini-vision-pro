# ReUnix Conformance Test Results

Engineering test-suite measurement only; not an official Open Group certification result.

| Field | Value |
| --- | --- |
| commit | dc804da5eb87bb0df73b79554dfa1cee2c9279b6 |
| image | build-x86/reunix-v10-0.2.2-x86.img |
| image_sha256 | febeec01410e9c941d55eb3333fa31ea4d32890cb7a4be8fc39e86fddaaf9904 |
| qemu | QEMU emulator version 11.2.0 |
| target | ReUnix IA-32 V7 guest (QEMU pc, 1024 MiB, headless serial) |
| suite | tests/conformance (reunix-conformance-1) |

## Summary

| Status | Count |
| --- | --- |
| PASS | 137 |
| FAIL | 0 |
| UNSUPPORTED | 0 |
| NOT_RUN | 0 |
| Total | 137 |

Pass rate: 137/137 (100.00%) of executed and build-classified checks.

## By category

| Category | PASS | FAIL | UNSUPPORTED | NOT_RUN |
| --- | --- | --- | --- | --- |
| applications | 1 | 0 | 0 | 0 |
| filesystem | 11 | 0 | 0 | 0 |
| historical | 10 | 0 | 0 | 0 |
| ipc | 6 | 0 | 0 | 0 |
| memory | 5 | 0 | 0 | 0 |
| networking | 4 | 0 | 0 | 0 |
| process | 8 | 0 | 0 | 0 |
| shell | 34 | 0 | 0 | 0 |
| sus | 9 | 0 | 0 | 0 |
| terminal | 4 | 0 | 0 | 0 |
| threads | 6 | 0 | 0 | 0 |
| utilities | 38 | 0 | 0 | 0 |
| xsi | 1 | 0 | 0 | 0 |

## Results

| Test | Category | Status | Detail |
| --- | --- | --- | --- |
| applications.conf_wc | applications | PASS | binary exit 0 |
| filesystem.chmod_stat | filesystem | PASS | binary exit 0 |
| filesystem.dir_ops | filesystem | PASS | binary exit 0 |
| filesystem.dup2 | filesystem | PASS | binary exit 0 |
| filesystem.fcntl_lock | filesystem | PASS | binary exit 0 |
| filesystem.fifo | filesystem | PASS | binary exit 0 |
| filesystem.file_io | filesystem | PASS | binary exit 0 |
| filesystem.hardlink | filesystem | PASS | binary exit 0 |
| filesystem.path_semantics | filesystem | PASS | binary exit 0 |
| filesystem.rmdir_getcwd | filesystem | PASS | binary exit 0 |
| filesystem.stat_fstat | filesystem | PASS | binary exit 0 |
| filesystem.symlink | filesystem | PASS | binary exit 0 |
| ipc.pipe_io | ipc | PASS | binary exit 0 |
| ipc.poll_semantics | ipc | PASS | binary exit 0 |
| ipc.select_compat | ipc | PASS | binary exit 0 |
| ipc.sysv_ipc | ipc | PASS | binary exit 0 |
| ipc.unix_bind_connect | ipc | PASS | binary exit 0 |
| ipc.unix_socketpair | ipc | PASS | binary exit 0 |
| memory.malloc_basic | memory | PASS | binary exit 0 |
| memory.mmap_anon | memory | PASS | binary exit 0 |
| memory.mprotect | memory | PASS | binary exit 0 |
| memory.shared_mmap | memory | PASS | binary exit 0 |
| memory.sysv_shm | memory | PASS | binary exit 0 |
| networking.getaddrinfo | networking | PASS | binary exit 0 |
| networking.inet_addr | networking | PASS | binary exit 0 |
| networking.tcp_loopback | networking | PASS | binary exit 0 |
| networking.udp_loopback | networking | PASS | binary exit 0 |
| process.env_getenv | process | PASS | binary exit 0 |
| process.env_mutation | process | PASS | binary exit 0 |
| process.execve | process | PASS | binary exit 0 |
| process.fd_inherit | process | PASS | binary exit 0 |
| process.fork_wait | process | PASS | binary exit 0 |
| process.kill_signal | process | PASS | binary exit 0 |
| process.pgroups_sessions | process | PASS | binary exit 0 |
| process.signal_api | process | PASS | binary exit 0 |
| sus.c99_stdint | sus | PASS | binary exit 0 |
| sus.dlopen | sus | PASS | binary exit 0 |
| sus.iconv_test | sus | PASS | binary exit 0 |
| sus.locale | sus | PASS | binary exit 0 |
| sus.locale_data | sus | PASS | binary exit 0 |
| sus.realtime | sus | PASS | binary exit 0 |
| sus.rt_timers | sus | PASS | binary exit 0 |
| sus.unistd_access | sus | PASS | binary exit 0 |
| sus.wide_char | sus | PASS | binary exit 0 |
| terminal.job_control | terminal | PASS | binary exit 0 |
| terminal.posix_openpt | terminal | PASS | binary exit 0 |
| terminal.pty_devices | terminal | PASS | binary exit 0 |
| terminal.termios_api | terminal | PASS | binary exit 0 |
| threads.condvar | threads | PASS | binary exit 0 |
| threads.mutex | threads | PASS | binary exit 0 |
| threads.pthread_create | threads | PASS | binary exit 0 |
| threads.pthread_preempt | threads | PASS | binary exit 0 |
| threads.rwlock | threads | PASS | binary exit 0 |
| threads.tls | threads | PASS | binary exit 0 |
| xsi.xsi_headers | xsi | PASS | binary exit 0 |
| shell.backtick_substitution | shell | PASS |  |
| shell.dollar_paren_substitution | shell | PASS |  |
| shell.arithmetic_expansion | shell | PASS |  |
| shell.parameter_default | shell | PASS |  |
| shell.parameter_length | shell | PASS |  |
| shell.parameter_strip_prefix | shell | PASS |  |
| shell.parameter_strip_suffix | shell | PASS |  |
| shell.positional_params | shell | PASS |  |
| shell.functions | shell | PASS |  |
| shell.case_statement | shell | PASS |  |
| shell.while_loop | shell | PASS |  |
| shell.set_e | shell | PASS |  |
| shell.read_builtin | shell | PASS |  |
| shell.redirection | shell | PASS |  |
| shell.trap_exit | shell | PASS |  |
| shell.export_env | shell | PASS |  |
| shell.command_builtin | shell | PASS |  |
| shell.dot_source | shell | PASS |  |
| shell.exit_status | shell | PASS |  |
| shell.false_exit | shell | PASS |  |
| shell.quoting | shell | PASS |  |
| shell.printf_builtin | shell | PASS |  |
| shell.test_builtin | shell | PASS |  |
| shell.heredoc | shell | PASS |  |
| shell.pipeline_status | shell | PASS |  |
| shell.umask_builtin | shell | PASS |  |
| shell.special_params | shell | PASS |  |
| shell.noclobber | shell | PASS |  |
| shell.function_arguments | shell | PASS |  |
| shell.nested_substitution | shell | PASS |  |
| shell.arithmetic_variables | shell | PASS |  |
| shell.parameter_assign_default | shell | PASS |  |
| shell.glob_expansion | shell | PASS |  |
| shell.subshell_isolation | shell | PASS |  |
| utilities.cat | utilities | PASS |  |
| utilities.cp | utilities | PASS |  |
| utilities.mv | utilities | PASS |  |
| utilities.rm | utilities | PASS |  |
| utilities.mkdir_rmdir | utilities | PASS |  |
| utilities.ln | utilities | PASS |  |
| utilities.chmod | utilities | PASS |  |
| utilities.expr | utilities | PASS |  |
| utilities.wc | utilities | PASS |  |
| utilities.head | utilities | PASS |  |
| utilities.tail | utilities | PASS |  |
| utilities.sort | utilities | PASS |  |
| utilities.uniq | utilities | PASS |  |
| utilities.tr | utilities | PASS |  |
| utilities.cut | utilities | PASS |  |
| utilities.paste | utilities | PASS |  |
| utilities.sed | utilities | PASS |  |
| utilities.grep_basic | utilities | PASS |  |
| utilities.grep_extended | utilities | PASS |  |
| utilities.find | utilities | PASS |  |
| utilities.xargs | utilities | PASS |  |
| utilities.basename | utilities | PASS |  |
| utilities.dirname | utilities | PASS |  |
| utilities.date | utilities | PASS |  |
| utilities.pwd | utilities | PASS |  |
| utilities.id | utilities | PASS |  |
| utilities.getconf | utilities | PASS |  |
| utilities.locale | utilities | PASS |  |
| utilities.mkfifo | utilities | PASS |  |
| utilities.tee | utilities | PASS |  |
| utilities.touch | utilities | PASS |  |
| utilities.printf | utilities | PASS |  |
| utilities.awk | utilities | PASS |  |
| utilities.cmp | utilities | PASS |  |
| utilities.diff | utilities | PASS |  |
| utilities.od | utilities | PASS |  |
| utilities.sleep | utilities | PASS |  |
| utilities.env | utilities | PASS |  |
| historical.v7_sh | historical | PASS |  |
| historical.v7_ed | historical | PASS |  |
| historical.v7_sort | historical | PASS |  |
| historical.v7_grep | historical | PASS |  |
| historical.v7_sed | historical | PASS |  |
| historical.v7_awk | historical | PASS |  |
| historical.v7_cc | historical | PASS |  |
| historical.v7_make | historical | PASS |  |
| historical.v7_ar | historical | PASS |  |
| historical.v7_csh | historical | PASS |  |
