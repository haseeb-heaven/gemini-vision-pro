# ReUnix Conformance Test Results

Engineering test-suite measurement only; not an official Open Group certification result.

| Field | Value |
| --- | --- |
| commit | 67217fb9b8f1800d68b6a47af4512f9a83788e5c |
| image | build-x86/reunix-v10-0.2.2-x86.img |
| image_sha256 | 575c66362f066f973e58a46f3d1f3a06f970337211d74d16015ddc087417b6eb |
| qemu | QEMU emulator version 11.2.0 |
| target | ReUnix IA-32 V7 guest (QEMU pc, 1024 MiB, headless serial) |
| suite | tests/conformance (reunix-conformance-1) |

## Summary

| Status | Count |
| --- | --- |
| PASS | 272 |
| FAIL | 6 |
| UNSUPPORTED | 6 |
| NOT_RUN | 0 |
| Total | 284 |

Pass rate: 272/284 (95.77%) of executed and build-classified checks.

## By category

| Category | PASS | FAIL | UNSUPPORTED | NOT_RUN |
| --- | --- | --- | --- | --- |
| applications | 1 | 0 | 0 | 0 |
| filesystem | 25 | 0 | 0 | 0 |
| historical | 10 | 0 | 0 | 0 |
| ipc | 16 | 2 | 0 | 0 |
| memory | 5 | 0 | 0 | 0 |
| networking | 4 | 0 | 0 | 0 |
| process | 19 | 2 | 0 | 0 |
| shell | 80 | 0 | 0 | 0 |
| sus | 19 | 0 | 0 | 0 |
| terminal | 5 | 2 | 0 | 0 |
| threads | 14 | 0 | 0 | 0 |
| utilities | 73 | 0 | 6 | 0 |
| xsi | 1 | 0 | 0 | 0 |

## Results

| Test | Category | Status | Detail |
| --- | --- | --- | --- |
| applications.conf_wc | applications | PASS | binary exit 0 |
| filesystem.chdir_errors | filesystem | PASS | binary exit 0 |
| filesystem.chmod_fchmod | filesystem | PASS | binary exit 0 |
| filesystem.chmod_stat | filesystem | PASS | binary exit 0 |
| filesystem.dir_ops | filesystem | PASS | binary exit 0 |
| filesystem.dir_stream | filesystem | PASS | binary exit 0 |
| filesystem.dup2 | filesystem | PASS | binary exit 0 |
| filesystem.error_semantics | filesystem | PASS | binary exit 0 |
| filesystem.fcntl_lock | filesystem | PASS | binary exit 0 |
| filesystem.fifo | filesystem | PASS | binary exit 0 |
| filesystem.file_io | filesystem | PASS | binary exit 0 |
| filesystem.hardlink | filesystem | PASS | binary exit 0 |
| filesystem.link_errors | filesystem | PASS | binary exit 0 |
| filesystem.mkdir_errno | filesystem | PASS | binary exit 0 |
| filesystem.open_trunc | filesystem | PASS | binary exit 0 |
| filesystem.path_errors | filesystem | PASS | binary exit 0 |
| filesystem.path_semantics | filesystem | PASS | binary exit 0 |
| filesystem.rename_sem | filesystem | PASS | binary exit 0 |
| filesystem.rmdir_getcwd | filesystem | PASS | binary exit 0 |
| filesystem.stat_fstat | filesystem | PASS | binary exit 0 |
| filesystem.statvfs_basic | filesystem | PASS | binary exit 0 |
| filesystem.symlink | filesystem | PASS | binary exit 0 |
| filesystem.symlink_loop | filesystem | PASS | binary exit 0 |
| filesystem.truncate_sem | filesystem | PASS | binary exit 0 |
| filesystem.utime_test | filesystem | PASS | binary exit 0 |
| filesystem.write_read_only | filesystem | PASS | binary exit 0 |
| ipc.pipe_io | ipc | PASS | binary exit 0 |
| ipc.pipe_nonblock | ipc | PASS | binary exit 0 |
| ipc.pipe_sigpipe | ipc | PASS | binary exit 0 |
| ipc.poll_hup | ipc | FAIL | FAIL poll closed writer -> POLLHUP (errno=0) |
| ipc.poll_out | ipc | PASS | binary exit 0 |
| ipc.poll_semantics | ipc | PASS | binary exit 0 |
| ipc.select_compat | ipc | PASS | binary exit 0 |
| ipc.select_ready | ipc | PASS | binary exit 0 |
| ipc.sendmsg_iovec | ipc | PASS | binary exit 0 |
| ipc.socket_errors | ipc | PASS | binary exit 0 |
| ipc.sockname_pair | ipc | PASS | binary exit 0 |
| ipc.sysv_ipc | ipc | PASS | binary exit 0 |
| ipc.sysv_msg_roundtrip | ipc | PASS | binary exit 0 |
| ipc.sysv_sem_ops | ipc | PASS | binary exit 0 |
| ipc.sysv_shm_shared | ipc | PASS | binary exit 0 |
| ipc.unix_bind_connect | ipc | PASS | binary exit 0 |
| ipc.unix_dgram_pair | ipc | FAIL | FAIL socketpair DGRAM (errno=22) |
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
| process.alarm_signal | process | PASS | binary exit 0 |
| process.dup_fcntl | process | PASS | binary exit 0 |
| process.env_getenv | process | PASS | binary exit 0 |
| process.env_mutation | process | PASS | binary exit 0 |
| process.env_semantics | process | PASS | binary exit 0 |
| process.exec_errors | process | PASS | binary exit 0 |
| process.execve | process | PASS | binary exit 0 |
| process.fd_cloexec | process | PASS | binary exit 0 |
| process.fd_inherit | process | PASS | binary exit 0 |
| process.fork_wait | process | PASS | binary exit 0 |
| process.kill_signal | process | PASS | binary exit 0 |
| process.pgid_negkill | process | FAIL | FAIL kill negative pgid (errno=3) |
| process.pgroups_sessions | process | PASS | binary exit 0 |
| process.setsid_session | process | PASS | binary exit 0 |
| process.sig_cross | process | PASS | binary exit 0 |
| process.sig_ignore | process | PASS | binary exit 0 |
| process.sig_mask_pending | process | PASS | binary exit 0 |
| process.signal_api | process | PASS | binary exit 0 |
| process.umask_create | process | PASS | binary exit 0 |
| process.wait_any | process | PASS | binary exit 0 |
| process.wait_nohang | process | FAIL | FAIL waitpid WNOHANG on live child returns 0 (errno=0) |
| sus.c99_stdint | sus | PASS | binary exit 0 |
| sus.clock_abstime | sus | PASS | binary exit 0 |
| sus.clock_monotonic | sus | PASS | binary exit 0 |
| sus.ctype_locale | sus | PASS | binary exit 0 |
| sus.dl_errors | sus | PASS | binary exit 0 |
| sus.dl_flags | sus | PASS | binary exit 0 |
| sus.dlopen | sus | PASS | binary exit 0 |
| sus.iconv_test | sus | PASS | binary exit 0 |
| sus.locale | sus | PASS | binary exit 0 |
| sus.locale_conv | sus | PASS | binary exit 0 |
| sus.locale_data | sus | PASS | binary exit 0 |
| sus.nanosleep_sem | sus | PASS | binary exit 0 |
| sus.realtime | sus | PASS | binary exit 0 |
| sus.rt_timers | sus | PASS | binary exit 0 |
| sus.time_epoch | sus | PASS | binary exit 0 |
| sus.timer_one_shot | sus | PASS | binary exit 0 |
| sus.timer_sigev_none | sus | PASS | binary exit 0 |
| sus.unistd_access | sus | PASS | binary exit 0 |
| sus.wide_char | sus | PASS | binary exit 0 |
| terminal.isatty_pty | terminal | FAIL | FAIL tcsetpgrp pty (errno=25) |
| terminal.job_control | terminal | PASS | binary exit 0 |
| terminal.posix_openpt | terminal | PASS | binary exit 0 |
| terminal.pty_devices | terminal | PASS | binary exit 0 |
| terminal.pty_open_data | terminal | PASS | binary exit 0 |
| terminal.termios_api | terminal | PASS | binary exit 0 |
| terminal.termios_roundtrip | terminal | FAIL | FAIL tcgetattr pty slave (errno=25) |
| threads.condvar | threads | PASS | binary exit 0 |
| threads.mutex | threads | PASS | binary exit 0 |
| threads.pthread_attr_sem | threads | PASS | binary exit 0 |
| threads.pthread_cond_timed | threads | PASS | binary exit 0 |
| threads.pthread_create | threads | PASS | binary exit 0 |
| threads.pthread_key_del | threads | PASS | binary exit 0 |
| threads.pthread_preempt | threads | PASS | binary exit 0 |
| threads.pthread_recursive | threads | PASS | binary exit 0 |
| threads.pthread_return | threads | PASS | binary exit 0 |
| threads.pthread_rwlock_try | threads | PASS | binary exit 0 |
| threads.pthread_self_once | threads | PASS | binary exit 0 |
| threads.pthread_trylock | threads | PASS | binary exit 0 |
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
| shell.until_loop | shell | PASS |  |
| shell.for_positional | shell | PASS |  |
| shell.dollar_at_spaces | shell | PASS |  |
| shell.dollar_star_ifs | shell | PASS |  |
| shell.ifs_splitting | shell | PASS |  |
| shell.param_alt | shell | PASS |  |
| shell.param_remove_largest_prefix | shell | PASS |  |
| shell.param_remove_largest_suffix | shell | PASS |  |
| shell.param_error | shell | PASS |  |
| shell.read_raw | shell | PASS |  |
| shell.read_rest | shell | PASS |  |
| shell.read_eof | shell | PASS |  |
| shell.printf_width | shell | PASS |  |
| shell.printf_strings | shell | PASS |  |
| shell.command_not_found | shell | PASS |  |
| shell.background_wait | shell | PASS |  |
| shell.wait_status | shell | PASS |  |
| shell.trap_term | shell | PASS |  |
| shell.nounset | shell | PASS |  |
| shell.shift_overflow | shell | PASS |  |
| shell.set_clear | shell | PASS |  |
| shell.arithmetic_precedence | shell | PASS |  |
| shell.arithmetic_compare | shell | PASS |  |
| shell.case_alternation | shell | PASS |  |
| shell.for_list | shell | PASS |  |
| shell.brace_group_env | shell | PASS |  |
| shell.subshell_exit | shell | PASS |  |
| shell.noclobber_override | shell | PASS |  |
| shell.export_unset | shell | PASS |  |
| shell.local_scope | shell | PASS |  |
| shell.function_status | shell | PASS |  |
| shell.stderr_redirect | shell | PASS |  |
| shell.quoted_heredoc | shell | PASS |  |
| shell.glob_bracket | shell | PASS |  |
| shell.cmdsub_strip_newlines | shell | PASS |  |
| shell.cd_home | shell | PASS |  |
| shell.pwd_builtin | shell | PASS |  |
| shell.colon_status | shell | PASS |  |
| shell.exit_default_status | shell | PASS |  |
| shell.command_bypass_function | shell | PASS |  |
| shell.getopts_short | shell | PASS |  |
| shell.readonly_guard | shell | PASS |  |
| shell.test_file_ops | shell | PASS |  |
| shell.pipeline_negate | shell | PASS |  |
| shell.and_or_shortcircuit | shell | PASS |  |
| shell.while_break_continue | shell | PASS |  |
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
| utilities.cat_u | utilities | UNSUPPORTED |  |
| utilities.cp_f | utilities | UNSUPPORTED |  |
| utilities.mv_f | utilities | UNSUPPORTED |  |
| utilities.rm_f | utilities | PASS |  |
| utilities.mkdir_p | utilities | UNSUPPORTED |  |
| utilities.ln_f | utilities | PASS |  |
| utilities.ln_s | utilities | PASS |  |
| utilities.chmod_mode | utilities | PASS |  |
| utilities.expr_ops | utilities | PASS |  |
| utilities.wc_flags | utilities | PASS |  |
| utilities.head_tail_n | utilities | PASS |  |
| utilities.tail_c | utilities | PASS |  |
| utilities.sort_nr | utilities | PASS |  |
| utilities.uniq_c | utilities | PASS |  |
| utilities.uniq_d | utilities | PASS |  |
| utilities.tr_d | utilities | PASS |  |
| utilities.tr_s | utilities | PASS |  |
| utilities.cut_options | utilities | PASS |  |
| utilities.paste_sd | utilities | PASS |  |
| utilities.sed_n_p | utilities | PASS |  |
| utilities.sed_global | utilities | PASS |  |
| utilities.grep_c_v | utilities | PASS |  |
| utilities.grep_nix | utilities | PASS |  |
| utilities.grep_q | utilities | PASS |  |
| utilities.grep_fixed | utilities | PASS |  |
| utilities.find_type | utilities | PASS |  |
| utilities.xargs_n | utilities | PASS |  |
| utilities.basename_suffix | utilities | PASS |  |
| utilities.date_format | utilities | PASS |  |
| utilities.id_flags | utilities | PASS |  |
| utilities.getconf_value | utilities | PASS |  |
| utilities.mkfifo_mode | utilities | UNSUPPORTED |  |
| utilities.tee_a | utilities | PASS |  |
| utilities.touch_c | utilities | UNSUPPORTED |  |
| utilities.printf_s | utilities | PASS |  |
| utilities.awk_field_sep | utilities | PASS |  |
| utilities.cmp_s | utilities | PASS |  |
| utilities.diff_q | utilities | PASS |  |
| utilities.od_flags | utilities | PASS |  |
| utilities.sleep_zero | utilities | PASS |  |
| utilities.env_i | utilities | PASS |  |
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
