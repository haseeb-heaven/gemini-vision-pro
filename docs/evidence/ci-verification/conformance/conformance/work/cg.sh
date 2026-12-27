PATH=/usr/bin:/bin
export PATH
echo "===CONF_GUEST_BEGIN==="
echo "CONF_BEGIN applications.conf_wc"
/usr/bin/cf01
echo "CONF_END applications.conf_wc $?"
echo "CONF_BEGIN filesystem.chmod_stat"
/usr/bin/cf02
echo "CONF_END filesystem.chmod_stat $?"
echo "CONF_BEGIN filesystem.dir_ops"
/usr/bin/cf03
echo "CONF_END filesystem.dir_ops $?"
echo "CONF_BEGIN filesystem.dup2"
/usr/bin/cf04
echo "CONF_END filesystem.dup2 $?"
echo "CONF_BEGIN filesystem.fcntl_lock"
/usr/bin/cf05
echo "CONF_END filesystem.fcntl_lock $?"
echo "CONF_BEGIN filesystem.fifo"
/usr/bin/cf06
echo "CONF_END filesystem.fifo $?"
echo "CONF_BEGIN filesystem.file_io"
/usr/bin/cf07
echo "CONF_END filesystem.file_io $?"
echo "CONF_BEGIN filesystem.hardlink"
/usr/bin/cf08
echo "CONF_END filesystem.hardlink $?"
echo "CONF_BEGIN filesystem.path_semantics"
/usr/bin/cf09
echo "CONF_END filesystem.path_semantics $?"
echo "CONF_BEGIN filesystem.rmdir_getcwd"
/usr/bin/cf10
echo "CONF_END filesystem.rmdir_getcwd $?"
echo "CONF_BEGIN filesystem.stat_fstat"
/usr/bin/cf11
echo "CONF_END filesystem.stat_fstat $?"
echo "CONF_BEGIN filesystem.symlink"
/usr/bin/cf12
echo "CONF_END filesystem.symlink $?"
echo "CONF_BEGIN ipc.pipe_io"
/usr/bin/cf13
echo "CONF_END ipc.pipe_io $?"
echo "CONF_BEGIN ipc.poll_semantics"
/usr/bin/cf14
echo "CONF_END ipc.poll_semantics $?"
echo "CONF_BEGIN ipc.select_compat"
/usr/bin/cf15
echo "CONF_END ipc.select_compat $?"
echo "CONF_BEGIN ipc.sysv_ipc"
/usr/bin/cf16
echo "CONF_END ipc.sysv_ipc $?"
echo "CONF_BEGIN ipc.unix_bind_connect"
/usr/bin/cf17
echo "CONF_END ipc.unix_bind_connect $?"
echo "CONF_BEGIN ipc.unix_socketpair"
/usr/bin/cf18
echo "CONF_END ipc.unix_socketpair $?"
echo "CONF_BEGIN memory.malloc_basic"
/usr/bin/cf19
echo "CONF_END memory.malloc_basic $?"
echo "CONF_BEGIN memory.mmap_anon"
/usr/bin/cf20
echo "CONF_END memory.mmap_anon $?"
echo "CONF_BEGIN memory.mprotect"
/usr/bin/cf21
echo "CONF_END memory.mprotect $?"
echo "CONF_BEGIN memory.shared_mmap"
/usr/bin/cf22
echo "CONF_END memory.shared_mmap $?"
echo "CONF_BEGIN memory.sysv_shm"
/usr/bin/cf23
echo "CONF_END memory.sysv_shm $?"
echo "CONF_BEGIN networking.getaddrinfo"
/usr/bin/cf24
echo "CONF_END networking.getaddrinfo $?"
echo "CONF_BEGIN networking.inet_addr"
/usr/bin/cf25
echo "CONF_END networking.inet_addr $?"
echo "CONF_BEGIN networking.tcp_loopback"
/usr/bin/cf26
echo "CONF_END networking.tcp_loopback $?"
echo "CONF_BEGIN networking.udp_loopback"
/usr/bin/cf27
echo "CONF_END networking.udp_loopback $?"
echo "CONF_BEGIN process.env_getenv"
/usr/bin/cf28
echo "CONF_END process.env_getenv $?"
echo "CONF_BEGIN process.env_mutation"
/usr/bin/cf29
echo "CONF_END process.env_mutation $?"
echo "CONF_BEGIN process.execve"
/usr/bin/cf30
echo "CONF_END process.execve $?"
echo "CONF_BEGIN process.fd_inherit"
/usr/bin/cf31
echo "CONF_END process.fd_inherit $?"
echo "CONF_BEGIN process.fork_wait"
/usr/bin/cf32
echo "CONF_END process.fork_wait $?"
echo "CONF_BEGIN process.kill_signal"
/usr/bin/cf33
echo "CONF_END process.kill_signal $?"
echo "CONF_BEGIN process.pgroups_sessions"
/usr/bin/cf34
echo "CONF_END process.pgroups_sessions $?"
echo "CONF_BEGIN process.signal_api"
/usr/bin/cf35
echo "CONF_END process.signal_api $?"
echo "CONF_BEGIN sus.c99_stdint"
/usr/bin/cf36
echo "CONF_END sus.c99_stdint $?"
echo "CONF_BEGIN sus.dlopen"
/usr/bin/cf37
echo "CONF_END sus.dlopen $?"
echo "CONF_BEGIN sus.locale"
/usr/bin/cf38
echo "CONF_END sus.locale $?"
echo "CONF_BEGIN sus.realtime"
/usr/bin/cf39
echo "CONF_END sus.realtime $?"
echo "CONF_BEGIN sus.unistd_access"
/usr/bin/cf40
echo "CONF_END sus.unistd_access $?"
echo "CONF_BEGIN sus.wide_char"
/usr/bin/cf41
echo "CONF_END sus.wide_char $?"
echo "CONF_BEGIN terminal.job_control"
/usr/bin/cf42
echo "CONF_END terminal.job_control $?"
echo "CONF_BEGIN terminal.posix_openpt"
/usr/bin/cf43
echo "CONF_END terminal.posix_openpt $?"
echo "CONF_BEGIN terminal.pty_devices"
/usr/bin/cf44
echo "CONF_END terminal.pty_devices $?"
echo "CONF_BEGIN terminal.termios_api"
/usr/bin/cf45
echo "CONF_END terminal.termios_api $?"
echo "CONF_BEGIN threads.condvar"
/usr/bin/cf46
echo "CONF_END threads.condvar $?"
echo "CONF_BEGIN threads.mutex"
/usr/bin/cf47
echo "CONF_END threads.mutex $?"
echo "CONF_BEGIN threads.pthread_create"
/usr/bin/cf48
echo "CONF_END threads.pthread_create $?"
echo "CONF_BEGIN threads.pthread_preempt"
/usr/bin/cf49
echo "CONF_END threads.pthread_preempt $?"
echo "CONF_BEGIN threads.rwlock"
/usr/bin/cf50
echo "CONF_END threads.rwlock $?"
echo "CONF_BEGIN threads.tls"
/usr/bin/cf51
echo "CONF_END threads.tls $?"
echo "CONF_BEGIN xsi.xsi_headers"
/usr/bin/cf52
echo "CONF_END xsi.xsi_headers $?"
/bin/sh /cgsh.sh
/bin/sh /cgut.sh
/bin/sh /cghi.sh
echo "===CONF_GUEST_END==="
