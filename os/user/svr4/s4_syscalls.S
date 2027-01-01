/* ReUnix project code; not part of original Research Unix V7. */
/*
 * AT&T System V Release 4.2 (UnixWare 1.0) i386 syscall backend.
 *
 * Same C-facing symbol names as the V7/x86 kernel backend
 * (os/user/v7_syscalls.S) so the ReUnix C11 userland library can be linked
 * against an AT&T SVR4.2 target.  Syscall numbers and the `lcall $0x7,$0`
 * gate match the USL SVR4.2 source tree (vendor/sysv/usl-svr42,
 * i386/uts/svc/syscall.h, i386/lib/libc/i386/sys/*.s).
 */

.text
.globl v7_errno
.globl cerror

cerror:
    cmp $91, %eax
    jne 1f
    mov $4, %eax
1:
    mov %eax, v7_errno
    mov $-1, %eax
    ret

.macro S4_SYSCALL name, num
.globl \name
\name:
    mov $\num, %eax
    lcall $0x7, $0
    jc cerror
    ret
.endm

.macro S4_UNSUPPORTED name
.globl \name
\name:
    mov $38, %eax
    mov %eax, v7_errno
    mov $-1, %eax
    ret
.endm

S4_SYSCALL v7_exit, 1
S4_SYSCALL v7_fork, 2
S4_SYSCALL v7_read, 3
S4_SYSCALL v7_getdents, 81
S4_SYSCALL v7_write, 4
S4_SYSCALL v7_open, 5
S4_SYSCALL v7_close, 6
S4_SYSCALL v7_creat, 8
S4_SYSCALL v7_link, 9
S4_SYSCALL v7_unlink, 10
S4_SYSCALL v7_chdir, 12
S4_SYSCALL v7_time, 13
S4_SYSCALL v7_mknod, 14
S4_SYSCALL v7_chmod, 15
S4_SYSCALL v7_chown, 16
S4_SYSCALL v7_brk, 17
S4_SYSCALL v7_stat, 18
S4_SYSCALL v7_lseek, 19
S4_SYSCALL v7_getpid, 20
S4_SYSCALL v7_mount, 21
S4_SYSCALL v7_umount, 22
S4_SYSCALL v7_setuid, 23
S4_SYSCALL v7_getuid, 24
S4_SYSCALL v7_fstat, 28
S4_SYSCALL v7_nice, 34
S4_SYSCALL v7_kill, 37
S4_SYSCALL v7_dup, 41
/* SVR4.2 pipe(2) returns the read end in %eax and the write end in %edx. */
.globl v7_pipe
v7_pipe:
    pushl %ebx
    movl 8(%esp), %ebx
    movl $42, %eax
    lcall $0x7, $0
    jc 1f
    movl %eax, (%ebx)
    movl %edx, 4(%ebx)
    xorl %eax, %eax
    popl %ebx
    ret
1:
    popl %ebx
    jmp cerror
S4_SYSCALL v7_setgid, 46
S4_SYSCALL v7_getgid, 47
S4_SYSCALL v7_signal, 48
S4_SYSCALL v7_ioctl, 54
S4_SYSCALL v7_execve, 59
S4_SYSCALL v7_umask, 60
S4_SYSCALL v7_chroot, 61
S4_SYSCALL v7_fcntl, 62
S4_SYSCALL v7_rmdir, 79
S4_SYSCALL v7_mkdir, 80
S4_SYSCALL v7_poll, 87
S4_SYSCALL v7_lstat, 88
S4_SYSCALL v7_symlink, 89
S4_SYSCALL v7_readlink, 90
S4_SYSCALL v7_sigprocmask, 95
S4_SYSCALL v7_times, 43
S4_SYSCALL v7_statvfs, 103
S4_SYSCALL v7_s4_mmap_syscall, 115
S4_SYSCALL v7_s4_mprotect_syscall, 116
S4_SYSCALL v7_s4_munmap_syscall, 117
S4_SYSCALL v7_fchdir, 120
S4_SYSCALL v7_readv, 121
S4_SYSCALL v7_writev, 122
S4_SYSCALL v7_setrlimit, 128
S4_SYSCALL v7_getrlimit, 129
S4_SYSCALL v7_lchown, 130
S4_SYSCALL v7_rename, 134
S4_SYSCALL v7_uname, 135
S4_SYSCALL v7_access, 33
S4_SYSCALL v7_alarm, 27
S4_SYSCALL v7_pause, 29
S4_SYSCALL v7_utime, 30
S4_SYSCALL v7_setgroups, 91
S4_SYSCALL v7_getgroups, 92
S4_SYSCALL v7_fchmod, 93
S4_SYSCALL v7_fchown, 94
S4_SYSCALL v7_waitsys, 107

/*
 * SVR4.2 wait(2) returns the reaped pid in %eax and the status word in %edx.
 * Store the status word through the C status pointer like the V7 backend.
 */
.globl v7_wait
v7_wait:
    mov $7, %eax
    lcall $0x7, $0
    jc cerror
    mov 4(%esp), %ecx
    jecxz 1f
    mov %edx, (%ecx)
1:
    ret

/*
 * SVR4.2 has no waitpid syscall.  Keep the V7 waitpid contract over wait(2):
 * a positive pid reaps children until that pid exits, pid <= 0 accepts the
 * next child, and the status word is written to the caller's pointer.
 */
.globl v7_waitpid
v7_waitpid:
    push %ebx
    push %esi
    mov 12(%esp), %ebx
    mov 16(%esp), %esi
1:
    mov $7, %eax
    lcall $0x7, $0
    jc 2f
    test %ebx, %ebx
    jle 3f
    cmp %ebx, %eax
    jne 1b
3:
    test %esi, %esi
    jz 4f
    mov %edx, (%esi)
4:
    pop %esi
    pop %ebx
    ret
2:
    pop %esi
    pop %ebx
    jmp cerror

/* pgrpsys(39, subcode, ...) wrappers */
.globl v7_getpgrp
v7_getpgrp:
    push $0
    mov $39, %eax
    lcall $0x7, $0
    add $4, %esp
    jc cerror
    ret

.globl v7_setpgid
v7_setpgid:
    mov $39, %eax
    lcall $0x7, $0
    jc cerror
    ret

.globl v7_setsid
v7_setsid:
    push $3
    mov $39, %eax
    lcall $0x7, $0
    add $4, %esp
    jc cerror
    ret

/*
 * dup2 via fcntl F_DUPFD (SVR4.2 has no dup2 syscall).
 * F_DUPFD returns the lowest free descriptor >= arg, so close newfd first
 * to make F_DUPFD land exactly on it; otherwise fd 0/1/2 are never replaced.
 * Call v7_close/v7_fcntl normally so the kernel sees a real C stack frame.
 */
.globl v7_dup2
v7_dup2:
    push %ebx
    push %esi
    mov 12(%esp), %ebx
    mov 16(%esp), %esi
    cmp %ebx, %esi
    je 2f
    push %esi
    call v7_close
    add $4, %esp
    push %esi
    push $0
    push %ebx
    call v7_fcntl
    add $12, %esp
    cmp %esi, %eax
    je 1f
    cmp $-1, %eax
    je 1f
    push %eax
    call v7_close
    add $4, %esp
    mov $24, %eax
    mov %eax, v7_errno
    mov $-1, %eax
1:
    pop %esi
    pop %ebx
    ret
2:
    mov %esi, %eax
    pop %esi
    pop %ebx
    ret

S4_SYSCALL v7_getmsg, 85
S4_SYSCALL v7_putmsg, 86
S4_UNSUPPORTED v7_ipccall
S4_UNSUPPORTED v7_setprio

/* The V7/ReUnix W5 multiplex syscall has no SVR4.2 counterpart. */
S4_UNSUPPORTED v7_w5sys

/* SVR4.2 has no realtime clock syscall; clock_gettime() falls back to gettimeofday(). */
S4_UNSUPPORTED v7_rtcall

S4_SYSCALL v7_sync, 36
/* No SVR4.2 thread tick scheduler: user-space threads run cooperatively. */
S4_UNSUPPORTED v7_thrtick
S4_SYSCALL v7_stime, 25

/*
 * SVR4.2 has no futex.  v7_futex(op, addr, val) keeps the V7 futex contract:
 * WAIT (0) blocks while *addr == val, WAKE (1) is a no-op because waiters poll.
 * The wait sleeps 1 ms per turn with poll(2) so a contended mutex does not burn
 * the single CPU.
 */
.globl v7_futex
v7_futex:
    push %ebx
    push %esi
    mov 12(%esp), %ebx
    mov 16(%esp), %esi
    mov 20(%esp), %ecx
    test %esi, %esi
    jnz 3f
1:
    cmp (%ebx), %ecx
    jne 2f
    push $1
    push $0
    push $0
    mov $87, %eax
    lcall $0x7, $0
    add $12, %esp
    jmp 1b
2:
3:
    xor %eax, %eax
    pop %esi
    pop %ebx
    ret

.comm v7_errno, 4, 4
.comm v7_par_uid, 4, 4
