/* ReUnix project code; not part of original Research Unix V7. */

.text
.globl v7_errno
.globl v7_par_uid
.globl cerror

cerror:
    mov %eax, v7_errno
    mov $-1, %eax
    ret

.macro V7_SYSCALL name, num
.globl \name
\name:
    mov $\num, %eax
    int $0x30
    jc cerror
    ret
.endm

V7_SYSCALL v7_exit, 1
V7_SYSCALL v7_read, 3
V7_SYSCALL v7_write, 4
V7_SYSCALL v7_open, 5
V7_SYSCALL v7_close, 6
V7_SYSCALL v7_creat, 8
V7_SYSCALL v7_link, 9
V7_SYSCALL v7_unlink, 10
V7_SYSCALL v7_chdir, 12
V7_SYSCALL v7_time, 13
V7_SYSCALL v7_sync, 36
V7_SYSCALL v7_mknod, 14
V7_SYSCALL v7_chmod, 15
V7_SYSCALL v7_chown, 16
V7_SYSCALL v7_stat, 18
V7_SYSCALL v7_lseek, 19
V7_SYSCALL v7_getpid, 20
V7_SYSCALL v7_setuid, 23
V7_SYSCALL v7_setgid, 46
V7_SYSCALL v7_getuid, 24
V7_SYSCALL v7_getgid, 47
V7_SYSCALL v7_fstat, 28
V7_SYSCALL v7_kill, 37
V7_SYSCALL v7_dup, 41
V7_SYSCALL v7_mount, 21
V7_SYSCALL v7_umount, 22
V7_SYSCALL v7_chroot, 61
V7_SYSCALL v7_execve, 59
V7_SYSCALL v7_setprio, 62
V7_SYSCALL v7_mmap_raw, 49
V7_SYSCALL v7_munmap, 50
V7_SYSCALL v7_mprotect, 57
V7_SYSCALL v7_socketcall, 58
V7_SYSCALL v7_poll, 45
V7_SYSCALL v7_futex, 63
.lcomm v7_sig_handlers, 68

.globl v7_signal
v7_signal:
    mov 4(%esp), %eax
    mov 8(%esp), %ecx
    cmp $1, %eax
    jl 1f
    cmp $17, %eax
    jge 1f
    cmp $9, %eax
    je 1f
    cmp $1, %ecx
    jg 2f
    movl $0, v7_sig_handlers(,%eax,4)
    jmp 1f
2:
    mov %ecx, v7_sig_handlers(,%eax,4)
    mov $v7_sig_dispatch, %ecx
    or $0x40000000, %ecx
1:
    mov %ecx, 8(%esp)
    mov $48, %eax
    int $0x30
    jc cerror
    ret

/* Kernel passes the signal number on the stack for flagged dispatchers.
 * Handlers installed through the raw syscall get the historical frame
 * with only a return address so their plain ret restores the stack. */
v7_sig_dispatch:
    pushf
    push %edx
    push %ecx
    push %eax
    mov 20(%esp), %eax
    mov v7_sig_handlers(,%eax,4), %ecx
    test %ecx, %ecx
    jz 1f
    push %eax
    call *%ecx
    add $4, %esp
1:
    pop %eax
    pop %ecx
    pop %edx
    popf
    ret $4
V7_SYSCALL v7_getpgrp, 64
V7_SYSCALL v7_setpgid, 65
V7_SYSCALL v7_setsid, 66
V7_SYSCALL v7_sigprocmask, 67
V7_SYSCALL v7_fcntl, 68
V7_SYSCALL v7_symlink, 69
V7_SYSCALL v7_ipccall, 70
V7_SYSCALL v7_readlink, 71
V7_SYSCALL v7_lstat, 72
V7_SYSCALL v7_stime, 25
V7_SYSCALL v7_alarm, 27
V7_SYSCALL v7_pause, 29
V7_SYSCALL v7_utime, 30
V7_SYSCALL v7_w5sys, 73
V7_SYSCALL v7_umask, 60
V7_SYSCALL v7_thrtick, 74
V7_SYSCALL v7_rtcall, 75
V7_SYSCALL v7_setgroups, 76
V7_SYSCALL v7_getgroups, 77

.globl v7_waitpid
v7_waitpid:
    mov $78, %eax
    int $0x30
    jc cerror
    mov 8(%esp), %ecx
    jecxz 1f
    mov %edx, (%ecx)
1:
    ret

/* V7 dup2 encoding: syscall 41 with fd|0100 and the target descriptor. */
.globl v7_dup2
v7_dup2:
    mov $41, %eax
    mov 4(%esp), %ecx
    or $0100, %ecx
    mov %ecx, 4(%esp)
    int $0x30
    jc cerror
    ret

/*
 * V7 fork() returns to int+2 in the child process and int+4 in the parent.
 * The 2-byte short jmp right after int $0x30 is required by the kernel ABI.
 */
.globl v7_fork
v7_fork:
    mov $2, %eax
    int $0x30
    jmp 1f
    jnc 2f
    jmp cerror
1:
    mov %eax, v7_par_uid
    xor %eax, %eax
2:
    ret

.globl v7_wait
v7_wait:
    mov $7, %eax
    int $0x30
    jc cerror
    mov 4(%esp), %ecx
    jecxz 1f
    mov %edx, (%ecx)
1:
    ret

.globl v7_brk
v7_brk:
    mov $17, %eax
    int $0x30
    jc cerror
    xor %eax, %eax
    ret

.globl v7_pipe
v7_pipe:
    mov $42, %eax
    int $0x30
    jc cerror
    mov 4(%esp), %ecx
    mov %eax, (%ecx)
    mov %edx, 4(%ecx)
    xor %eax, %eax
    ret

.globl v7_ioctl
v7_ioctl:
    mov $54, %eax
    int $0x30
    jc cerror
    xor %eax, %eax
    ret

.comm v7_errno, 4, 4
.comm v7_par_uid, 4, 4
