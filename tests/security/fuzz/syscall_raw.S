/* ReUnix project code; not part of original Research Unix V7.
 * Raw V7 syscall trampoline for adversarial argument tests (#574).
 * The kernel reads syscall arguments from user esp+4, so the trampoline
 * lays out [esp]=padding, [esp+4]=a0, [esp+8]=a1, [esp+12]=a2, [esp+16]=a3
 * before the int instruction. */

.text
.globl raw_syscall4
.type raw_syscall4, @function
raw_syscall4:
    push %ebx
    push %esi
    mov 12(%esp), %eax
    mov 16(%esp), %ebx
    mov 20(%esp), %ecx
    mov 24(%esp), %edx
    mov 28(%esp), %esi
    push $0
    push %esi
    push %edx
    push %ecx
    push %ebx
    push $0
    int $0x30
    jc 8f
    add $24, %esp
    pop %esi
    pop %ebx
    ret
8:
    mov %eax, v7_errno
    mov $-1, %eax
    add $24, %esp
    pop %esi
    pop %ebx
    ret
