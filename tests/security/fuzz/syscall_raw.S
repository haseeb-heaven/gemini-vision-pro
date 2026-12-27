/* ReUnix project code; not part of original Research Unix V7.
 * Raw V7 syscall trampoline for adversarial argument tests (#574).
 * The kernel reads syscall arguments starting at user esp+4, so the
 * trampoline pushes the arguments before the int instruction. */

.text
.globl raw_syscall4
.type raw_syscall4, @function
raw_syscall4:
    push %ebp
    push %ebx
    mov 12(%esp), %eax
    push 28(%esp)
    push 24(%esp)
    push 20(%esp)
    push 16(%esp)
    call 9f
    jc 8f
    add $16, %esp
    pop %ebx
    pop %ebp
    ret
8:
    mov %eax, v7_errno
    mov $-1, %eax
    add $16, %esp
    pop %ebx
    pop %ebp
    ret
9:
    int $0x30
    ret
