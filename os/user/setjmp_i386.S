/* ReUnix project code; not part of original Research Unix V7. */
/* i386 setjmp/longjmp for the ReUnix freestanding C11 libc. */
.text
.globl setjmp
.globl _setjmp
setjmp:
_setjmp:
    mov 4(%esp), %eax
    mov %ebx, 0(%eax)
    mov %esi, 4(%eax)
    mov %edi, 8(%eax)
    mov %ebp, 12(%eax)
    lea 4(%esp), %ecx
    mov %ecx, 16(%eax)
    mov (%esp), %ecx
    mov %ecx, 20(%eax)
    xor %eax, %eax
    ret

.globl longjmp
.globl _longjmp
longjmp:
_longjmp:
    mov 4(%esp), %ecx
    mov 8(%esp), %eax
    test %eax, %eax
    jnz 1f
    mov $1, %eax
1:
    mov 0(%ecx), %ebx
    mov 4(%ecx), %esi
    mov 8(%ecx), %edi
    mov 12(%ecx), %ebp
    mov 16(%ecx), %edx
    mov 20(%ecx), %ecx
    mov %edx, %esp
    jmp *%ecx
