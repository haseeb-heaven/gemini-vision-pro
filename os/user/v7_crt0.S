/* ReUnix project code; not part of original Research Unix V7. */

.text
.globl start
.globl environ
.extern main
.extern v7_exit

start:
    fninit
    cld
    mov (%esp), %ecx            /* argc */
    lea 4(%esp), %ebx           /* argv */
    lea 4(%ebx, %ecx, 4), %eax  /* envp */
    mov %eax, environ
    push %eax
    push %ebx
    push %ecx
    /* run .init_array constructors (upstream GLib/GObject register initializers) */
    mov $__init_array_start, %esi
    mov $__init_array_end, %edi
1:
    cmp %edi, %esi
    jae 2f
    call *(%esi)
    add $4, %esi
    jmp 1b
2:
    pop %ecx
    pop %ebx
    pop %eax
    push %eax
    push %ebx
    push %ecx
    call main
    add $12, %esp
    push %eax
    call v7_exit
    hlt

.comm environ, 4, 4
