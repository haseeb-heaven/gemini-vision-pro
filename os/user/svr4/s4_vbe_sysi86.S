/* ReUnix project code; not part of original Research Unix V7. */
.text
.globl reunix_s4_sysi86
reunix_s4_sysi86:
    movl $50, %eax
    lcall $0x7, $0
    jc cerror
    ret
