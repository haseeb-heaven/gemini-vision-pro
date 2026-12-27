/* ReUnix project code; not part of original Research Unix V7. */
/* Raw syscall entry points for the kernel boundary fuzz probe.
 *
 * The V7 kernel reads syscall arguments starting at the word after the
 * caller's return address.  These stubs put the requested arguments in
 * exactly that position while selecting the syscall number in %eax. */

.text
.globl raw_sys0
.globl raw_sys3
.globl raw_sys4

/* int raw_sys0(int num) */
raw_sys0:
    movl 4(%esp), %eax
    int $0x30
    jc cerror
    ret

/* int raw_sys3(int a0, int a1, int a2, int num) */
raw_sys3:
    movl 16(%esp), %eax
    int $0x30
    jc cerror
    ret

/* int raw_sys4(int a0, int a1, int a2, int a3, int num) */
raw_sys4:
    movl 20(%esp), %eax
    int $0x30
    jc cerror
    ret
