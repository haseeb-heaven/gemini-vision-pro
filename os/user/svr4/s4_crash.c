/* ReUnix project code; not part of original AT&T Unix. */
/*
 * SVR4.2 crash reporter: installs fatal-signal handlers that print the
 * signal, the handler-entry stack pointer/frame pointer and a stack word
 * dump to stderr (redirected to /work/<component>.log by the session
 * autostart), then exit with 128 + signal.  Used to capture crash context
 * for GTK session components in the UnixWare 1.0 guest where no debugger
 * is available.
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <signal.h>
#include <unistd.h>
#include <v7_sys.h>

static char *cr_put_str(char *p, const char *s)
{
    while (*s)
        *p++ = *s++;
    return p;
}

static char *cr_put_dec(char *p, unsigned long v)
{
    char tmp[12];
    int n = 0;

    if (v == 0) {
        *p++ = '0';
        return p;
    }
    while (v != 0 && n < 12) {
        tmp[n++] = (char)('0' + (v % 10UL));
        v /= 10UL;
    }
    while (n > 0)
        *p++ = tmp[--n];
    return p;
}

static char *cr_put_hex(char *p, unsigned long v)
{
    static const char digits[] = "0123456789abcdef";
    int shift;

    for (shift = 28; shift >= 0; shift -= 4)
        *p++ = digits[(v >> shift) & 0xfUL];
    return p;
}

void reunix_crash_report(int sig, unsigned long sp, unsigned long bp)
{
    char line[128];
    char *p;
    unsigned long *words;
    int i;
    int j;

    p = cr_put_str(line, "REUNIX_CRASH sig=");
    p = cr_put_dec(p, sig < 0 ? 0UL : (unsigned long)sig);
    p = cr_put_str(p, " esp=0x");
    p = cr_put_hex(p, sp);
    p = cr_put_str(p, " ebp=0x");
    p = cr_put_hex(p, bp);
    p = cr_put_str(p, "\n");
    v7_write(2, line, (size_t)(p - line));

    /* Walk the frame-pointer chain (when the compiler kept one). */
    if (bp >= sp && bp - sp < 0x40000UL && (bp & 3UL) == 0) {
        unsigned long *frame = (unsigned long *)bp;
        int depth = 0;

        for (depth = 0; depth < 12; depth++) {
            unsigned long next = frame[0];
            unsigned long ret = frame[1];
            p = cr_put_str(line, "REUNIX_FRAME ");
            p = cr_put_dec(p, (unsigned long)depth);
            p = cr_put_str(p, " ebp=0x");
            p = cr_put_hex(p, (unsigned long)(uintptr_t)frame);
            p = cr_put_str(p, " ret=0x");
            p = cr_put_hex(p, ret);
            p = cr_put_str(p, "\n");
            v7_write(2, line, (size_t)(p - line));
            if (next <= (unsigned long)(uintptr_t)frame || next - (unsigned long)(uintptr_t)frame > 0x40000UL)
                break;
            frame = (unsigned long *)next;
        }
    }

    /* Raw stack dump: 256 words from the handler-entry stack pointer. */
    words = (unsigned long *)sp;
    for (i = 0; i < 256; i += 8) {
        p = cr_put_str(line, "REUNIX_STACK ");
        p = cr_put_hex(p, (unsigned long)(uintptr_t)(words + i));
        p = cr_put_str(p, ":");
        for (j = 0; j < 8; j++) {
            *p++ = ' ';
            p = cr_put_hex(p, words[i + j]);
            if (p - line > 104)
                break;
        }
        *p++ = '\n';
        v7_write(2, line, (size_t)(p - line));
    }
    v7_exit(128 + (sig & 0x7f));
}

unsigned char reunix_crash_stack[16384] __attribute__((aligned(16)));

void __attribute__((naked)) reunix_crash_tramp(void)
{
    __asm__ volatile(
        "movl %esp, %eax\n\t"
        "movl %ebp, %ecx\n\t"
        "movl 4(%esp), %edx\n\t"
        "movl $reunix_crash_stack, %esp\n\t"
        "addl $16384, %esp\n\t"
        "pushl %ecx\n\t"
        "pushl %eax\n\t"
        "pushl %edx\n\t"
        "call reunix_crash_report\n\t"
        "1:\thlt\n\t"
        "jmp 1b\n\t"
    );
}

void __attribute__((constructor)) reunix_crash_init(void)
{
    int sigs[6] = { 4, 5, 6, 8, 10, 11 };
    int i;

    for (i = 0; i < 6; i++)
        v7_signal(sigs[i], (int)(intptr_t)&reunix_crash_tramp);
}
