/* ReUnix project code; not part of original AT&T Unix.
 * Minimal GDBus session-bus probe for the SVR4.2 (UnixWare 1.0) guest.
 * Built with -g and without stripping so the fault address and stack words
 * printed by the SIGSEGV handler can be resolved against the linked symbol
 * table on the host. */
#include <gio/gio.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static void put_hex(char **out, uint32_t value)
{
    static const char digits[] = "0123456789abcdef";
    int i;

    for (i = 7; i >= 0; i--)
        *(*out)++ = digits[(value >> (i * 4)) & 0xfU];
}

static void put_str(char **out, const char *text)
{
    while (*text != '\0')
        *(*out)++ = *text++;
}

static void report(const char *label, uint32_t value)
{
    char buf[96];
    char *p = buf;

    put_str(&p, "REUNIX_GDBUS_");
    put_str(&p, label);
    put_str(&p, "=0x");
    put_hex(&p, value);
    put_str(&p, "\n");
    (void)write(1, buf, (size_t)(p - buf));
}

static void crash_handler(int sig)
{
    uint32_t *ebp = NULL;
    uint32_t *sp = NULL;
    uint32_t *frame;
    uint32_t *p;
    int i;

    report("SIGNAL", (uint32_t)sig);
    __asm__ volatile("movl %%ebp, %0" : "=r"(ebp));
    __asm__ volatile("movl %%esp, %0" : "=r"(sp));
    report("HANDLER_EBP", (uint32_t)(uintptr_t)ebp);
    report("HANDLER_ESP", (uint32_t)(uintptr_t)sp);
    frame = ebp;
    for (i = 0; i < 16 && frame != NULL; i++) {
        uint32_t next = frame[0];
        report("FRAME_BP", (uint32_t)(uintptr_t)frame);
        report("FRAME_RA", frame[1]);
        if (next <= (uint32_t)(uintptr_t)frame || next >= 0xff000000U ||
            (next & 3U) != 0U)
            break;
        frame = (uint32_t *)(uintptr_t)next;
    }
    p = sp;
    if (p != NULL) {
        for (i = 0; i < 160; i++)
            report("STACK", p[i]);
    }
    _exit(139);
}

int main(void)
{
    GError *error = NULL;
    GDBusConnection *connection;

    signal(SIGSEGV, crash_handler);
    signal(SIGBUS, crash_handler);
    signal(SIGILL, crash_handler);
    signal(SIGABRT, crash_handler);
    printf("REUNIX_GDBUS_PROBE_START\n");
    fflush(stdout);
    connection = g_bus_get_sync(G_BUS_TYPE_SESSION, NULL, &error);
    printf("REUNIX_GDBUS_PROBE conn=%p error=%s\n",
           (void *)connection, error != NULL ? error->message : "(none)");
    fflush(stdout);
    if (connection != NULL)
        g_object_unref(connection);
    if (error != NULL)
        g_error_free(error);
    printf("REUNIX_GDBUS_PROBE_DONE\n");
    fflush(stdout);
    return 0;
}
