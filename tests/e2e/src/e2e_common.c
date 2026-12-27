/* ReUnix project code; not part of original AT&T Unix. */
/* Host-side C11 driver shared by the ReUnix QEMU end-to-end suites. */

#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE

#include "e2e_common.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static long now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long)ts.tv_sec * 1000L + ts.tv_nsec / 1000000L;
}

void e2e_sleep_ms(int ms) {
    struct timespec req;
    req.tv_sec = ms / 1000;
    req.tv_nsec = (long)(ms % 1000) * 1000000L;
    nanosleep(&req, NULL);
}

int e2e_file_exists(const char *path) {
    struct stat st;
    return stat(path, &st) == 0;
}

int e2e_file_contains(const char *path, const char *needle) {
    FILE *fh = fopen(path, "rb");
    char buf[8192];
    size_t n;
    if (fh == NULL) {
        return 0;
    }
    while ((n = fread(buf, 1, sizeof(buf) - 1U, fh)) > 0) {
        buf[n] = '\0';
        if (strstr(buf, needle) != NULL) {
            fclose(fh);
            return 1;
        }
    }
    fclose(fh);
    return 0;
}

int e2e_init(e2e *ctx, const char *os_name, const char *workdir, const char *evidence,
             const char *log_path) {
    char checks_path[E2E_PATH_CAP];

    memset(ctx, 0, sizeof(*ctx));
    ctx->serial_fd = -1;
    ctx->monitor_fd = -1;
    ctx->telnet_fd = -1;
    ctx->qemu_pid = -1;
    (void)os_name;
    snprintf(ctx->workdir, sizeof(ctx->workdir), "%s", workdir);
    snprintf(ctx->evidence, sizeof(ctx->evidence), "%s", evidence);
    (void)mkdir(ctx->evidence, 0750);
    if (log_path != NULL) {
        ctx->log = fopen(log_path, "w");
    }
    snprintf(checks_path, sizeof(checks_path), "%s/%s.checks.tsv", evidence, os_name);
    ctx->checks = fopen(checks_path, "w");
    if (ctx->checks == NULL) {
        fprintf(stderr, "e2e: cannot open %s\n", checks_path);
        return 0;
    }
    return 1;
}

void e2e_log(e2e *ctx, const char *line) {
    if (ctx->log != NULL) {
        fprintf(ctx->log, "%s\n", line);
        fflush(ctx->log);
    }
}

void e2e_logf(e2e *ctx, const char *fmt, ...) { /* NOSONAR */
    char buf[4096];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap); /* NOSONAR */
    va_end(ap);
    e2e_log(ctx, buf);
}

void e2e_check(e2e *ctx, const char *name, int ok, const char *detail) {
    ctx->total++;
    if (!ok) {
        ctx->failures++;
    }
    printf("CHECK %s %s%s%s\n", ok ? "PASS" : "FAIL", name, (detail != NULL && detail[0] != '\0') ? " - " : "",
           (detail != NULL && detail[0] != '\0') ? detail : "");
    fflush(stdout);
    if (ctx->checks != NULL) {
        fprintf(ctx->checks, "%s\t%s\t%s\n", ok ? "PASS" : "FAIL", name,
                detail != NULL ? detail : "");
        fflush(ctx->checks);
    }
    e2e_logf(ctx, "CHECK %s %s - %s", ok ? "PASS" : "FAIL", name, detail != NULL ? detail : "");
}

int e2e_finish(e2e *ctx) {
    if (ctx->checks != NULL) {
        fclose(ctx->checks);
        ctx->checks = NULL;
    }
    if (ctx->log != NULL) {
        fclose(ctx->log);
        ctx->log = NULL;
    }
    return ctx->failures == 0 ? 0 : 1;
}

void e2e_close_fd(int *fd) {
    if (*fd >= 0) {
        close(*fd);
        *fd = -1;
    }
}

static int connect_unix_once(const char *path, int timeout_ms) {
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    struct sockaddr_un addr;
    int flags;
    if (fd < 0) {
        return -1;
    }
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", path);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    flags = fcntl(fd, F_GETFL, 0);
    if (flags >= 0) {
        fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    }
    (void)timeout_ms;
    return fd;
}

int e2e_unix_connect(const e2e *ctx, const char *path, int timeout_ms) {
    (void)ctx;
    long end = now_ms() + timeout_ms;
    while (now_ms() < end) {
        int fd = connect_unix_once(path, timeout_ms);
        if (fd >= 0) {
            return fd;
        }
        e2e_sleep_ms(100);
    }
    return -1;
}

static int try_tcp_connect(int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in addr;
    if (fd < 0) {
        return -1;
    }
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    addr.sin_addr.s_addr = htonl(0x7f000001U);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    {
        int flags = fcntl(fd, F_GETFL, 0);
        if (flags >= 0) {
            fcntl(fd, F_SETFL, flags | O_NONBLOCK);
        }
    }
    return fd;
}

int e2e_tcp_connect(const e2e *ctx, int port, int timeout_ms) {
    long end = now_ms() + timeout_ms;
    (void)ctx;
    while (now_ms() < end) {
        int fd = try_tcp_connect(port);
        if (fd >= 0) {
            return fd;
        }
        e2e_sleep_ms(150);
    }
    return -1;
}

static int write_all(int fd, const char *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, buf + off, len - off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                e2e_sleep_ms(10);
                continue;
            }
            return 0;
        }
        off += (size_t)n;
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* QEMU monitor                                                        */
/* ------------------------------------------------------------------ */

static int monitor_read_some(e2e *ctx, int timeout_ms) {
    struct pollfd pfd;
    char tmp[1024];
    int rc;
    if (ctx->monitor_fd < 0) {
        return 0;
    }
    pfd.fd = ctx->monitor_fd;
    pfd.events = POLLIN;
    rc = poll(&pfd, 1, timeout_ms);
    if (rc <= 0) {
        return 0;
    }
    {
        ssize_t n = read(ctx->monitor_fd, tmp, sizeof(tmp));
        if (n <= 0) {
            return 0;
        }
        {
            size_t cur = strlen(ctx->monitor_buf);
            size_t take = (size_t)n;
            if (cur + take >= sizeof(ctx->monitor_buf) - 1U) {
                cur = 0;
            }
            memcpy(ctx->monitor_buf + cur, tmp, take);
            cur += take;
            ctx->monitor_buf[cur] = '\0';
        }
    }
    return 1;
}

static int monitor_wait_prompt(e2e *ctx, int timeout_ms) {
    long end = now_ms() + timeout_ms;
    while (now_ms() < end) {
        if (strstr(ctx->monitor_buf, "(qemu) ") != NULL) {
            return 1;
        }
        (void)monitor_read_some(ctx, 100);
    }
    return strstr(ctx->monitor_buf, "(qemu) ") != NULL;
}

int e2e_monitor_open(e2e *ctx, const char *path) {
    ctx->monitor_fd = e2e_unix_connect(ctx, path, 10000);
    if (ctx->monitor_fd < 0) {
        return 0;
    }
    ctx->monitor_buf[0] = '\0';
    return monitor_wait_prompt(ctx, 3000);
}

int e2e_monitor_cmd(e2e *ctx, const char *cmd) {
    char line[1024];
    size_t len;
    if (ctx->monitor_fd < 0) {
        return 0;
    }
    /* Consume stale output and send the command. */
    while (monitor_read_some(ctx, 10)) {
        /* drain */
    }
    ctx->monitor_buf[0] = '\0';
    snprintf(line, sizeof(line), "%s\n", cmd);
    len = strlen(line);
    if (!write_all(ctx->monitor_fd, line, len)) {
        return 0;
    }
    return monitor_wait_prompt(ctx, 5000);
}

int e2e_key(e2e *ctx, const char *combo) {
    char cmd[256];
    int ok;
    snprintf(cmd, sizeof(cmd), "sendkey %s", combo);
    ok = e2e_monitor_cmd(ctx, cmd);
    e2e_sleep_ms(130);
    return ok;
}

int e2e_type(e2e *ctx, const char *text) {
    const unsigned char *p = (const unsigned char *)text;
    for (; *p != '\0'; p++) {
        char key[32];
        unsigned char c = *p;
        if (c == '\n' || c == '\r') {
            snprintf(key, sizeof(key), "ret");
        } else if (c == '\t') {
            snprintf(key, sizeof(key), "tab");
        } else if (c == ' ') {
            snprintf(key, sizeof(key), "spc");
        } else if (c == '.') {
            snprintf(key, sizeof(key), "dot");
        } else if (c == '/') {
            snprintf(key, sizeof(key), "slash");
        } else if (c == '-') {
            snprintf(key, sizeof(key), "minus");
        } else if (c == '_') {
            snprintf(key, sizeof(key), "shift-minus");
        } else if (c == '=') {
            snprintf(key, sizeof(key), "equal");
        } else if (c == '>') {
            snprintf(key, sizeof(key), "shift-dot");
        } else if (c == ':') {
            snprintf(key, sizeof(key), "shift-semicolon");
        } else if (c == ';') {
            snprintf(key, sizeof(key), "semicolon");
        } else if (c == '\'') {
            snprintf(key, sizeof(key), "apostrophe");
        } else if (c >= 'A' && c <= 'Z') {
            snprintf(key, sizeof(key), "shift-%c", (char)(c - 'A' + 'a'));
        } else if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
            snprintf(key, sizeof(key), "%c", (char)c);
        } else {
            continue;
        }
        if (!e2e_key(ctx, key)) {
            return 0;
        }
    }
    return 1;
}

static int mouse_steps(e2e *ctx, int dx, int dy) {
    while (dx != 0 || dy != 0) {
        char cmd[128];
        int sx;
        int sy;
        if (dx > 100) {
            sx = 100;
        } else if (dx < -100) {
            sx = -100;
        } else {
            sx = dx;
        }
        if (dy > 100) {
            sy = 100;
        } else if (dy < -100) {
            sy = -100;
        } else {
            sy = dy;
        }
        snprintf(cmd, sizeof(cmd), "mouse_move %d %d", sx, sy);
        if (!e2e_monitor_cmd(ctx, cmd)) {
            return 0;
        }
        dx -= sx;
        dy -= sy;
        e2e_sleep_ms(100);
    }
    return 1;
}

int e2e_move_to(e2e *ctx, int x, int y) {
    /* Re-home the relative PS/2 pointer at the top-left corner first so lost
     * packets during a busy redraw cannot accumulate drift across steps. */
    for (int i = 0; i < 18; i++) {
        if (!e2e_monitor_cmd(ctx, "mouse_move -127 -127")) {
            return 0;
        }
        e2e_sleep_ms(60);
    }
    /* Let the guest drain the re-home moves before the target delta is sent:
     * a loaded guest can still be applying the negative re-home delta while
     * the positive target delta arrives. */
    e2e_sleep_ms(400);
    ctx->pointer_x = 0;
    ctx->pointer_y = 0;
    if (!mouse_steps(ctx, x, y)) {
        return 0;
    }
    ctx->pointer_x = x;
    ctx->pointer_y = y;
    e2e_sleep_ms(260);
    return 1;
}

int e2e_click(e2e *ctx, int x, int y) {
    if (!e2e_move_to(ctx, x, y)) {
        return 0;
    }
    if (!e2e_monitor_cmd(ctx, "mouse_button 1")) {
        return 0;
    }
    e2e_sleep_ms(60);
    return e2e_monitor_cmd(ctx, "mouse_button 0");
}

/* Second button press right after e2e_click: re-homing the pointer between
 * clicks would exceed the guest double-click window. */
int e2e_double_click(e2e *ctx, int x, int y) {
    if (!e2e_click(ctx, x, y)) {
        return 0;
    }
    e2e_sleep_ms(120);
    if (!e2e_monitor_cmd(ctx, "mouse_button 1")) {
        return 0;
    }
    e2e_sleep_ms(60);
    return e2e_monitor_cmd(ctx, "mouse_button 0");
}

int e2e_right_click(e2e *ctx, int x, int y) {
    if (!e2e_move_to(ctx, x, y)) {
        return 0;
    }
    if (!e2e_monitor_cmd(ctx, "mouse_button 4")) {
        return 0;
    }
    e2e_sleep_ms(60);
    return e2e_monitor_cmd(ctx, "mouse_button 0");
}

int e2e_write_png(const char *ppm_path, const char *png_path) {
    pid_t pid;
    int status = 0;
    unlink(png_path);
    pid = fork();
    if (pid == 0) {
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            dup2(devnull, 1);
            dup2(devnull, 2);
            close(devnull);
        }
        execlp("sips", "sips", "-s", "format", "png", ppm_path, "--out", png_path, (char *)NULL);
        execlp("convert", "convert", ppm_path, png_path, (char *)NULL);
        execlp("magick", "magick", ppm_path, png_path, (char *)NULL);
        _exit(127);
    }
    if (pid < 0) {
        return 0;
    }
    if (waitpid(pid, &status, 0) < 0) {
        return 0;
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0 && e2e_file_exists(png_path);
}

static int screendump_ok(const char *ppm) {
    struct stat st;
    return e2e_file_exists(ppm) && stat(ppm, &st) == 0 && st.st_size > 1000;
}

int e2e_screendump(e2e *ctx, const char *name, const char *png_dir) {
    char ppm[E2E_PATH_CAP];
    char png[E2E_PATH_CAP];
    char cmd[E2E_PATH_CAP + 64];
    snprintf(ppm, sizeof(ppm), "%s/%s.ppm", ctx->workdir, name);
    unlink(ppm);
    snprintf(cmd, sizeof(cmd), "screendump %s", ppm);
    for (int attempts = 0; attempts < 5; attempts++) {
        if (e2e_monitor_cmd(ctx, cmd)) {
            e2e_sleep_ms(350);
        }
        if (screendump_ok(ppm)) {
            break;
        }
        e2e_sleep_ms(300);
    }
    if (!e2e_file_exists(ppm)) {
        return 0;
    }
    if (png_dir != NULL && png_dir[0] != '\0') {
        snprintf(png, sizeof(png), "%s/%s.png", png_dir, name);
        (void)e2e_write_png(ppm, png);
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* Serial console (V7)                                                 */
/* ------------------------------------------------------------------ */

int e2e_serial_open(e2e *ctx, const char *path, int timeout_ms) {
    ctx->serial_fd = e2e_unix_connect(ctx, path, timeout_ms);
    ctx->serial_len = 0;
    ctx->serial_buf[0] = '\0';
    return ctx->serial_fd >= 0;
}

static int serial_read_some(e2e *ctx, int timeout_ms) {
    struct pollfd pfd;
    char tmp[2048];
    if (ctx->serial_fd < 0) {
        return 0;
    }
    pfd.fd = ctx->serial_fd;
    pfd.events = POLLIN;
    if (poll(&pfd, 1, timeout_ms) <= 0) {
        return 0;
    }
    {
        ssize_t n = read(ctx->serial_fd, tmp, sizeof(tmp));
        if (n <= 0) {
            return 0;
        }
        if (ctx->serial_len + (size_t)n >= sizeof(ctx->serial_buf) - 1U) {
            size_t keep = sizeof(ctx->serial_buf) / 2U;
            memmove(ctx->serial_buf, ctx->serial_buf + (ctx->serial_len - keep), keep);
            ctx->serial_len = keep;
        }
        memcpy(ctx->serial_buf + ctx->serial_len, tmp, (size_t)n);
        ctx->serial_len += (size_t)n;
        ctx->serial_buf[ctx->serial_len] = '\0';
        if (ctx->log != NULL) {
            fwrite(tmp, 1, (size_t)n, ctx->log);
            fflush(ctx->log);
        }
    }
    return 1;
}

void e2e_serial_send(const e2e *ctx, const char *text) {
    if (ctx->serial_fd >= 0) {
        (void)write_all(ctx->serial_fd, text, strlen(text));
    }
}

static void buf_consume(char *buf, size_t *len, size_t n) {
    size_t remain;
    if (n > *len) {
        n = *len;
    }
    if (n > 0) {
        remain = *len - n;
        for (size_t i = 0; i < remain; i++) {
            buf[i] = buf[i + n];
        }
        buf[remain] = '\0';
        *len = remain;
    }
}

/* Find a completed "__E2E_RC__<digit>" marker (the echoed command contains
 * "__E2E_RC__$?", so require a digit after the prefix). */
static int find_rc_marker(const char *buf, size_t len, size_t from, size_t *marker_start,
                          size_t *consume_to) {
    for (size_t i = from; i + 11U <= len; i++) {
        if (strncmp(buf + i, "__E2E_RC__", 10) == 0 && buf[i + 10] >= '0' && buf[i + 10] <= '9') {
            size_t j = i + 10;
            while (j < len && buf[j] != '\n') {
                j++;
            }
            if (j < len) {
                j++;
            } else {
                return 0;
            }
            *marker_start = i;
            *consume_to = j;
            return 1;
        }
    }
    return 0;
}

int e2e_serial_expect(e2e *ctx, const char *needle, int timeout_ms) {
    long end = now_ms() + timeout_ms;
    const char *hit;
    while (now_ms() < end) {
        hit = strstr(ctx->serial_buf, needle);
        if (hit != NULL) {
            buf_consume(ctx->serial_buf, &ctx->serial_len,
                        (size_t)(hit - ctx->serial_buf) + strlen(needle));
            return 1;
        }
        (void)serial_read_some(ctx, 100);
    }
    hit = strstr(ctx->serial_buf, needle);
    if (hit != NULL) {
        buf_consume(ctx->serial_buf, &ctx->serial_len,
                    (size_t)(hit - ctx->serial_buf) + strlen(needle));
        return 1;
    }
    return 0;
}

int e2e_serial_wait_shell(e2e *ctx, int timeout_ms) {
    return e2e_serial_expect(ctx, "# ", timeout_ms);
}

int e2e_serial_shell(e2e *ctx, const char *cmd, char *out, size_t out_cap, int timeout_ms) {
    char line[4096];
    size_t mark = ctx->serial_len;
    long end;
    int found = 0;
    size_t marker_start = 0;
    size_t consume_to = 0;
    e2e_serial_send(ctx, "\n");
    snprintf(line, sizeof(line), "%s; echo __E2E_RC__$?\n", cmd);
    e2e_serial_send(ctx, line);
    end = now_ms() + timeout_ms;
    while (now_ms() < end) {
        (void)serial_read_some(ctx, 100);
        if (ctx->serial_len > mark &&
            find_rc_marker(ctx->serial_buf, ctx->serial_len, mark, &marker_start, &consume_to)) {
            found = 1;
            break;
        }
    }
    if (out != NULL && out_cap > 0) {
        size_t i = 0;
        size_t start = mark;
        size_t stop = found ? marker_start : ctx->serial_len;
        while (start < stop && i + 1U < out_cap) {
            out[i++] = ctx->serial_buf[start++];
        }
        out[i] = '\0';
    }
    if (found) {
        buf_consume(ctx->serial_buf, &ctx->serial_len, consume_to);
    }
    return found;
}

/* ------------------------------------------------------------------ */
/* Telnet console (System V guest)                                     */
/* ------------------------------------------------------------------ */

static void telnet_push(e2e *ctx, unsigned char c) {
    if (ctx->telnet_len + 1U < sizeof(ctx->telnet_buf)) {
        ctx->telnet_buf[ctx->telnet_len++] = (char)c;
        ctx->telnet_buf[ctx->telnet_len] = '\0';
    }
}

static int telnet_process(e2e *ctx, const char *data, size_t n) {
    static int iac_state = 0;
    static unsigned char iac_cmd = 0;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)data[i];
        if (iac_state == 0) {
            if (c == 255) {
                iac_state = 1;
            } else if (c == 0 || (c < 32 && c != '\r' && c != '\n' && c != '\t')) {
                /* Drop NULs/control noise from the telnet/tty stream so the
                 * buffer remains a valid C string for prompt matching. */
                continue;
            } else {
                telnet_push(ctx, c);
            }
            continue;
        }
        if (iac_state == 1) {
            if (c == 255) {
                telnet_push(ctx, 255);
                iac_state = 0;
            } else if (c == 251 || c == 252 || c == 253 || c == 254) {
                iac_cmd = c;
                iac_state = 2;
            } else {
                iac_state = 0;
            }
            continue;
        }
        {
            /* IAC DO/WILL/DONT/WONT option */
            if (iac_cmd == 253 || iac_cmd == 251) {
                unsigned char reply[3];
                reply[0] = 255;
                reply[1] = (iac_cmd == 253) ? 252 : 254;
                reply[2] = c;
                (void)write_all(ctx->telnet_fd, (const char *)reply, 3);
            }
            iac_state = 0;
        }
    }
    return 1;
}

static int telnet_read_some(e2e *ctx, int timeout_ms) {
    struct pollfd pfd;
    char tmp[4096];
    if (ctx->telnet_fd < 0) {
        return 0;
    }
    pfd.fd = ctx->telnet_fd;
    pfd.events = POLLIN;
    if (poll(&pfd, 1, timeout_ms) <= 0) {
        return 0;
    }
    {
        ssize_t n = read(ctx->telnet_fd, tmp, sizeof(tmp));
        if (n <= 0) {
            return 0;
        }
        (void)telnet_process(ctx, tmp, (size_t)n);
        if (ctx->log != NULL) {
            fwrite(tmp, 1, (size_t)n, ctx->log);
            fflush(ctx->log);
        }
    }
    return 1;
}

int e2e_telnet_open(e2e *ctx, int port, int timeout_ms) {
    ctx->telnet_port = port;
    ctx->telnet_fd = e2e_tcp_connect(ctx, port, timeout_ms);
    ctx->telnet_len = 0;
    ctx->telnet_buf[0] = '\0';
    return ctx->telnet_fd >= 0;
}

void e2e_telnet_send(const e2e *ctx, const char *text) {
    if (ctx->telnet_fd >= 0) {
        (void)write_all(ctx->telnet_fd, text, strlen(text));
    }
}

int e2e_telnet_expect(e2e *ctx, const char *needle, int timeout_ms) {
    long end = now_ms() + timeout_ms;
    const char *hit;
    while (now_ms() < end) {
        hit = strstr(ctx->telnet_buf, needle);
        if (hit != NULL) {
            buf_consume(ctx->telnet_buf, &ctx->telnet_len,
                        (size_t)(hit - ctx->telnet_buf) + strlen(needle));
            return 1;
        }
        (void)telnet_read_some(ctx, 100);
    }
    hit = strstr(ctx->telnet_buf, needle);
    if (hit != NULL) {
        buf_consume(ctx->telnet_buf, &ctx->telnet_len,
                    (size_t)(hit - ctx->telnet_buf) + strlen(needle));
        return 1;
    }
    return 0;
}

int e2e_telnet_shell(e2e *ctx, const char *cmd, char *out, size_t out_cap, int timeout_ms) {
    char line[4096];
    size_t mark = ctx->telnet_len;
    long end;
    int found = 0;
    size_t marker_start = 0;
    size_t consume_to = 0;
    e2e_telnet_send(ctx, "\n");
    snprintf(line, sizeof(line), "%s; echo __E2E_RC__$?\n", cmd);
    e2e_telnet_send(ctx, line);
    end = now_ms() + timeout_ms;
    while (now_ms() < end) {
        (void)telnet_read_some(ctx, 100);
        if (ctx->telnet_len > mark &&
            find_rc_marker(ctx->telnet_buf, ctx->telnet_len, mark, &marker_start, &consume_to)) {
            found = 1;
            break;
        }
    }
    if (out != NULL && out_cap > 0) {
        size_t i = 0;
        size_t start = mark;
        size_t stop = found ? marker_start : ctx->telnet_len;
        while (start < stop && i + 1U < out_cap) {
            out[i++] = ctx->telnet_buf[start++];
        }
        out[i] = '\0';
    }
    if (found) {
        buf_consume(ctx->telnet_buf, &ctx->telnet_len, consume_to);
    }
    return found;
}

int e2e_telnet_login(e2e *ctx) {
    int got_prompt = 0;
    for (int attempt = 0; attempt < 10; attempt++) {
        if (ctx->telnet_fd < 0) {
            e2e_telnet_open(ctx, ctx->telnet_port, 10000);
        }
        if (ctx->telnet_fd >= 0) {
            e2e_telnet_send(ctx, "\n");
            if (e2e_telnet_expect(ctx, "login:", 12000)) {
                got_prompt = 1;
                break;
            }
        }
        e2e_close_fd(&ctx->telnet_fd);
        ctx->telnet_len = 0;
        ctx->telnet_buf[0] = '\0';
        e2e_sleep_ms(2000);
    }
    if (!got_prompt) {
        return 0;
    }
    e2e_telnet_send(ctx, "user\n");
    if (!e2e_telnet_expect(ctx, "Password:", 20000)) {
        return 0;
    }
    e2e_telnet_send(ctx, "user\n");
    if (!e2e_telnet_expect(ctx, "$ ", 20000)) {
        if (!e2e_telnet_expect(ctx, "(y/n)?", 20000)) {
            return 0;
        }
        e2e_telnet_send(ctx, "n\n");
        if (!e2e_telnet_expect(ctx, "$ ", 15000)) {
            return 0;
        }
    }
    e2e_telnet_send(ctx, "su -\n");
    if (!e2e_telnet_expect(ctx, "Password:", 20000)) {
        return 0;
    }
    e2e_telnet_send(ctx, "root\n");
    if (!e2e_telnet_expect(ctx, "# ", 20000)) {
        if (!e2e_telnet_expect(ctx, "(y/n)?", 5000)) {
            return 0;
        }
        e2e_telnet_send(ctx, "n\n");
        if (!e2e_telnet_expect(ctx, "# ", 10000)) {
            return 0;
        }
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* QEMU process                                                        */
/* ------------------------------------------------------------------ */

int e2e_spawn_qemu(e2e *ctx, char *const argv[]) {
    char qlog[E2E_PATH_CAP];
    pid_t pid;
    snprintf(qlog, sizeof(qlog), "%s/qemu.log", ctx->workdir);
    pid = fork();
    if (pid < 0) {
        return 0;
    }
    if (pid == 0) {
        int fd = open(qlog, O_WRONLY | O_CREAT | O_TRUNC, 0640);
        if (fd >= 0) {
            dup2(fd, 1);
            dup2(fd, 2);
            close(fd);
        }
        execvp(argv[0], argv);
        _exit(127);
    }
    ctx->qemu_pid = pid;
    return 1;
}

static int wait_for_qemu(const e2e *ctx, int attempts) {
    for (int i = 0; i < attempts; i++) {
        int status = 0;
        pid_t r = waitpid(ctx->qemu_pid, &status, WNOHANG);
        if (r == ctx->qemu_pid || r < 0) {
            return 1;
        }
        e2e_sleep_ms(100);
    }
    return 0;
}

void e2e_stop_qemu(e2e *ctx) {
    if (ctx->qemu_pid <= 0) {
        return;
    }
    if (ctx->monitor_fd >= 0) {
        (void)e2e_monitor_cmd(ctx, "quit");
    }
    if (wait_for_qemu(ctx, 30)) {
        ctx->qemu_pid = -1;
        return;
    }
    kill(ctx->qemu_pid, SIGTERM);
    if (wait_for_qemu(ctx, 20)) {
        ctx->qemu_pid = -1;
        return;
    }
    kill(ctx->qemu_pid, SIGKILL);
    waitpid(ctx->qemu_pid, NULL, 0);
    ctx->qemu_pid = -1;
}

/* ------------------------------------------------------------------ */
/* PPM screenshots                                                     */
/* ------------------------------------------------------------------ */

int e2e_ppm_load(const char *path, e2e_ppm *ppm) {
    FILE *fh = fopen(path, "rb");
    int vals[3] = {0, 0, 0};
    int count = 0;
    long need;
    memset(ppm, 0, sizeof(*ppm));
    if (fh == NULL) {
        return 0;
    }
    if (fgetc(fh) != 'P' || fgetc(fh) != '6') {
        fclose(fh);
        return 0;
    }
    while (count < 3) {
        int c = fgetc(fh);
        int v = 0;
        while (c != EOF && (c == ' ' || c == '\n' || c == '\r' || c == '\t')) {
            c = fgetc(fh);
        }
        if (c == '#') {
            while (c != EOF && c != '\n') {
                c = fgetc(fh);
            }
            continue;
        }
        while (c >= '0' && c <= '9') {
            v = v * 10 + (c - '0');
            c = fgetc(fh);
        }
        vals[count] = v;
        count++;
    }
    ppm->width = vals[0];
    ppm->height = vals[1];
    need = (long)ppm->width * (long)ppm->height * 3L;
    if (need <= 0) {
        fclose(fh);
        return 0;
    }
    ppm->pixels = (unsigned char *)malloc((size_t)need);
    if (ppm->pixels == NULL) {
        fclose(fh);
        return 0;
    }
    if (fread(ppm->pixels, 1, (size_t)need, fh) != (size_t)need) {
        free(ppm->pixels);
        ppm->pixels = NULL;
        fclose(fh);
        return 0;
    }
    fclose(fh);
    return 1;
}

void e2e_ppm_free(e2e_ppm *ppm) {
    if (ppm != NULL) {
        free(ppm->pixels);
        ppm->pixels = NULL;
    }
}

void e2e_ppm_stats(const e2e_ppm *ppm, double *nonblack, int *colors) {
    const int step = 4;
    int n = 0;
    int nb = 0;
    unsigned char seen[4096];
    int color_count = 0;
    memset(seen, 0, sizeof(seen));
    for (int y = 0; y < ppm->height; y += step) {
        for (int x = 0; x < ppm->width; x += step) {
            size_t o = ((size_t)y * (size_t)ppm->width + (size_t)x) * 3U;
            unsigned char r = ppm->pixels[o];
            unsigned char g = ppm->pixels[o + 1];
            unsigned char b = ppm->pixels[o + 2];
            int key = ((r >> 5) << 6) | ((g >> 5) << 3) | (b >> 5);
            n++;
            if ((int)r + (int)g + (int)b > 24) {
                nb++;
            }
            if (!seen[key & 4095]) {
                seen[key & 4095] = 1;
                color_count++;
            }
        }
    }
    *nonblack = n > 0 ? (double)nb / (double)n : 0.0;
    *colors = color_count;
}

double e2e_ppm_diff(const e2e_ppm *a, const e2e_ppm *b, int threshold, int step) {
    int n = 0;
    int changed = 0;
    if (a->width != b->width || a->height != b->height) {
        return 1.0;
    }
    if (step < 1) {
        step = 1;
    }
    for (int y = 0; y < a->height; y += step) {
        for (int x = 0; x < a->width; x += step) {
            size_t o = ((size_t)y * (size_t)a->width + (size_t)x) * 3U;
            int d = abs((int)a->pixels[o] - (int)b->pixels[o]) +
                    abs((int)a->pixels[o + 1] - (int)b->pixels[o + 1]) +
                    abs((int)a->pixels[o + 2] - (int)b->pixels[o + 2]);
            n++;
            if (d > threshold) {
                changed++;
            }
        }
    }
    return n > 0 ? (double)changed / (double)n : 0.0;
}

double e2e_ppm_diff_files(const char *a_path, const char *b_path, int threshold, int step) {
    e2e_ppm a;
    e2e_ppm b;
    double d;
    if (!e2e_ppm_load(a_path, &a)) {
        return -1.0;
    }
    if (!e2e_ppm_load(b_path, &b)) {
        e2e_ppm_free(&a);
        return -1.0;
    }
    d = e2e_ppm_diff(&a, &b, threshold, step);
    e2e_ppm_free(&a);
    e2e_ppm_free(&b);
    return d;
}

char *e2e_shot_path(const e2e *ctx, const char *prefix, const char *name, char *buf,
                    size_t cap) {
    snprintf(buf, cap, "%s/%s-%s.ppm", ctx->workdir, prefix, name);
    return buf;
}

double e2e_shot_diff(const e2e *ctx, const char *prefix, const char *a, const char *b,
                     int threshold, int step) {
    char pa[E2E_PATH_CAP];
    char pb[E2E_PATH_CAP];
    return e2e_ppm_diff_files(e2e_shot_path(ctx, prefix, a, pa, sizeof(pa)),
                              e2e_shot_path(ctx, prefix, b, pb, sizeof(pb)), threshold, step);
}

void e2e_shot(e2e *ctx, const char *prefix, const char *name) {
    char ev[E2E_PATH_CAP];
    snprintf(ev, sizeof(ev), "%s-%s", prefix, name);
    if (!e2e_screendump(ctx, ev, ctx->evidence)) {
        e2e_screendump(ctx, ev, NULL);
    }
}

/* Poll screenshots until the screen differs from ref by at least thresh. A
 * loaded host can render a change well after the click returns. */
double e2e_wait_shot_diff(e2e *ctx, const char *prefix, const char *ref, const char *name,
                          double thresh, int timeout_ms) {
    double d = 0.0;
    for (int waited = 0; waited < timeout_ms; waited += 250) {
        e2e_sleep_ms(250);
        e2e_shot(ctx, prefix, name);
        d = e2e_shot_diff(ctx, prefix, ref, name, 40, 4);
        if (d >= thresh) {
            return d;
        }
    }
    return d;
}

double e2e_wait_shot_restore(e2e *ctx, const char *prefix, const char *ref, const char *name,
                             double thresh, int timeout_ms) {
    double d = 1.0;
    for (int waited = 0; waited < timeout_ms; waited += 250) {
        e2e_sleep_ms(250);
        e2e_shot(ctx, prefix, name);
        d = e2e_shot_diff(ctx, prefix, ref, name, 40, 4);
        if (d < thresh) {
            return d;
        }
    }
    return d;
}

/* Wait until three consecutive screenshot pairs 400 ms apart are nearly
 * identical: a slow guest repaints background windows well after a click. */
void e2e_wait_stable(e2e *ctx, const char *prefix, int timeout_ms) {
    int stable = 0;
    for (int waited = 0; waited < timeout_ms; waited += 400) {
        e2e_shot(ctx, prefix, "stable-a");
        e2e_sleep_ms(400);
        e2e_shot(ctx, prefix, "stable-b");
        if (e2e_shot_diff(ctx, prefix, "stable-a", "stable-b", 40, 4) < 0.003) {
            stable++;
            if (stable >= 3) {
                return;
            }
        } else {
            stable = 0;
        }
    }
}

int e2e_shot_stats(const e2e *ctx, const char *prefix, const char *name, double *nonblack,
                   int *colors, int *w, int *h) {
    char path[E2E_PATH_CAP];
    e2e_ppm ppm;
    *nonblack = 0.0;
    *colors = 0;
    e2e_shot_path(ctx, prefix, name, path, sizeof(path));
    if (!e2e_ppm_load(path, &ppm)) {
        return 0;
    }
    e2e_ppm_stats(&ppm, nonblack, colors);
    *w = ppm.width;
    *h = ppm.height;
    e2e_ppm_free(&ppm);
    return 1;
}

int e2e_guest_has(e2e *ctx, const char *cmd, const char *needle, char *out, size_t cap) {
    int ok = e2e_telnet_shell(ctx, cmd, out, cap, 15000);
    return ok && strstr(out, needle) != NULL;
}

void e2e_find_lemu_qemu(char *buf, size_t cap) {
    const char *env = getenv("REUNIX_E2E_LEMU_QEMU");
    if (env != NULL) {
        snprintf(buf, cap, "%s", env);
        return;
    }
    const char *kit = getenv("REUNIX_UNIXWARE_KIT");
    if (kit != NULL) {
        snprintf(buf, cap, "%s/bin/macos-arm64/qemu-system-i386", kit);
        return;
    }
    const char *home = getenv("HOME");
    snprintf(buf, cap,
             "%s/.capy/work/sysv/unixware10/unixware10x86-lemu/bin/macos-arm64/qemu-system-i386",
             home != NULL ? home : "");
}

int e2e_spawn_unixware(e2e *ctx, const char *image, const char *monitor_sock,
                       const char *name, const char *mem, int telnet_port) {
    char qemu_bin[E2E_PATH_CAP];
    char name_buf[128];
    char mem_buf[32];
    static char drive_arg[E2E_PATH_CAP + 64];
    static char netdev_arg[512];
    static char monitor_arg[E2E_PATH_CAP + 64];
    char *qargv[40];
    int qargc = 0;
    e2e_find_lemu_qemu(qemu_bin, sizeof(qemu_bin));
    snprintf(name_buf, sizeof(name_buf), "%s", name);
    snprintf(mem_buf, sizeof(mem_buf), "%s", mem);
    snprintf(drive_arg, sizeof(drive_arg), "file=%s,if=none,id=hd0,format=qcow2", image);
    snprintf(netdev_arg, sizeof(netdev_arg),
             "user,id=n0,net=192.168.1.0/24,host=192.168.1.10,dns=192.168.1.1,"
             "hostfwd=tcp:127.0.0.1:%d-192.168.1.112:23",
             telnet_port);
    snprintf(monitor_arg, sizeof(monitor_arg), "unix:%s,server=on,wait=off", monitor_sock);
    qargv[qargc++] = qemu_bin;
    qargv[qargc++] = "-name";
    qargv[qargc++] = name_buf;
    qargv[qargc++] = "-M";
    qargv[qargc++] = "pc-i440fx-11.2";
    qargv[qargc++] = "-cpu";
    qargv[qargc++] = "pentium";
    qargv[qargc++] = "-m";
    qargv[qargc++] = mem_buf;
    qargv[qargc++] = "-rtc";
    qargv[qargc++] = "base=localtime";
    qargv[qargc++] = "-vga";
    qargv[qargc++] = "std";
    qargv[qargc++] = "-display";
    qargv[qargc++] = "none";
    qargv[qargc++] = "-drive";
    qargv[qargc++] = drive_arg;
    qargv[qargc++] = "-device";
    qargv[qargc++] = "ide-hd,drive=hd0,bus=ide.0,unit=0,cyls=987,heads=16,secs=63,"
                     "bios-chs-trans=none,cmd-during-drq=on";
    qargv[qargc++] = "-drive";
    qargv[qargc++] = "if=floppy,index=0,id=fd0";
    qargv[qargc++] = "-global";
    qargv[qargc++] = "isa-fdc.fallback=144";
    qargv[qargc++] = "-boot";
    qargv[qargc++] = "order=c,menu=off";
    qargv[qargc++] = "-serial";
    qargv[qargc++] = "null";
    qargv[qargc++] = "-netdev";
    qargv[qargc++] = netdev_arg;
    qargv[qargc++] = "-device";
    qargv[qargc++] = "wd8003,netdev=n0,iobase=0x300,irq=3";
    qargv[qargc++] = "-monitor";
    qargv[qargc++] = monitor_arg;
    qargv[qargc] = NULL;
    return e2e_spawn_qemu(ctx, qargv);
}

int e2e_wait_desktop(e2e *ctx, const char *prefix, int attempts, double *nb, int *colors,
                     int *w, int *h) {
    *w = 0;
    *h = 0;
    *nb = 0.0;
    *colors = 0;
    for (int i = 0; i < attempts; i++) {
        e2e_sleep_ms(2000);
        e2e_shot(ctx, prefix, "boot");
        if (e2e_shot_stats(ctx, prefix, "boot", nb, colors, w, h) && *colors >= 12 &&
            *nb >= 0.05) {
            return 1;
        }
    }
    return *nb >= 0.05 && *colors >= 12;
}
