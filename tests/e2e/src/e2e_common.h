/* ReUnix project code; not part of original AT&T Unix. */
/* Host-side C11 driver shared by the ReUnix QEMU end-to-end suites. */

#ifndef REUNIX_E2E_COMMON_H
#define REUNIX_E2E_COMMON_H

#include <stddef.h>
#include <stdio.h>
#include <sys/types.h>

#define E2E_BUF_CAP 65536
#define E2E_PATH_CAP 1024

typedef struct e2e_ppm {
    int width;
    int height;
    unsigned char *pixels;
} e2e_ppm;

typedef struct e2e {
    char workdir[E2E_PATH_CAP];
    char evidence[E2E_PATH_CAP];
    FILE *log;
    FILE *checks;
    int failures;
    int total;

    int serial_fd;
    int monitor_fd;
    int telnet_fd;
    int telnet_port;
    char serial_buf[E2E_BUF_CAP];
    size_t serial_len;
    char telnet_buf[E2E_BUF_CAP];
    size_t telnet_len;
    char monitor_buf[4096];

    pid_t qemu_pid;
    int pointer_x;
    int pointer_y;
} e2e;

int e2e_init(e2e *ctx, const char *os_name, const char *workdir, const char *evidence,
             const char *log_path);
void e2e_log(e2e *ctx, const char *line);
void e2e_logf(e2e *ctx, const char *fmt, ...);
void e2e_check(e2e *ctx, const char *name, int ok, const char *detail);
int e2e_finish(e2e *ctx);

void e2e_sleep_ms(int ms);

int e2e_unix_connect(const e2e *ctx, const char *path, int timeout_ms);
int e2e_tcp_connect(const e2e *ctx, int port, int timeout_ms);
void e2e_close_fd(int *fd);

int e2e_monitor_open(e2e *ctx, const char *path);
int e2e_monitor_cmd(e2e *ctx, const char *cmd);
int e2e_key(e2e *ctx, const char *combo);
int e2e_type(e2e *ctx, const char *text);
int e2e_move_to(e2e *ctx, int x, int y);
int e2e_click(e2e *ctx, int x, int y);
int e2e_double_click(e2e *ctx, int x, int y);
int e2e_right_click(e2e *ctx, int x, int y);
int e2e_screendump(e2e *ctx, const char *name, const char *png_dir);

int e2e_serial_open(e2e *ctx, const char *path, int timeout_ms);
void e2e_serial_send(const e2e *ctx, const char *text);
int e2e_serial_expect(e2e *ctx, const char *needle, int timeout_ms);
int e2e_serial_shell(e2e *ctx, const char *cmd, char *out, size_t out_cap, int timeout_ms);
int e2e_serial_wait_shell(e2e *ctx, int timeout_ms);

int e2e_telnet_open(e2e *ctx, int port, int timeout_ms);
void e2e_telnet_send(const e2e *ctx, const char *text);
int e2e_telnet_expect(e2e *ctx, const char *needle, int timeout_ms);
int e2e_telnet_shell(e2e *ctx, const char *cmd, char *out, size_t out_cap, int timeout_ms);
int e2e_telnet_login(e2e *ctx);

int e2e_spawn_qemu(e2e *ctx, char *const argv[]);
void e2e_stop_qemu(e2e *ctx);

int e2e_ppm_load(const char *path, e2e_ppm *ppm);
void e2e_ppm_free(e2e_ppm *ppm);
void e2e_ppm_stats(const e2e_ppm *ppm, double *nonblack, int *colors);
double e2e_ppm_diff(const e2e_ppm *a, const e2e_ppm *b, int threshold, int step);
double e2e_ppm_diff_files(const char *a, const char *b, int threshold, int step);

int e2e_write_png(const char *ppm_path, const char *png_path);
int e2e_file_exists(const char *path);
int e2e_file_contains(const char *path, const char *needle);

#endif

char *e2e_shot_path(const e2e *ctx, const char *prefix, const char *name, char *buf,
                    size_t cap);
double e2e_shot_diff(const e2e *ctx, const char *prefix, const char *a, const char *b,
                     int threshold, int step);
void e2e_shot(e2e *ctx, const char *prefix, const char *name);
double e2e_wait_shot_diff(e2e *ctx, const char *prefix, const char *ref, const char *name,
                          double thresh, int timeout_ms);
double e2e_wait_shot_restore(e2e *ctx, const char *prefix, const char *ref, const char *name,
                             double thresh, int timeout_ms);
void e2e_wait_stable(e2e *ctx, const char *prefix, int timeout_ms);
int e2e_shot_stats(const e2e *ctx, const char *prefix, const char *name, double *nonblack,
                   int *colors, int *w, int *h);
int e2e_guest_has(e2e *ctx, const char *cmd, const char *needle, char *out, size_t cap);
void e2e_find_lemu_qemu(char *buf, size_t cap);
int e2e_spawn_unixware(e2e *ctx, const char *image, const char *monitor_sock,
                       const char *name, const char *mem, int telnet_port);
int e2e_wait_desktop(e2e *ctx, const char *prefix, int attempts, double *nb, int *colors,
                     int *w, int *h);
