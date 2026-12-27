/* ReUnix project code; not part of original AT&T Unix. */
/* Workstream 7: automated end-to-end validation of the ReUnix Research Unix V10
 * release image (v0.2.0-v10) running the native C11 UDE desktop in QEMU. */

#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE

#include "e2e_common.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static char *shot_path(e2e *ctx, const char *name, char *buf, size_t cap) {
    snprintf(buf, cap, "%s/v10-%s.ppm", ctx->workdir, name);
    return buf;
}

static double shot_mean(e2e *ctx, const char *name) {
    char path[E2E_PATH_CAP];
    e2e_ppm ppm;
    size_t total;
    double sum = 0.0;
    snprintf(path, sizeof(path), "%s/v10-%s.ppm", ctx->workdir, name);
    if (!e2e_ppm_load(path, &ppm)) {
        return -1.0;
    }
    total = (size_t)ppm.width * (size_t)ppm.height * 3U;
    for (size_t i = 0; i < total; i += 16U) {
        sum += ppm.pixels[i];
    }
    e2e_ppm_free(&ppm);
    return sum / (double)((total + 15U) / 16U);
}

static double shot_diff(e2e *ctx, const char *a, const char *b, int threshold, int step) {
    char pa[E2E_PATH_CAP];
    char pb[E2E_PATH_CAP];
    return e2e_ppm_diff_files(shot_path(ctx, a, pa, sizeof(pa)),
                              shot_path(ctx, b, pb, sizeof(pb)), threshold, step);
}

static void shot(e2e *ctx, const char *name) {
    char ev[E2E_PATH_CAP];
    snprintf(ev, sizeof(ev), "v10-%s", name);
    if (!e2e_screendump(ctx, ev, ctx->evidence)) {
        e2e_screendump(ctx, ev, NULL);
    }
}

static void shot_stats(e2e *ctx, const char *name, double *nonblack, int *colors, int *w, int *h) {
    char path[E2E_PATH_CAP];
    e2e_ppm ppm;
    *nonblack = 0.0;
    *colors = 0;
    *w = 0;
    *h = 0;
    snprintf(path, sizeof(path), "%s/v10-%s.ppm", ctx->workdir, name);
    if (!e2e_ppm_load(path, &ppm)) {
        return;
    }
    e2e_ppm_stats(&ppm, nonblack, colors);
    *w = ppm.width;
    *h = ppm.height;
    e2e_ppm_free(&ppm);
}

static void open_search(e2e *ctx) {
    e2e_click(ctx, 1150, 208);
    e2e_sleep_ms(500);
}

static void run_krunner_action(e2e *ctx, const char *text, int wait_ms) {
    open_search(ctx);
    e2e_type(ctx, text);
    e2e_sleep_ms(500);
    e2e_key(ctx, "ret");
    e2e_sleep_ms(wait_ms);
}

static int click_until_change(e2e *ctx, int x, int y, const char *post, double thresh) {
    char pre[64];
    for (int attempt = 0; attempt < 3; attempt++) {
        snprintf(pre, sizeof(pre), "retry-pre-%d", attempt);
        shot(ctx, pre);
        e2e_click(ctx, x, y);
        e2e_sleep_ms(750);
        shot(ctx, post);
        if (shot_diff(ctx, pre, post, 40, 4) >= thresh) {
            return 1;
        }
    }
    return 0;
}

static int menu_item_until_change(e2e *ctx, int item_y, const char *post, double thresh) {
    char pre[64];
    for (int attempt = 0; attempt < 3; attempt++) {
        snprintf(pre, sizeof(pre), "retry-menu-pre-%d", attempt);
        shot(ctx, pre);
        e2e_click(ctx, 30, 15);
        e2e_sleep_ms(550);
        shot(ctx, "retry-menu-open");
        if (shot_diff(ctx, pre, "retry-menu-open", 40, 4) < 0.01) {
            e2e_click(ctx, 30, 15);
            e2e_sleep_ms(250);
            continue;
        }
        e2e_click(ctx, 50, item_y);
        e2e_sleep_ms(750);
        shot(ctx, post);
        if (shot_diff(ctx, "retry-menu-open", post, 40, 4) >= thresh) {
            return 1;
        }
    }
    return 0;
}

static void ude_sign_in(e2e *ctx) {
    /* Switch the first-run account overlay to Sign In, then authenticate. */
    e2e_click(ctx, 681, 452);
    e2e_sleep_ms(500);
    e2e_type(ctx, "root");
    e2e_key(ctx, "tab");
    e2e_type(ctx, "root");
    e2e_key(ctx, "ret");
    e2e_sleep_ms(1600);
}

static int is_setup_overlay(e2e *ctx) {
    /* Pixel (640,225): inside the setup card title bar, outside the sign-in card. */
    char path[E2E_PATH_CAP];
    e2e_ppm ppm;
    size_t a;
    size_t b;
    int diff;
    e2e_screendump(ctx, "v10-probe", NULL);
    snprintf(path, sizeof(path), "%s/v10-probe.ppm", ctx->workdir);
    if (!e2e_ppm_load(path, &ppm) || ppm.width < 800 || ppm.height < 400) {
        e2e_ppm_free(&ppm);
        return 1;
    }
    a = ((size_t)225 * (size_t)ppm.width + 640U) * 3U;
    b = ((size_t)225 * (size_t)ppm.width + 100U) * 3U;
    diff = abs((int)ppm.pixels[a] - (int)ppm.pixels[b]) +
           abs((int)ppm.pixels[a + 1] - (int)ppm.pixels[b + 1]) +
           abs((int)ppm.pixels[a + 2] - (int)ppm.pixels[b + 2]);
    e2e_ppm_free(&ppm);
    return diff > 24;
}

static void ude_login_after_logout(e2e *ctx) {
    e2e_serial_send(ctx, "ude\n");
    e2e_serial_expect(ctx, "REUNIX_UDE_READY", 15000);
    e2e_sleep_ms(1200);
    if (is_setup_overlay(ctx)) {
        e2e_click(ctx, 681, 452);
        e2e_sleep_ms(500);
    }
    e2e_type(ctx, "root");
    e2e_key(ctx, "tab");
    e2e_type(ctx, "root");
    e2e_key(ctx, "ret");
    e2e_sleep_ms(2200);
}

int main(int argc, char **argv) { /* NOSONAR */
    e2e ctx;
    char serial_sock[E2E_PATH_CAP];
    char monitor_sock[E2E_PATH_CAP];
    char log_path[E2E_PATH_CAP];
    char qemu_bin[E2E_PATH_CAP];
    char image[E2E_PATH_CAP];
    char workdir[E2E_PATH_CAP];
    char evidence[E2E_PATH_CAP];
    char *qargv[32];
    static char drive_arg[E2E_PATH_CAP + 64];
    static char serial_arg[E2E_PATH_CAP + 64];
    static char monitor_arg[E2E_PATH_CAP + 64];
    int qargc = 0;
    char out[8192];
    double d;
    double nb;
    int colors;
    int w;
    int h;

    if (argc < 4) {
        fprintf(stderr, "usage: %s <v10-image> <workdir> <evidence-dir>\n", argv[0]);
        return 2;
    }
    snprintf(image, sizeof(image), "%s", argv[1]);
    snprintf(workdir, sizeof(workdir), "%s", argv[2]);
    snprintf(evidence, sizeof(evidence), "%s", argv[3]);
    if (getenv("REUNIX_E2E_QEMU") != NULL) {
        snprintf(qemu_bin, sizeof(qemu_bin), "%s", getenv("REUNIX_E2E_QEMU"));
    } else {
        snprintf(qemu_bin, sizeof(qemu_bin), "qemu-system-i386");
    }
    snprintf(serial_sock, sizeof(serial_sock), "%s/serial.sock", workdir);
    snprintf(monitor_sock, sizeof(monitor_sock), "%s/monitor.sock", workdir);
    snprintf(log_path, sizeof(log_path), "%s/v10-e2e.log", evidence);
    unlink(serial_sock);
    unlink(monitor_sock);
    if (!e2e_init(&ctx, "v10", workdir, evidence, log_path)) {
        return 2;
    }
    e2e_logf(&ctx, "ReUnix V10 e2e: image=%s workdir=%s", image, workdir);

    qargv[qargc++] = qemu_bin;
    qargv[qargc++] = "-M";                qargv[qargc++] = "pc";
    qargv[qargc++] = "-m";                qargv[qargc++] = "64";
    qargv[qargc++] = "-rtc";              qargv[qargc++] = "base=utc";
    qargv[qargc++] = "-drive";            qargv[qargc++] = drive_arg;
    snprintf(drive_arg, sizeof(drive_arg), "file=%s,format=raw,media=disk", image);
    qargv[qargc++] = "-vga";              qargv[qargc++] = "std";
    qargv[qargc++] = "-display";          qargv[qargc++] = "none";
    qargv[qargc++] = "-nic";              qargv[qargc++] = "none";
    qargv[qargc++] = "-netdev";           qargv[qargc++] = "user,id=n0";
    qargv[qargc++] = "-device";           qargv[qargc++] = "ne2k_isa,netdev=n0,iobase=0x300,irq=9";
    qargv[qargc++] = "-serial";           qargv[qargc++] = serial_arg;
    snprintf(serial_arg, sizeof(serial_arg), "unix:%s,server=on,wait=off", serial_sock);
    snprintf(monitor_arg, sizeof(monitor_arg), "unix:%s,server=on,wait=off", monitor_sock);
    qargv[qargc++] = "-monitor";
    qargv[qargc++] = monitor_arg;
    qargv[qargc] = NULL;

    if (!e2e_spawn_qemu(&ctx, qargv)) {
        e2e_check(&ctx, "boot", 0, "failed to launch qemu-system-i386");
        return e2e_finish(&ctx);
    }
    if (!e2e_serial_open(&ctx, serial_sock, 30000)) {
        e2e_check(&ctx, "boot", 0, "serial console socket did not open");
        e2e_stop_qemu(&ctx);
        return e2e_finish(&ctx);
    }
    if (!e2e_monitor_open(&ctx, monitor_sock)) {
        e2e_check(&ctx, "boot", 0, "QEMU monitor did not open");
        e2e_stop_qemu(&ctx);
        e2e_close_fd(&ctx.serial_fd);
        return e2e_finish(&ctx);
    }

    /* ---- boot + console login ------------------------------------- */
    if (!e2e_serial_expect(&ctx, "ReUnix login:", 40000)) {
        e2e_check(&ctx, "boot", 0, "no ReUnix login prompt on serial console");
        e2e_stop_qemu(&ctx);
        return e2e_finish(&ctx);
    }
    e2e_check(&ctx, "boot", 1, "kernel booted to ReUnix login prompt on IA-32");
    e2e_sleep_ms(250);
    e2e_serial_send(&ctx, "root\n");
    e2e_serial_expect(&ctx, "Password:", 8000);
    e2e_sleep_ms(400);
    e2e_serial_send(&ctx, "root\n");
    if (!e2e_serial_wait_shell(&ctx, 10000)) {
        e2e_check(&ctx, "login", 0, "root/root login did not reach a shell prompt");
    } else {
        e2e_serial_shell(&ctx, "id", out, sizeof(out), 5000);
        e2e_check(&ctx, "login", strstr(out, "uid=0") != NULL, "root/root console login");
    }

    /* ---- network + package manager on the real V7 userland -------- */
    e2e_serial_shell(&ctx, "ifconfig", out, sizeof(out), 6000);
    {
        char ping_out[8192];
        e2e_serial_shell(&ctx, "ping 10.0.2.2 1", ping_out, sizeof(ping_out), 8000);
        e2e_check(&ctx, "network-connectivity",
                  strstr(ping_out, "REUNIX_PING_OK") != NULL,
                  "ping 10.0.2.2 (QEMU user-mode network) from guest");
        e2e_logf(&ctx, "ifconfig output: %s", out);
    }
    e2e_serial_shell(&ctx, "echo pkgdata > /tmp/e2e-pkg.bin", out, sizeof(out), 5000);
    e2e_serial_shell(&ctx, "/usr/bin/upkg install e2e-pkg 1.0 /tmp/e2e-pkg.bin", out,
                     sizeof(out), 5000);
    {
        char verify_out[4096];
        e2e_serial_shell(&ctx, "/usr/bin/upkg verify e2e-pkg", verify_out, sizeof(verify_out), 5000);
        e2e_check(&ctx, "package-install",
                  strstr(out, "UPKG_INSTALLED") != NULL &&
                      strstr(verify_out, "UPKG_VERIFY_OK") != NULL,
                  "upkg install + verify on the V10 image");
        e2e_logf(&ctx, "upkg verify: %s", verify_out);
    }

    /* ---- start UDE desktop ---------------------------------------- */
    ctx.serial_len = 0;
    ctx.serial_buf[0] = '\0';
    e2e_serial_send(&ctx, "ude\n");
    if (!e2e_serial_expect(&ctx, "REUNIX_UDE_READY", 15000)) {
        e2e_check(&ctx, "desktop-startup", 0, "UDE did not announce REUNIX_UDE_READY");
        e2e_stop_qemu(&ctx);
        return e2e_finish(&ctx);
    }
    e2e_sleep_ms(800);
    ctx.pointer_x = 640;
    ctx.pointer_y = 360;
    shot(&ctx, "setup");
    shot_stats(&ctx, "setup", &nb, &colors, &w, &h);
    e2e_check(&ctx, "desktop-startup", nb >= 0.05 && colors >= 12,
              "UDE framebuffer 1280x720 rendered (non-black, colour)");
    e2e_logf(&ctx, "screen %dx%d nonblack=%.3f colors=%d", w, h, nb, colors);

    ude_sign_in(&ctx);
    shot(&ctx, "desktop");
    shot_stats(&ctx, "desktop", &nb, &colors, &w, &h);
    d = shot_diff(&ctx, "setup", "desktop", 40, 4);
    e2e_check(&ctx, "login-desktop", nb >= 0.05 && d >= 0.01,
              "UDE sign-in with root/root opened the desktop");

    /* ---- mouse cursor visible and moving -------------------------- */
    {
        double move_diff;
        e2e_move_to(&ctx, 640, 360);
        shot(&ctx, "cursor-a");
        e2e_move_to(&ctx, 900, 520);
        shot(&ctx, "cursor-b");
        move_diff = shot_diff(&ctx, "cursor-a", "cursor-b", 30, 1);
        e2e_check(&ctx, "mouse-cursor",
                  move_diff >= 0.0001,
                  "pointer movement changed the framebuffer at its destination");
        e2e_logf(&ctx, "cursor diff=%.5f", move_diff);
    }

    /* ---- panel / applications menu --------------------------------- */
    e2e_click(&ctx, 30, 15);
    e2e_sleep_ms(500);
    shot(&ctx, "menu");
    d = shot_diff(&ctx, "cursor-b", "menu", 40, 4);
    e2e_check(&ctx, "panel-menu", d >= 0.01, "Applications panel opened from the top bar");
    e2e_click(&ctx, 30, 15);
    e2e_sleep_ms(400);
    shot(&ctx, "menu-closed");

    /* ---- window manager: minimize + restore active window --------- */
    {
        double min_diff;
        double restore_diff;
        e2e_click(&ctx, 354, 703);
        e2e_sleep_ms(500);
        shot(&ctx, "minimized");
        min_diff = shot_diff(&ctx, "menu-closed", "minimized", 40, 4);
        e2e_click(&ctx, 354, 703);
        e2e_sleep_ms(500);
        shot(&ctx, "restored");
        restore_diff = shot_diff(&ctx, "minimized", "restored", 40, 4);
        e2e_check(&ctx, "window-manager", min_diff >= 0.002 && restore_diff >= 0.01,
                  "taskbar minimize + restore of the active window");
        e2e_logf(&ctx, "minimize diff=%.4f restore diff=%.4f", min_diff, restore_diff);
    }

    /* ---- app suite launch ------------------------------------------ */
    e2e_check(&ctx, "launch-terminal-app",
              click_until_change(&ctx, 86, 703, "app-terminal", 0.002),
              "Terminal launched from the dock");
    e2e_check(&ctx, "launch-files-app",
              click_until_change(&ctx, 142, 703, "app-files", 0.005),
              "Files launched from the dock");
    e2e_check(&ctx, "launch-editor-app",
              click_until_change(&ctx, 198, 703, "app-editor", 0.005),
              "Editor launched from the dock");
    e2e_check(&ctx, "launch-calculator-app",
              menu_item_until_change(&ctx, 242, "app-calculator", 0.005),
              "Calculator launched from the menu");
    e2e_check(&ctx, "launch-monitor-app",
              menu_item_until_change(&ctx, 272, "app-monitor", 0.005),
              "System Monitor launched from the menu");

    /* ---- editor: create + save, and clipboard copy/paste ----------- */
    click_until_change(&ctx, 198, 703, "app-editor-focus", 0.0);
    e2e_click(&ctx, 640, 360);
    e2e_sleep_ms(300);
    e2e_type(&ctx, "E2E_V7_EDITOR_OK");
    e2e_sleep_ms(300);
    e2e_key(&ctx, "ctrl-s");
    e2e_sleep_ms(600);
    shot(&ctx, "editor-saved");
    e2e_key(&ctx, "ret");
    e2e_type(&ctx, "echo E2E_CLIP_OK > /tmp/e2e-clip.txt");
    e2e_sleep_ms(300);
    e2e_key(&ctx, "ctrl-c");
    e2e_sleep_ms(300);
    shot(&ctx, "editor-copied");

    click_until_change(&ctx, 86, 703, "term-for-clip", 0.002);
    e2e_click(&ctx, 300, 250);
    e2e_sleep_ms(300);
    e2e_key(&ctx, "ctrl-v");
    e2e_sleep_ms(300);
    e2e_key(&ctx, "ret");
    e2e_sleep_ms(400);
    e2e_type(&ctx, "echo E2E_TERM_OK > /tmp/e2e-term.txt");
    e2e_sleep_ms(200);
    e2e_key(&ctx, "ret");
    e2e_sleep_ms(500);
    shot(&ctx, "terminal-cmd");

    /* ---- workspaces ------------------------------------------------- */
    shot(&ctx, "ws1-before");
    e2e_click(&ctx, 162, 15);
    e2e_sleep_ms(550);
    shot(&ctx, "ws2");
    d = shot_diff(&ctx, "ws1-before", "ws2", 40, 4);
    e2e_click(&ctx, 138, 15);
    e2e_sleep_ms(550);
    shot(&ctx, "ws1-after");
    {
        double back = shot_diff(&ctx, "ws2", "ws1-after", 40, 4);
        e2e_check(&ctx, "workspaces", d >= 0.01 && back >= 0.01,
                  "workspace 1 -> 2 -> 1 via the top-bar switcher");
        e2e_logf(&ctx, "workspace diffs %.4f / %.4f", d, back);
    }

    /* ---- lock screen: wrong + right password ----------------------- */
    shot(&ctx, "pre-lock");
    run_krunner_action(&ctx, "lock", 900);
    shot(&ctx, "locked");
    d = shot_diff(&ctx, "pre-lock", "locked", 40, 4);
    e2e_check(&ctx, "lock-screen", d >= 0.01, "KRunner Lock Session showed the lock screen");
    e2e_type(&ctx, "wrong");
    e2e_key(&ctx, "ret");
    e2e_sleep_ms(600);
    shot(&ctx, "lock-wrong");
    {
        double still_locked = shot_diff(&ctx, "pre-lock", "lock-wrong", 40, 4);
        e2e_check(&ctx, "lock-wrong-password", still_locked >= 0.01,
                  "wrong password kept the session locked");
    }
    e2e_type(&ctx, "root");
    e2e_key(&ctx, "ret");
    e2e_sleep_ms(700);
    shot(&ctx, "unlocked");
    {
        double unlocked = shot_diff(&ctx, "pre-lock", "unlocked", 40, 4);
        d = shot_diff(&ctx, "lock-wrong", "unlocked", 40, 4);
        e2e_check(&ctx, "unlock-right-password", unlocked < 0.03 && d >= 0.01,
                  "root password restored the running session");
        e2e_logf(&ctx, "unlock diff vs pre-lock=%.4f", unlocked);
    }

    /* ---- settings persistence: switch to the light theme ----------- */
    {
        int opened = 0;
        int changed = 0;
        char pre[64];
        for (int attempt = 0; attempt < 3; attempt++) {
            snprintf(pre, sizeof(pre), "pre-settings-%d", attempt);
            shot(&ctx, pre);
            e2e_click(&ctx, 254, 703);
            e2e_sleep_ms(800);
            shot(&ctx, "settings");
            if (shot_diff(&ctx, pre, "settings", 40, 4) >= 0.01) {
                opened = 1;
                break;
            }
        }
        if (opened) {
            for (int attempt = 0; attempt < 3; attempt++) {
                snprintf(pre, sizeof(pre), "pre-theme-%d", attempt);
                shot(&ctx, pre);
                e2e_click(&ctx, 446, 181);
                e2e_sleep_ms(800);
                shot(&ctx, "settings-light");
                if (shot_diff(&ctx, pre, "settings-light", 40, 4) >= 0.01) {
                    changed = 1;
                    break;
                }
            }
        }
        e2e_check(&ctx, "settings-persist-change", opened && changed,
                  "settings window applied the Paper Light theme");
        e2e_logf(&ctx, "settings opened=%d theme changed=%d", opened, changed);
    }

    /* ---- crash recovery + sustained operation ---------------------- */
    click_until_change(&ctx, 86, 703, "crash-term", 0.002);
    e2e_click(&ctx, 300, 250);
    e2e_sleep_ms(300);
    e2e_type(&ctx, "kill -9 $$");
    e2e_key(&ctx, "ret");
    e2e_sleep_ms(600);
    shot(&ctx, "after-crash");
    click_until_change(&ctx, 86, 703, "recover-term", 0.002);
    e2e_click(&ctx, 300, 250);
    e2e_sleep_ms(300);
    e2e_type(&ctx, "echo E2E_RECOVER_OK > /tmp/e2e-recover.txt");
    e2e_key(&ctx, "ret");
    e2e_sleep_ms(500);
    shot(&ctx, "recovered");
    d = shot_diff(&ctx, "settings-light", "recovered", 40, 4);
    e2e_check(&ctx, "app-crash-recovery", d >= 0.002,
              "desktop stayed alive and a new terminal opened after the child shell was killed");

    {
        for (int i = 0; i < 14; i++) {
            e2e_move_to(&ctx, (i % 2 == 0) ? 300 : 980, (i % 3 == 0) ? 520 : 300);
            e2e_sleep_ms(500);
        }
        shot(&ctx, "sustained");
        shot_stats(&ctx, "sustained", &nb, &colors, &w, &h);
        e2e_move_to(&ctx, 200, 600);
        shot(&ctx, "sustained-b");
        d = shot_diff(&ctx, "sustained", "sustained-b", 30, 1);
        e2e_check(&ctx, "sustained-operation", nb >= 0.05 && d >= 0.00005,
                  "desktop remained live and responsive after repeated interaction");
        e2e_logf(&ctx, "sustained cursor diff=%.5f", d);
    }

    /* ---- logout to the console shell ------------------------------ */
    {
        int logged_out = 0;
        for (int attempt = 0; attempt < 3; attempt++) {
            ctx.serial_len = 0;
            ctx.serial_buf[0] = '\0';
            run_krunner_action(&ctx, "log out", 1200);
            if (e2e_serial_expect(&ctx, "# ", 8000)) {
                logged_out = 1;
                break;
            }
            e2e_key(&ctx, "esc");
            e2e_sleep_ms(300);
        }
        if (!logged_out) {
            e2e_check(&ctx, "logout-shell-prompt", 0,
                      "Log Out did not return to the console shell");
        } else {
            e2e_serial_shell(&ctx, "echo E2E_LOGOUT_OK", out, sizeof(out), 5000);
            e2e_check(&ctx, "logout-shell-prompt", strstr(out, "E2E_LOGOUT_OK") != NULL,
                      "Log Out closed the UDE session and returned to the V10 shell prompt");
        }
    }

    /* ---- read back files created in the desktop -------------------- */
    e2e_serial_shell(&ctx, "cat /tmp/notes.txt 2>&1", out, sizeof(out), 5000);
    e2e_check(&ctx, "editor-save-readback", strstr(out, "E2E_V7_EDITOR_OK") != NULL,
              "Ctrl+S in UDE Editor wrote /tmp/notes.txt");
    e2e_serial_shell(&ctx, "cat /tmp/e2e-term.txt 2>&1", out, sizeof(out), 5000);
    e2e_check(&ctx, "terminal-execution", strstr(out, "E2E_TERM_OK") != NULL,
              "command typed in the UDE Terminal executed in the real V10 shell");
    e2e_serial_shell(&ctx, "cat /tmp/e2e-clip.txt 2>&1", out, sizeof(out), 5000);
    e2e_check(&ctx, "clipboard-copy-paste", strstr(out, "E2E_CLIP_OK") != NULL,
              "Editor Ctrl+C line copied and pasted into Terminal with Ctrl+V");
    e2e_serial_shell(&ctx, "cat /tmp/e2e-recover.txt 2>&1", out, sizeof(out), 5000);
    e2e_check(&ctx, "app-crash-recovery-file", strstr(out, "E2E_RECOVER_OK") != NULL,
              "post-crash terminal wrote /tmp/e2e-recover.txt");

    e2e_serial_shell(&ctx, "cat /etc/reunix_prefs_root 2>&1", out, sizeof(out), 5000);
    e2e_logf(&ctx, "prefs: %s", out);

    /* ---- logout + login again, verify settings survived ------------ */
    ude_login_after_logout(&ctx);
    shot(&ctx, "relogin");
    shot_stats(&ctx, "relogin", &nb, &colors, &w, &h);
    d = shot_diff(&ctx, "unlocked", "relogin", 40, 4);
    e2e_check(&ctx, "logout-login", nb >= 0.05 && d >= 0.01,
              "relaunching UDE and signing in with root/root starts a fresh session");
    {
        double dark = shot_mean(&ctx, "unlocked");
        double light_before = shot_mean(&ctx, "settings-light");
        double light_after = shot_mean(&ctx, "relogin");
        e2e_logf(&ctx, "mean brightness dark=%.2f light=%.2f relogin=%.2f", dark, light_before,
                 light_after);
        e2e_check(&ctx, "settings-persistence",
                  dark > 0.0 && light_before > dark + 5.0 && light_after > dark + 5.0,
                  "saved light theme survives logout and a fresh UDE sign-in");
    }

    e2e_close_fd(&ctx.serial_fd);
    e2e_stop_qemu(&ctx);
    return e2e_finish(&ctx);
}
