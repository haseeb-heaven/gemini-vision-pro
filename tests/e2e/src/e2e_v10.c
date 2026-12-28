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

static void ude_sign_in(e2e *ctx) {
    /* Authenticated greeter: username Return password Return. */
    e2e_type(ctx, "root");
    e2e_key(ctx, "ret");
    e2e_sleep_ms(300);
    e2e_type(ctx, "root");
    e2e_key(ctx, "ret");
    e2e_sleep_ms(600);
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

/* Desktop icons launch on a double click. */
static int double_click_until_change(e2e *ctx, int x, int y, const char *post, double thresh) {
    char pre[64];
    for (int attempt = 0; attempt < 3; attempt++) {
        snprintf(pre, sizeof(pre), "retry-pre-%d", attempt);
        e2e_shot(ctx, "v10", pre);
        e2e_double_click(ctx, x, y);
        for (int poll = 0; poll < 4; poll++) {
            e2e_sleep_ms(250);
            e2e_shot(ctx, "v10", post);
            if (e2e_shot_diff(ctx, "v10", pre, post, 40, 4) >= thresh) {
                return 1;
            }
        }
    }
    return 0;
}

static int menu_item_until_change(e2e *ctx, int item_y, const char *post, double thresh) {
    char pre[64];
    for (int attempt = 0; attempt < 3; attempt++) {
        snprintf(pre, sizeof(pre), "retry-menu-pre-%d", attempt);
        e2e_shot(ctx, "v10", pre);
        e2e_click(ctx, 30, 15);
        e2e_sleep_ms(550);
        e2e_shot(ctx, "v10", "retry-menu-open");
        if (e2e_shot_diff(ctx, "v10", pre, "retry-menu-open", 40, 4) < 0.01) {
            e2e_click(ctx, 30, 15);
            e2e_sleep_ms(250);
            continue;
        }
        e2e_click(ctx, 50, item_y);
        for (int poll = 0; poll < 4; poll++) {
            e2e_sleep_ms(250);
            e2e_shot(ctx, "v10", post);
            if (e2e_shot_diff(ctx, "v10", "retry-menu-open", post, 40, 4) >= thresh) {
                return 1;
            }
        }
    }
    return 0;
}

/* Average channel value of one framebuffer pixel, used to tell the light and
 * dark UDE themes apart at a stable spot on the top panel. */
static int shot_panel_luma(e2e *ctx, const char *name) {
    char path[E2E_PATH_CAP];
    e2e_ppm ppm;
    int luma = -1;
    size_t off;
    e2e_shot_path(ctx, "v10", name, path, sizeof(path));
    if (!e2e_ppm_load(path, &ppm)) {
        e2e_ppm_free(&ppm);
        return -1;
    }
    if (ppm.width > 600 && ppm.height > 15) {
        off = ((size_t)15 * (size_t)ppm.width + 600U) * 3U;
        luma = ((int)ppm.pixels[off] + (int)ppm.pixels[off + 1] + (int)ppm.pixels[off + 2]) / 3;
    }
    e2e_ppm_free(&ppm);
    return luma;
}

static void ude_login_after_logout(e2e *ctx) {
    e2e_serial_send(ctx, "ude\n");
    e2e_serial_expect(ctx, "REUNIX_GREETER_READY", 60000);
    e2e_sleep_ms(1200);
    ude_sign_in(ctx);
    /* Wait for the UDE sign-in confirmation before screenshotting the fresh
     * session; a loaded host can take seconds to authenticate and repaint. */
    e2e_serial_expect(ctx, "REUNIX_SESSION_LOGIN", 20000);
    e2e_serial_expect(ctx, "REUNIX_UDE_READY", 20000);
    e2e_sleep_ms(1500);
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

    /* ---- start UDE greeter, authenticate, desktop ----------------- */
    ctx.serial_len = 0;
    ctx.serial_buf[0] = '\0';
    e2e_serial_send(&ctx, "ude\n");
    if (!e2e_serial_expect(&ctx, "REUNIX_GREETER_READY", 60000)) {
        e2e_check(&ctx, "desktop-startup", 0, "UDE did not announce REUNIX_GREETER_READY");
        e2e_stop_qemu(&ctx);
        return e2e_finish(&ctx);
    }
    e2e_sleep_ms(800);
    ctx.pointer_x = 640;
    ctx.pointer_y = 360;
    e2e_shot(&ctx, "v10", "greeter");
    e2e_shot_stats(&ctx, "v10", "greeter", &nb, &colors, &w, &h);
    e2e_check(&ctx, "desktop-startup", nb >= 0.05 && colors >= 4,
              "UDE greeter framebuffer 1280x720 rendered (non-black, colour)");
    e2e_logf(&ctx, "screen %dx%d nonblack=%.3f colors=%d", w, h, nb, colors);

    ude_sign_in(&ctx);
    if (!e2e_serial_expect(&ctx, "REUNIX_SESSION_LOGIN", 20000) ||
        !e2e_serial_expect(&ctx, "REUNIX_UDE_READY", 20000)) {
        e2e_check(&ctx, "login-desktop", 0, "UDE did not complete root/root greeter sign-in");
        e2e_stop_qemu(&ctx);
        return e2e_finish(&ctx);
    }
    e2e_sleep_ms(800);
    e2e_shot(&ctx, "v10", "desktop");
    e2e_shot_stats(&ctx, "v10", "desktop", &nb, &colors, &w, &h);
    d = e2e_shot_diff(&ctx, "v10", "greeter", "desktop", 40, 4);
    e2e_check(&ctx, "login-desktop", nb >= 0.05 && d >= 0.01,
              "UDE sign-in with root/root opened the desktop");

    e2e_wait_stable(&ctx, "v10", 10000);

    /* ---- mouse cursor visible and moving -------------------------- */
    {
        double move_diff;
        e2e_move_to(&ctx, 640, 360);
        e2e_shot(&ctx, "v10", "cursor-a");
        e2e_move_to(&ctx, 900, 520);
        e2e_shot(&ctx, "v10", "cursor-b");
        move_diff = e2e_shot_diff(&ctx, "v10", "cursor-a", "cursor-b", 30, 1);
        e2e_check(&ctx, "mouse-cursor",
                  move_diff >= 0.0001,
                  "pointer movement changed the framebuffer at its destination");
        e2e_logf(&ctx, "cursor diff=%.5f", move_diff);
    }

    /* ---- panel / applications menu --------------------------------- */
    e2e_click(&ctx, 30, 15);
    d = e2e_wait_shot_diff(&ctx, "v10", "cursor-b", "menu", 0.01, 3000);
    e2e_check(&ctx, "panel-menu", d >= 0.01, "Applications panel opened from the top bar");
    e2e_click(&ctx, 30, 15);
    e2e_sleep_ms(400);
    e2e_shot(&ctx, "v10", "menu-closed");

    /* ---- window manager: minimize + restore active window --------- */
    {
        double min_diff;
        double restore_diff;
        e2e_click(&ctx, 85, 703);
        min_diff = e2e_wait_shot_diff(&ctx, "v10", "menu-closed", "minimized", 0.002, 3000);
        e2e_click(&ctx, 85, 703);
        restore_diff = e2e_wait_shot_diff(&ctx, "v10", "minimized", "restored", 0.01, 3000);
        e2e_check(&ctx, "window-manager", min_diff >= 0.002 && restore_diff >= 0.01,
                  "taskbar minimize + restore of the active window");
        e2e_logf(&ctx, "minimize diff=%.4f restore diff=%.4f", min_diff, restore_diff);
    }

    /* ---- app suite launch ------------------------------------------ */
    e2e_check(&ctx, "launch-terminal-app",
              double_click_until_change(&ctx, 54, 156, "app-terminal", 0.002),
              "Terminal launched from the dock");
    e2e_check(&ctx, "launch-files-app",
              double_click_until_change(&ctx, 54, 234, "app-files", 0.005),
              "Files launched from the dock");
    e2e_check(&ctx, "launch-editor-app",
              double_click_until_change(&ctx, 54, 312, "app-editor", 0.005),
              "Editor launched from the dock");
    e2e_check(&ctx, "launch-calculator-app",
              menu_item_until_change(&ctx, 212, "app-calculator", 0.005),
              "Calculator launched from the menu");
    e2e_check(&ctx, "launch-monitor-app",
              menu_item_until_change(&ctx, 236, "app-monitor", 0.005),
              "System Monitor launched from the menu");

    /* ---- editor: create + save, and clipboard copy/paste ----------- */
    /* Re-open the Editor from the dock so it is the frontmost window
     * before the stock editor shortcut is exercised. */
    e2e_click(&ctx, 300, 250);
    e2e_sleep_ms(300);
    e2e_check(&ctx, "editor-focus",
              double_click_until_change(&ctx, 54, 312, "app-editor-focus", 0.005),
              "Editor window brought to the front from the dock");
    e2e_click(&ctx, 640, 360);
    e2e_sleep_ms(300);
    e2e_type(&ctx, "E2E_V7_EDITOR_OK");
    e2e_sleep_ms(300);
    e2e_key(&ctx, "ctrl-s");
    e2e_sleep_ms(600);
    e2e_shot(&ctx, "v10", "editor-saved");
    e2e_key(&ctx, "ret");
    e2e_type(&ctx, "echo E2E_CLIP_OK > /tmp/e2e-clip.txt");
    e2e_sleep_ms(300);
    e2e_key(&ctx, "ctrl-c");
    e2e_sleep_ms(300);
    e2e_shot(&ctx, "v10", "editor-copied");

    double_click_until_change(&ctx, 54, 156, "term-for-clip", 0.002);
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
    e2e_shot(&ctx, "v10", "terminal-cmd");

    /* ---- workspaces ------------------------------------------------- */
    e2e_shot(&ctx, "v10", "ws1-before");
    e2e_click(&ctx, 1228, 695);
    d = e2e_wait_shot_diff(&ctx, "v10", "ws1-before", "ws2", 0.01, 4000);
    e2e_click(&ctx, 1200, 695);
    {
        double back = e2e_wait_shot_diff(&ctx, "v10", "ws2", "ws1-after", 0.01, 4000);
        e2e_check(&ctx, "workspaces", d >= 0.01 && back >= 0.01,
                  "workspace 1 -> 2 -> 1 via the taskbar switcher");
        e2e_logf(&ctx, "workspace diffs %.4f / %.4f", d, back);
    }
    /* Let the workspace repaint settle before the lock reference shot. */
    e2e_wait_stable(&ctx, "v10", 5000);

    /* ---- lock screen: wrong + right password ----------------------- */
    e2e_shot(&ctx, "v10", "pre-lock");
    run_krunner_action(&ctx, "lock", 900);
    d = e2e_wait_shot_diff(&ctx, "v10", "pre-lock", "locked", 0.01, 4000);
    e2e_check(&ctx, "lock-screen", d >= 0.01, "KRunner Lock Session showed the lock screen");
    e2e_type(&ctx, "wrong");
    e2e_key(&ctx, "ret");
    e2e_sleep_ms(600);
    e2e_shot(&ctx, "v10", "lock-wrong");
    {
        double still_locked = e2e_shot_diff(&ctx, "v10", "pre-lock", "lock-wrong", 40, 4);
        e2e_check(&ctx, "lock-wrong-password", still_locked >= 0.01,
                  "wrong password kept the session locked");
    }
    e2e_type(&ctx, "root");
    e2e_key(&ctx, "ret");
    {
        double unlocked = e2e_wait_shot_restore(&ctx, "v10", "pre-lock", "unlocked", 0.03, 5000);
        d = e2e_shot_diff(&ctx, "v10", "lock-wrong", "unlocked", 40, 4);
        e2e_check(&ctx, "unlock-right-password", unlocked < 0.03 && d >= 0.01,
                  "root password restored the running session");
        e2e_logf(&ctx, "unlock diff vs pre-lock=%.4f", unlocked);
    }

    /* ---- settings persistence: switch to the dark theme ------------ */
    {
        int opened = 0;
        int changed = 0;
        if (menu_item_until_change(&ctx, 114, "settings", 0.01)) {
            opened = 1;
        }
        if (opened) {
            /* One click on Midnight Dark and a long poll: a retry would find
             * the theme already switched and read it as no change. */
            int before;
            /* Wait for the Applications menu to finish closing so the first
             * click on the modal settings window is not eaten dismissing it. */
            e2e_wait_stable(&ctx, "v10", 4000);
            e2e_shot(&ctx, "v10", "pre-theme-0");
            before = shot_panel_luma(&ctx, "pre-theme-0");
            e2e_click(&ctx, 294, 181);
            e2e_wait_shot_diff(&ctx, "v10", "pre-theme-0", "settings-dark", 0.01, 8000);
            e2e_sleep_ms(500);
            e2e_shot(&ctx, "v10", "settings-dark");
            changed = shot_panel_luma(&ctx, "settings-dark") >= 0 &&
                      shot_panel_luma(&ctx, "settings-dark") < before - 60;
            e2e_logf(&ctx, "panel luma %d -> %d", before, shot_panel_luma(&ctx, "settings-dark"));
        }
        e2e_check(&ctx, "settings-persist-change", opened && changed,
                  "settings window applied the Midnight Dark theme");
        e2e_logf(&ctx, "settings opened=%d theme changed=%d", opened, changed);
    }

    /* ---- crash recovery + sustained operation ---------------------- */
    double_click_until_change(&ctx, 54, 156, "crash-term", 0.002);
    e2e_click(&ctx, 300, 250);
    e2e_sleep_ms(300);
    e2e_type(&ctx, "kill -9 $$");
    e2e_key(&ctx, "ret");
    e2e_sleep_ms(600);
    e2e_shot(&ctx, "v10", "after-crash");
    double_click_until_change(&ctx, 54, 156, "recover-term", 0.002);
    e2e_click(&ctx, 300, 250);
    e2e_sleep_ms(300);
    e2e_type(&ctx, "echo E2E_RECOVER_OK > /tmp/e2e-recover.txt");
    e2e_key(&ctx, "ret");
    e2e_sleep_ms(500);
    e2e_shot(&ctx, "v10", "recovered");
    d = e2e_shot_diff(&ctx, "v10", "settings-dark", "recovered", 40, 4);
    e2e_check(&ctx, "app-crash-recovery", d >= 0.002,
              "desktop stayed alive and a new terminal opened after the child shell was killed");

    {
        for (int i = 0; i < 14; i++) {
            e2e_move_to(&ctx, (i % 2 == 0) ? 300 : 980, (i % 3 == 0) ? 520 : 300);
            e2e_sleep_ms(500);
        }
        e2e_shot(&ctx, "v10", "sustained");
        e2e_shot_stats(&ctx, "v10", "sustained", &nb, &colors, &w, &h);
        d = 0.0;
        for (int attempt = 0; attempt < 6 && d < 0.00005; attempt++) {
            e2e_move_to(&ctx, (attempt % 2 == 0) ? 200 : 600, (attempt % 2 == 0) ? 600 : 180);
            e2e_sleep_ms(400);
            e2e_shot(&ctx, "v10", "sustained-b");
            d = e2e_shot_diff(&ctx, "v10", "sustained", "sustained-b", 30, 1);
        }
        e2e_check(&ctx, "sustained-operation", nb >= 0.05 && d >= 0.00005,
                  "desktop remained live and responsive after repeated interaction");
        e2e_logf(&ctx, "sustained cursor diff=%.5f", d);
    }

    /* ---- end the session, then exit the greeter to the shell ------- */
    {
        int logged_out = 0;
        for (int attempt = 0; attempt < 3; attempt++) {
            ctx.serial_len = 0;
            ctx.serial_buf[0] = '\0';
            run_krunner_action(&ctx, "log out", 1200);
            if (e2e_serial_expect(&ctx, "REUNIX_SESSION_LOGOUT", 8000)) {
                logged_out = 1;
                break;
            }
            e2e_sleep_ms(300);
        }
        if (!logged_out) {
            e2e_check(&ctx, "logout-shell-prompt", 0,
                      "Log Out did not close the UDE session");
        } else {
            int got_shell = 0;
            e2e_serial_expect(&ctx, "REUNIX_GREETER_READY", 8000);
            for (int i = 0; i < 18 && !got_shell; i++) {
                /* The greeter reopens after logout; try the greeter exit keys
                 * and a console interrupt to get back to the shell. */
                static const char *const exit_keys[] = {"esc", "ctrl-q", "ctrl-c"};
                e2e_sleep_ms(300);
                e2e_key(&ctx, exit_keys[i % 3]);
                if (e2e_serial_expect(&ctx, "# ", 700)) {
                    got_shell = 1;
                }
            }
            if (got_shell) {
                e2e_serial_shell(&ctx, "echo E2E_LOGOUT_OK", out, sizeof(out), 5000);
                e2e_check(&ctx, "logout-shell-prompt", strstr(out, "E2E_LOGOUT_OK") != NULL,
                          "Exiting the UDE session and greeter returned to the V10 shell prompt");
            } else {
                e2e_check(&ctx, "logout-shell-prompt", 0,
                          "Exiting the greeter did not return to the console shell");
            }
        }
    }

    /* ---- read back files created in the desktop -------------------- */
    {
        static const struct {
            const char *path;
            const char *check;
            const char *needle;
            const char *detail;
        } files[] = {
            {"/tmp/notes.txt", "editor-save-readback", "E2E_V7_EDITOR_OK", /* NOSONAR */
             "Ctrl+S in UDE Editor wrote /tmp/notes.txt"},
            {"/tmp/e2e-term.txt", "terminal-execution", "E2E_TERM_OK", /* NOSONAR */
             "command typed in the UDE Terminal executed in the real V10 shell"},
            {"/tmp/e2e-clip.txt", "clipboard-copy-paste", "E2E_CLIP_OK", /* NOSONAR */
             "Editor Ctrl+C line copied and pasted into Terminal with Ctrl+V"},
            {"/tmp/e2e-recover.txt", "app-crash-recovery-file", "E2E_RECOVER_OK", /* NOSONAR */
             "post-crash terminal wrote /tmp/e2e-recover.txt"},
        };
        for (size_t i = 0; i < sizeof(files) / sizeof(files[0]); i++) {
            char cmd[128];
            snprintf(cmd, sizeof(cmd), "cat %s 2>&1", files[i].path);
            e2e_serial_shell(&ctx, cmd, out, sizeof(out), 5000);
            e2e_check(&ctx, files[i].check, strstr(out, files[i].needle) != NULL,
                      files[i].detail);
        }
    }

    e2e_serial_shell(&ctx, "cat /etc/reunix_prefs_root 2>&1", out, sizeof(out), 5000);
    e2e_logf(&ctx, "prefs: %s", out);

    /* ---- logout + login again, verify settings survived ------------ */
    ude_login_after_logout(&ctx);
    e2e_shot(&ctx, "v10", "relogin");
    e2e_shot_stats(&ctx, "v10", "relogin", &nb, &colors, &w, &h);
    d = e2e_shot_diff(&ctx, "v10", "unlocked", "relogin", 40, 4);
    e2e_check(&ctx, "logout-login", nb >= 0.05 && d >= 0.01,
              "relaunching UDE and signing in with root/root starts a fresh session");
    {
        int luma_before = shot_panel_luma(&ctx, "unlocked");
        int luma_dark = shot_panel_luma(&ctx, "settings-dark");
        int luma_relogin = shot_panel_luma(&ctx, "relogin");
        e2e_logf(&ctx, "panel luma unlocked=%d dark=%d relogin=%d", luma_before, luma_dark,
                 luma_relogin);
        e2e_check(&ctx, "settings-persistence",
                  luma_before >= 0 && luma_dark >= 0 && luma_before > luma_dark + 60 &&
                      luma_relogin >= 0 && luma_relogin < luma_before - 60,
                  "saved dark theme survives logout and a fresh UDE sign-in");
    }

    e2e_close_fd(&ctx.serial_fd);
    e2e_stop_qemu(&ctx);
    return e2e_finish(&ctx);
}
