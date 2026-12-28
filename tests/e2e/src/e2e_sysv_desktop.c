/* ReUnix project code; not part of original AT&T Unix. */
/* Workstream 7: automated end-to-end validation of the ReUnix Desktop 1.0
 * Preview image (v0.1.1-sysv-desktop) on AT&T System V R4.2 (UnixWare 1.0). */

#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE

#include "e2e_common.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int menu_is_open;

/* The bottom-right corner of the Applications card is only covered by the
 * menu itself; the wallpaper there is (63, 0, 127) in the VGA256 palette. */
static int menu_visible(e2e *ctx) {
    char path[E2E_PATH_CAP];
    e2e_ppm ppm;
    int open = 0;
    if (!e2e_screendump(ctx, "svr4-menu-probe", NULL)) {
        return 0;
    }
    snprintf(path, sizeof(path), "%s/svr4-menu-probe.ppm", ctx->workdir);
    if (e2e_ppm_load(path, &ppm)) {
        if (ppm.width > 350 && ppm.height > 960) {
            const unsigned char *p =
                ppm.pixels + ((size_t)960 * (size_t)ppm.width + 350) * 3;
            int dr = (int)p[0] - 63;
            int dg = (int)p[1];
            int db = (int)p[2] - 127;
            open = (dr * dr + dg * dg + db * db) > 900;
        }
        e2e_ppm_free(&ppm);
    }
    return open;
}

static int open_menu_verified(e2e *ctx) {
    char pre[64];
    if (menu_is_open && menu_visible(ctx)) return 1;
    menu_is_open = 0;
    for (int attempt = 0; attempt < 3; attempt++) {
        if (!menu_visible(ctx)) {
            snprintf(pre, sizeof(pre), "premenu-%d", attempt);
            e2e_shot(ctx, "svr4", pre);
            e2e_click(ctx, 173, 17);
            /* The Applications dropdown covers a wide area: require a large
             * framebuffer delta so a hover highlight is not mistaken for the
             * open menu. */
            e2e_wait_shot_diff(ctx, "svr4", pre, "menu", 0.05, 8000);
        }
        /* The released desktop maps the menu with a solid background before
         * its first card paint; wait for the framebuffer to settle so the
         * item click is not queued behind a menu repaint. */
        e2e_wait_stable(ctx, "svr4", 8000);
        if (menu_visible(ctx)) {
            e2e_shot(ctx, "svr4", "menu");
            menu_is_open = 1;
            return 1;
        }
        e2e_click(ctx, 1200, 60);
        e2e_sleep_ms(400);
    }
    return 0;
}

static void close_menu_verified(e2e *ctx) {
    if (!menu_is_open) return;
    e2e_click(ctx, 173, 17);
    e2e_sleep_ms(500);
    menu_is_open = 0;
}

static int shot_pixel_changed(e2e *ctx, const char *ref, const char *name, int x, int y) {
    char pa[E2E_PATH_CAP];
    char pb[E2E_PATH_CAP];
    e2e_ppm a;
    e2e_ppm b;
    int changed = 0;
    if (!e2e_ppm_load(e2e_shot_path(ctx, "svr4", ref, pa, sizeof(pa)), &a)) {
        return 0;
    }
    if (!e2e_ppm_load(e2e_shot_path(ctx, "svr4", name, pb, sizeof(pb)), &b)) {
        e2e_ppm_free(&a);
        return 0;
    }
    if (x >= 0 && y >= 0 && x < a.width && y < a.height && x < b.width && y < b.height) {
        const unsigned char *p = a.pixels + ((size_t)y * (size_t)a.width + (size_t)x) * 3;
        const unsigned char *q = b.pixels + ((size_t)y * (size_t)b.width + (size_t)x) * 3;
        int dr = (int)p[0] - (int)q[0];
        int dg = (int)p[1] - (int)q[1];
        int db = (int)p[2] - (int)q[2];
        changed = (dr * dr + dg * dg + db * db) > 900;
    }
    e2e_ppm_free(&a);
    e2e_ppm_free(&b);
    return changed;
}

static int wait_editor_window(e2e *ctx) {
    for (int waited = 0; waited < 8000; waited += 250) {
        e2e_sleep_ms(250);
        e2e_shot(ctx, "svr4", "editor");
        if (shot_pixel_changed(ctx, "menu", "editor", 880, 250)) {
            return 1;
        }
    }
    return 0;
}

static int launch_menu_item(e2e *ctx, int item_y, const char *out_name) {
    for (int attempt = 0; attempt < 3; attempt++) {
        if (!open_menu_verified(ctx)) {
            continue;
        }
        e2e_move_to(ctx, 188, item_y);
        e2e_sleep_ms(350);
        e2e_shot(ctx, "svr4", "hover");
        double hover = e2e_shot_diff(ctx, "svr4", "menu", "hover", 40, 4);
        e2e_logf(ctx, "menu item y=%d hover diff=%.5f", item_y, hover);
        if (hover < 0.0001) {
            /* Pointer did not land on the open menu; close it and retry. */
            close_menu_verified(ctx);
            continue;
        }
        if (!e2e_monitor_cmd(ctx, "mouse_button 1")) {
            close_menu_verified(ctx);
            continue;
        }
        e2e_sleep_ms(60);
        e2e_monitor_cmd(ctx, "mouse_button 0");
        menu_is_open = 0;
        if (e2e_wait_shot_diff(ctx, "svr4", "hover", out_name, 0.01, 8000) >= 0.01) {
            e2e_sleep_ms(400);
            e2e_shot(ctx, "svr4", out_name);
            return 1;
        }
    }
    return 0;
}

int main(int argc, char **argv) { /* NOSONAR */
    e2e ctx;
    char monitor_sock[E2E_PATH_CAP];
    char log_path[E2E_PATH_CAP];
    char image[E2E_PATH_CAP];
    char workdir[E2E_PATH_CAP];
    char evidence[E2E_PATH_CAP];
    int telnet_port;
    char out[8192];
    double nb;
    int colors;
    int w;
    int h;

    if (argc < 5) {
        fprintf(stderr, "usage: %s <svr4-image> <workdir> <evidence-dir> <telnet-port>\n",
                argv[0]);
        return 2;
    }
    snprintf(image, sizeof(image), "%s", argv[1]);
    snprintf(workdir, sizeof(workdir), "%s", argv[2]);
    snprintf(evidence, sizeof(evidence), "%s", argv[3]);
    telnet_port = atoi(argv[4]);
    snprintf(monitor_sock, sizeof(monitor_sock), "%s/monitor.sock", workdir);
    snprintf(log_path, sizeof(log_path), "%s/svr4-desktop-e2e.log", evidence);
    unlink(monitor_sock);
    if (!e2e_init(&ctx, "svr4-desktop", workdir, evidence, log_path)) {
        return 2;
    }
    e2e_logf(&ctx, "ReUnix Desktop 1.0 e2e: image=%s telnet=%d", image, telnet_port);

    if (!e2e_spawn_unixware(&ctx, image, monitor_sock, "ReUnix Desktop 1.0 e2e", "128",
                             telnet_port)) {
        e2e_check(&ctx, "boot-desktop", 0, "failed to launch LEMU qemu-system-i386");
        return e2e_finish(&ctx);
    }
    if (!e2e_monitor_open(&ctx, monitor_sock)) {
        e2e_check(&ctx, "boot-desktop", 0, "QEMU monitor did not open");
        e2e_stop_qemu(&ctx);
        return e2e_finish(&ctx);
    }

    /* Wait for the graphical desktop to replace the text boot screen. */
    e2e_check(&ctx, "boot-desktop",
              e2e_wait_desktop(&ctx, "svr4", 90, &nb, &colors, &w, &h),
              "SVR4.2 booted straight into the ReUnix Desktop 1.0 framebuffer");
    e2e_logf(&ctx, "screen %dx%d nonblack=%.3f colors=%d", w, h, nb, colors);
    if (w <= 0 || h <= 0) {
        w = 1024;
        h = 768;
    }
    ctx.pointer_x = w / 2;
    ctx.pointer_y = h / 2;

    if (!e2e_telnet_open(&ctx, telnet_port, 60000)) {
        e2e_check(&ctx, "telnet-console", 0, "guest telnet console did not accept a connection");
        e2e_stop_qemu(&ctx);
        return e2e_finish(&ctx);
    }
    if (!e2e_telnet_login(&ctx)) {
        e2e_check(&ctx, "telnet-console", 0, "user/user then su root login failed");
        e2e_stop_qemu(&ctx);
        return e2e_finish(&ctx);
    }
    e2e_telnet_shell(&ctx, "uname -a", out, sizeof(out), 15000);
    e2e_check(&ctx, "guest-is-att-svr4.2",
              strstr(out, "UNIX_SV") != NULL && strstr(out, "4.2") != NULL,
              "uname reports AT&T UNIX System V Release 4.2");
    e2e_telnet_shell(&ctx, "ps -ef | egrep 'reunix-desktop|/usr/X/bin/X' | grep -v grep", out,
                     sizeof(out), 15000);
    e2e_check(&ctx, "desktop-processes",
              strstr(out, "reunix-desktop") != NULL && strstr(out, "X :0") != NULL,
              "X :0 and /usr/local/bin/reunix-desktop are running");

    /* Let the initial desktop paint settle before relying on framebuffer diffs. */
    e2e_wait_stable(&ctx, "svr4", 15000);

    /* Applications menu: open it, then launch Files / Editor / System Info. */
    {
        int menu_ok = open_menu_verified(&ctx);
        e2e_check(&ctx, "applications-menu", menu_ok,
                  "Applications menu opened from the panel");
        if (menu_ok) close_menu_verified(&ctx);
    }
    e2e_check(&ctx, "launch-files", launch_menu_item(&ctx, 113, "files"),
              "Files window opened from Applications menu");
    /* Start from a clean notes file so editor-save-file proves this run's save. */
    e2e_telnet_shell(&ctx, "rm -f /work/reunix/notes.txt", out, sizeof(out), 15000);
    {
        int editor_ok = 0;
        for (int attempt = 0; attempt < 3 && !editor_ok; attempt++) {
            if (launch_menu_item(&ctx, 169, "editor")) {
                editor_ok = wait_editor_window(&ctx);
            }
            if (!editor_ok) {
                e2e_click(&ctx, 1200, 60);
                e2e_sleep_ms(400);
                menu_is_open = 0;
            }
        }
        e2e_check(&ctx, "launch-editor", editor_ok,
                  "Text Editor window opened from Applications menu");
    }

    /* Type into the editor and Ctrl+S, then verify the file on disk. */
    {
        int saved = 0;
        for (int attempt = 0; attempt < 3; attempt++) {
            /* (880, 250) belongs to the Text Editor only; the Files window
             * ends at x=820, so a late editor paint cannot be missed. */
            e2e_click(&ctx, 880, 250);
            e2e_sleep_ms(600);
            e2e_type(&ctx, "e2e-svr4-editor-ok");
            e2e_sleep_ms(400);
            e2e_key(&ctx, "ctrl-s");
            e2e_sleep_ms(1200);
            e2e_shot(&ctx, "svr4", "editor-saved");
            for (int poll = 0; poll < 4 && !saved; poll++) {
                e2e_telnet_shell(&ctx, "cat /work/reunix/notes.txt", out, sizeof(out), 15000);
                if (strstr(out, "e2e-svr4-editor-ok") != NULL) {
                    saved = 1;
                } else {
                    e2e_sleep_ms(500);
                }
            }
            if (saved) {
                break;
            }
        }
        e2e_check(&ctx, "editor-save-file", saved,
                  "Ctrl+S wrote the editor buffer to /work/reunix/notes.txt");
    }

    e2e_check(&ctx, "launch-system-info", launch_menu_item(&ctx, 845, "info"),
              "System Info window opened from Applications menu");

    e2e_telnet_shell(&ctx, "ps -ef | egrep 'uname|reunix-desktop' | grep -v grep", out,
                     sizeof(out), 15000);
    e2e_logf(&ctx, "process check: %s", out);

    e2e_close_fd(&ctx.telnet_fd);
    e2e_close_fd(&ctx.monitor_fd);
    e2e_stop_qemu(&ctx);
    return e2e_finish(&ctx);
}
