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

static char *shot_path(e2e *ctx, const char *name, char *buf, size_t cap) {
    snprintf(buf, cap, "%s/svr4-%s.ppm", ctx->workdir, name);
    return buf;
}

static double shot_diff(e2e *ctx, const char *a, const char *b, int threshold, int step) {
    char pa[E2E_PATH_CAP], pb[E2E_PATH_CAP];
    return e2e_ppm_diff_files(shot_path(ctx, a, pa, sizeof(pa)),
                              shot_path(ctx, b, pb, sizeof(pb)), threshold, step);
}

static void shot(e2e *ctx, const char *name) {
    char ev[E2E_PATH_CAP];
    snprintf(ev, sizeof(ev), "svr4-%s", name);
    if (!e2e_screendump(ctx, ev, ctx->evidence)) {
        e2e_screendump(ctx, ev, NULL);
    }
}

static int shot_stats(e2e *ctx, const char *name, double *nonblack, int *colors, int *w, int *h) {
    char path[E2E_PATH_CAP];
    e2e_ppm ppm;
    *nonblack = 0.0;
    *colors = 0;
    snprintf(path, sizeof(path), "%s/svr4-%s.ppm", ctx->workdir, name);
    if (!e2e_ppm_load(path, &ppm)) {
        return 0;
    }
    e2e_ppm_stats(&ppm, nonblack, colors);
    *w = ppm.width;
    *h = ppm.height;
    e2e_ppm_free(&ppm);
    return 1;
}

static void open_applications_menu(e2e *ctx) {
    e2e_click(ctx, 173, 17);
    e2e_sleep_ms(1200);
}

static int open_menu_verified(e2e *ctx) {
    int attempt;
    char pre[64];
    for (attempt = 0; attempt < 3; attempt++) {
        snprintf(pre, sizeof(pre), "premenu-%d", attempt);
        shot(ctx, pre);
        open_applications_menu(ctx);
        shot(ctx, "menu");
        if (shot_diff(ctx, pre, "menu", 40, 4) >= 0.01) {
            return 1;
        }
        e2e_key(ctx, "esc");
        e2e_sleep_ms(400);
    }
    return 0;
}

static int launch_menu_item(e2e *ctx, int item_y, const char *out_name) {
    int attempt;
    for (attempt = 0; attempt < 3; attempt++) {
        if (!open_menu_verified(ctx)) {
            continue;
        }
        e2e_click(ctx, 188, item_y);
        e2e_sleep_ms(1500);
        shot(ctx, out_name);
        if (shot_diff(ctx, "menu", out_name, 40, 4) >= 0.01) {
            return 1;
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    e2e ctx;
    char monitor_sock[E2E_PATH_CAP];
    char log_path[E2E_PATH_CAP];
    char qemu_bin[E2E_PATH_CAP];
    char image[E2E_PATH_CAP];
    char workdir[E2E_PATH_CAP];
    char evidence[E2E_PATH_CAP];
    static char drive_arg[E2E_PATH_CAP + 64];
    static char netdev_arg[512];
    static char monitor_arg[E2E_PATH_CAP + 64];
    char *qargv[40];
    int qargc = 0;
    int telnet_port;
    char out[8192];
    double nb;
    int colors, w, h;
    int i;

    if (argc < 5) {
        fprintf(stderr, "usage: %s <svr4-image> <workdir> <evidence-dir> <telnet-port>\n",
                argv[0]);
        return 2;
    }
    snprintf(image, sizeof(image), "%s", argv[1]);
    snprintf(workdir, sizeof(workdir), "%s", argv[2]);
    snprintf(evidence, sizeof(evidence), "%s", argv[3]);
    telnet_port = atoi(argv[4]);
    if (getenv("REUNIX_E2E_LEMU_QEMU") != NULL) {
        snprintf(qemu_bin, sizeof(qemu_bin), "%s", getenv("REUNIX_E2E_LEMU_QEMU"));
    } else {
        const char *kit = getenv("REUNIX_UNIXWARE_KIT");
        if (kit != NULL) {
            snprintf(qemu_bin, sizeof(qemu_bin), "%s/bin/macos-arm64/qemu-system-i386", kit);
        } else {
            snprintf(qemu_bin, sizeof(qemu_bin), "%s/.capy/work/sysv/unixware10/unixware10x86-lemu/bin/macos-arm64/qemu-system-i386",
                     getenv("HOME") != NULL ? getenv("HOME") : "");
        }
    }
    snprintf(monitor_sock, sizeof(monitor_sock), "%s/monitor.sock", workdir);
    snprintf(log_path, sizeof(log_path), "%s/svr4-desktop-e2e.log", evidence);
    unlink(monitor_sock);
    if (!e2e_init(&ctx, "svr4-desktop", workdir, evidence, log_path)) {
        return 2;
    }
    e2e_logf(&ctx, "ReUnix Desktop 1.0 e2e: image=%s telnet=%d", image, telnet_port);

    snprintf(drive_arg, sizeof(drive_arg), "file=%s,if=none,id=hd0,format=qcow2", image);
    snprintf(netdev_arg, sizeof(netdev_arg),
             "user,id=n0,net=192.168.1.0/24,host=192.168.1.10,dns=192.168.1.1,"
             "hostfwd=tcp:127.0.0.1:%d-192.168.1.112:23",
             telnet_port);
    snprintf(monitor_arg, sizeof(monitor_arg), "unix:%s,server=on,wait=off", monitor_sock);
    qargv[qargc++] = qemu_bin;
    qargv[qargc++] = "-name"; qargv[qargc++] = "ReUnix Desktop 1.0 e2e";
    qargv[qargc++] = "-M"; qargv[qargc++] = "pc-i440fx-11.2";
    qargv[qargc++] = "-cpu"; qargv[qargc++] = "pentium";
    qargv[qargc++] = "-m"; qargv[qargc++] = "128";
    qargv[qargc++] = "-rtc"; qargv[qargc++] = "base=localtime";
    qargv[qargc++] = "-vga"; qargv[qargc++] = "std";
    qargv[qargc++] = "-display"; qargv[qargc++] = "none";
    qargv[qargc++] = "-drive"; qargv[qargc++] = drive_arg;
    qargv[qargc++] = "-device";
    qargv[qargc++] = "ide-hd,drive=hd0,bus=ide.0,unit=0,cyls=987,heads=16,secs=63,"
                     "bios-chs-trans=none,cmd-during-drq=on";
    qargv[qargc++] = "-drive"; qargv[qargc++] = "if=floppy,index=0,id=fd0";
    qargv[qargc++] = "-global"; qargv[qargc++] = "isa-fdc.fallback=144";
    qargv[qargc++] = "-boot"; qargv[qargc++] = "order=c,menu=off";
    qargv[qargc++] = "-serial"; qargv[qargc++] = "null";
    qargv[qargc++] = "-netdev"; qargv[qargc++] = netdev_arg;
    qargv[qargc++] = "-device"; qargv[qargc++] = "wd8003,netdev=n0,iobase=0x300,irq=3";
    qargv[qargc++] = "-monitor"; qargv[qargc++] = monitor_arg;
    qargv[qargc] = NULL;

    if (!e2e_spawn_qemu(&ctx, qargv)) {
        e2e_check(&ctx, "boot-desktop", 0, "failed to launch LEMU qemu-system-i386");
        return e2e_finish(&ctx);
    }
    if (!e2e_monitor_open(&ctx, monitor_sock)) {
        e2e_check(&ctx, "boot-desktop", 0, "QEMU monitor did not open");
        e2e_stop_qemu(&ctx);
        return e2e_finish(&ctx);
    }

    /* Wait for the graphical desktop to replace the text boot screen. */
    w = 0;
    h = 0;
    nb = 0.0;
    colors = 0;
    for (i = 0; i < 60; i++) {
        e2e_sleep_ms(2000);
        shot(&ctx, "boot");
        if (shot_stats(&ctx, "boot", &nb, &colors, &w, &h) && colors >= 12 && nb >= 0.05) {
            break;
        }
    }
    e2e_check(&ctx, "boot-desktop", nb >= 0.05 && colors >= 12,
              "SVR4.2 booted straight into the ReUnix Desktop 1.0 framebuffer");
    e2e_logf(&ctx, "screen %dx%d nonblack=%.3f colors=%d", w, h, nb, colors);
    if (w <= 0 || h <= 0) {
        w = 1024;
        h = 768;
    }
    ctx.screen_w = w;
    ctx.screen_h = h;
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

    /* Applications menu: open it, then launch Files / Editor / System Info. */
    {
        int menu_ok = open_menu_verified(&ctx);
        e2e_check(&ctx, "applications-menu", menu_ok,
                  "Applications menu opened from the panel");
    }
    e2e_check(&ctx, "launch-files", launch_menu_item(&ctx, 113, "files"),
              "Files window opened from Applications menu");
    e2e_check(&ctx, "launch-editor", launch_menu_item(&ctx, 169, "editor"),
              "Text Editor window opened from Applications menu");

    /* Type into the editor and Ctrl+S, then verify the file on disk. */
    {
        int saved = 0;
        int attempt;
        for (attempt = 0; attempt < 3 && !saved; attempt++) {
            e2e_click(&ctx, 600, 350);
            e2e_sleep_ms(400);
            e2e_type(&ctx, "e2e-svr4-editor-ok");
            e2e_sleep_ms(300);
            e2e_key(&ctx, "ctrl-s");
            e2e_sleep_ms(1000);
            shot(&ctx, "editor-saved");
            e2e_telnet_shell(&ctx, "cat /work/reunix/notes.txt", out, sizeof(out), 15000);
            if (strstr(out, "e2e-svr4-editor-ok") != NULL) {
                saved = 1;
            }
        }
        e2e_check(&ctx, "editor-save-file", saved,
                  "Ctrl+S wrote the editor buffer to /work/reunix/notes.txt");
    }

    e2e_check(&ctx, "launch-system-info", launch_menu_item(&ctx, 273, "info"),
              "System Info window opened from Applications menu");

    e2e_telnet_shell(&ctx, "ps -ef | egrep 'uname|reunix-desktop' | grep -v grep", out,
                     sizeof(out), 15000);
    e2e_logf(&ctx, "process check: %s", out);

    e2e_close_fd(&ctx.telnet_fd);
    e2e_close_fd(&ctx.monitor_fd);
    e2e_stop_qemu(&ctx);
    return e2e_finish(&ctx);
}
