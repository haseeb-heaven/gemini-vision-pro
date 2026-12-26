/* ReUnix project code; not part of original AT&T Unix. */
/* Workstream 7: automated end-to-end validation of the KDE 1.1.2 image
 * (v0.1.0-kde112) on AT&T System V R4.2 (UnixWare 1.0). */

#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE

#include "e2e_common.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static char *shot_path(e2e *ctx, const char *name, char *buf, size_t cap) {
    snprintf(buf, cap, "%s/kde-%s.ppm", ctx->workdir, name);
    return buf;
}

static double shot_diff(e2e *ctx, const char *a, const char *b, int threshold, int step) {
    char pa[E2E_PATH_CAP];
    char pb[E2E_PATH_CAP];
    return e2e_ppm_diff_files(shot_path(ctx, a, pa, sizeof(pa)),
                              shot_path(ctx, b, pb, sizeof(pb)), threshold, step);
}

static void shot(e2e *ctx, const char *name) {
    char ev[E2E_PATH_CAP];
    snprintf(ev, sizeof(ev), "kde-%s", name);
    if (!e2e_screendump(ctx, ev, ctx->evidence)) {
        e2e_screendump(ctx, ev, NULL);
    }
}

static int shot_stats(e2e *ctx, const char *name, double *nonblack, int *colors, int *w, int *h) {
    char path[E2E_PATH_CAP];
    e2e_ppm ppm;
    *nonblack = 0.0;
    *colors = 0;
    snprintf(path, sizeof(path), "%s/kde-%s.ppm", ctx->workdir, name);
    if (!e2e_ppm_load(path, &ppm)) {
        return 0;
    }
    e2e_ppm_stats(&ppm, nonblack, colors);
    *w = ppm.width;
    *h = ppm.height;
    e2e_ppm_free(&ppm);
    return 1;
}

static int guest_has(e2e *ctx, const char *cmd, const char *needle, char *out, size_t cap) {
    int ok = e2e_telnet_shell(ctx, cmd, out, cap, 15000);
    return ok && strstr(out, needle) != NULL;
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
    double d;
    double nb;
    int colors;
    int w;
    int h;

    if (argc < 5) {
        fprintf(stderr, "usage: %s <kde112-image> <workdir> <evidence-dir> <telnet-port>\n",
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
    snprintf(log_path, sizeof(log_path), "%s/kde-e2e.log", evidence);
    unlink(monitor_sock);
    if (!e2e_init(&ctx, "kde112", workdir, evidence, log_path)) {
        return 2;
    }
    e2e_logf(&ctx, "KDE 1.1.2 e2e: image=%s telnet=%d", image, telnet_port);

    snprintf(drive_arg, sizeof(drive_arg), "file=%s,if=none,id=hd0,format=qcow2", image);
    snprintf(netdev_arg, sizeof(netdev_arg),
             "user,id=n0,net=192.168.1.0/24,host=192.168.1.10,dns=192.168.1.1,"
             "hostfwd=tcp:127.0.0.1:%d-192.168.1.112:23",
             telnet_port);
    snprintf(monitor_arg, sizeof(monitor_arg), "unix:%s,server=on,wait=off", monitor_sock);
    qargv[qargc++] = qemu_bin;
    qargv[qargc++] = "-name"; qargv[qargc++] = "ReUnix KDE 1.1.2 e2e";
    qargv[qargc++] = "-M"; qargv[qargc++] = "pc-i440fx-11.2";
    qargv[qargc++] = "-cpu"; qargv[qargc++] = "pentium";
    qargv[qargc++] = "-m"; qargv[qargc++] = "96";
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
        e2e_check(&ctx, "boot-kde-session", 0, "failed to launch LEMU qemu-system-i386");
        return e2e_finish(&ctx);
    }
    if (!e2e_monitor_open(&ctx, monitor_sock)) {
        e2e_check(&ctx, "boot-kde-session", 0, "QEMU monitor did not open");
        e2e_stop_qemu(&ctx);
        return e2e_finish(&ctx);
    }

    w = 0;
    h = 0;
    nb = 0.0;
    colors = 0;
    for (int i = 0; i < 70; i++) {
        e2e_sleep_ms(2000);
        shot(&ctx, "boot");
        if (shot_stats(&ctx, "boot", &nb, &colors, &w, &h) && colors >= 12 && nb >= 0.05) {
            break;
        }
    }
    e2e_check(&ctx, "boot-kde-session", nb >= 0.05 && colors >= 12,
              "SVR4.2 booted straight into the graphical KDE 1.1.2 session");
    e2e_logf(&ctx, "screen %dx%d nonblack=%.3f colors=%d", w, h, nb, colors);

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

    e2e_check(&ctx, "kde-kwm-running",
              guest_has(&ctx, "ps -ef | awk '/[k]wm/ {print $8}'", "kwm", out, sizeof(out)),
              "KDE window manager kwm is running");
    e2e_check(&ctx, "kde-kpanel-running",
              guest_has(&ctx, "ps -ef | awk '/[k]panel/ {print $8}'", "kpanel", out, sizeof(out)),
              "KDE panel kpanel is running");
    e2e_check(&ctx, "kde-kfm-running",
              guest_has(&ctx, "ps -ef | awk '/[k]fm/ {print $8}'", "kfm", out, sizeof(out)),
              "KDE file manager kfm is running");
    e2e_check(&ctx, "kde-kvt-running",
              guest_has(&ctx, "ps -ef | awk '/[k]vt/ {print $8}'", "kvt", out, sizeof(out)),
              "KDE terminal kvt is running");
    e2e_check(&ctx, "kde-kedit-running",
              guest_has(&ctx, "ps -ef | awk '/[k]edit/ {print $8}'", "kedit", out, sizeof(out)),
              "KDE editor kedit is running");
    e2e_check(&ctx, "kde-kcalc-running",
              guest_has(&ctx, "ps -ef | awk '/[k]calc/ {print $8}'", "kcalc", out, sizeof(out)),
              "KDE calculator kcalc is running");

    /* Hybrid ORIGINAL / MODERN apps in the KDE session. */
    e2e_telnet_shell(&ctx, "ls -l /work/reunix/bin/reunix-ed /work/reunix/bin/reunix-fm", out,
                     sizeof(out), 15000);
    e2e_check(&ctx, "hybrid-apps-installed",
              strstr(out, "reunix-ed") != NULL && strstr(out, "reunix-fm") != NULL,
              "hybrid C11 reunix-ed and reunix-fm binaries present in the image");
    e2e_telnet_shell(&ctx,
                     "printf 'original system v line\\n' > /work/reunix/e2e-kde.txt;"
                     "(DISPLAY=:0 /work/reunix/bin/reunix-ed /work/reunix/e2e-kde.txt "
                     "--auto-edit 'e2e-kde-hybrid-ok' --auto-exit 90000 >/work/reunix/e2e-ed.log 2>&1 &);"
                     "sleep 3; echo LAUNCHED",
                     out, sizeof(out), 25000);
    e2e_sleep_ms(1200);
    shot(&ctx, "hybrid-ed");
    d = shot_diff(&ctx, "boot", "hybrid-ed", 40, 4);
    e2e_check(&ctx, "hybrid-ed-window",
              guest_has(&ctx, "ps -ef | awk '/[r]eunix-ed/ {print $8}'", "reunix-ed", out,
                        sizeof(out)),
              "hybrid reunix-ed window launched on DISPLAY=:0");
    e2e_telnet_shell(&ctx,
                     "(DISPLAY=:0 /work/reunix/bin/reunix-fm /work/reunix >/work/reunix/e2e-fm.log 2>&1 &);"
                     "sleep 3; echo LAUNCHED",
                     out, sizeof(out), 20000);
    e2e_sleep_ms(1200);
    shot(&ctx, "hybrid-fm");
    e2e_check(&ctx, "hybrid-fm-window",
              guest_has(&ctx, "ps -ef | awk '/[r]eunix-fm/ {print $8}'", "reunix-fm", out,
                        sizeof(out)),
              "hybrid reunix-fm window launched on DISPLAY=:0");
    {
        double d2 = shot_diff(&ctx, "hybrid-ed", "hybrid-fm", 40, 4);
        e2e_check(&ctx, "hybrid-windows-visible", d >= 0.002 && d2 >= 0.002,
                  "hybrid windows changed the KDE desktop framebuffer");
        e2e_logf(&ctx, "hybrid diffs ed=%.4f fm=%.4f", d, d2);
    }

    /* ORIGINAL lock/logout hooks from the AT&T Unix base. */
    e2e_telnet_shell(&ctx,
                     "for f in /work/kdehome/Desktop/*.kdelnk; do echo ==== $f; cat $f; done 2>&1",
                     out, sizeof(out), 15000);
    e2e_check(&ctx, "lock-logout-entries",
              strstr(out, "Lock Screen") != NULL && strstr(out, "Log Out") != NULL,
              "ORIGINAL labelled Lock Screen and Log Out KDE desktop entries present");
    e2e_telnet_shell(&ctx,
                     "test -x /usr/X/bin/xlock && echo XLOCK_OK || echo XLOCK_NO",
                     out, sizeof(out), 15000);
    e2e_check(&ctx, "lock-screen-hook", strstr(out, "XLOCK_OK") != NULL,
              "/usr/X/bin/xlock (AT&T X11R5) exists in the image");
    e2e_telnet_shell(&ctx,
                     "test -x /work/reunix/bin/reunix-logout.sh && echo LOGOUT_OK || echo LOGOUT_NO",
                     out, sizeof(out), 15000);
    {
        int logout_helper = strstr(out, "LOGOUT_OK") != NULL;
        e2e_telnet_shell(&ctx,
                         "test -f /etc/rc2.d/xdm.disabled && echo XDM_DISABLED || echo XDM_NO",
                         out, sizeof(out), 15000);
        e2e_check(&ctx, "logout-hook",
                  logout_helper && strstr(out, "XDM_DISABLED") != NULL,
                  "xdm logout helper and direct-session autostart hook present");
    }
    e2e_logf(&ctx, "lock/logout hooks checked");

    e2e_close_fd(&ctx.telnet_fd);
    e2e_close_fd(&ctx.monitor_fd);
    e2e_stop_qemu(&ctx);
    return e2e_finish(&ctx);
}
