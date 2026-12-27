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

int main(int argc, char **argv) {
    e2e ctx;
    char monitor_sock[E2E_PATH_CAP];
    char log_path[E2E_PATH_CAP];
    char image[E2E_PATH_CAP];
    char workdir[E2E_PATH_CAP];
    char evidence[E2E_PATH_CAP];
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
    snprintf(monitor_sock, sizeof(monitor_sock), "%s/monitor.sock", workdir);
    snprintf(log_path, sizeof(log_path), "%s/kde-e2e.log", evidence);
    unlink(monitor_sock);
    if (!e2e_init(&ctx, "kde112", workdir, evidence, log_path)) {
        return 2;
    }
    e2e_logf(&ctx, "KDE 1.1.2 e2e: image=%s telnet=%d", image, telnet_port);

    if (!e2e_spawn_unixware(&ctx, image, monitor_sock, "ReUnix KDE 1.1.2 e2e", "96", telnet_port)) {
        e2e_check(&ctx, "boot-kde-session", 0, "failed to launch LEMU qemu-system-i386");
        return e2e_finish(&ctx);
    }
    if (!e2e_monitor_open(&ctx, monitor_sock)) {
        e2e_check(&ctx, "boot-kde-session", 0, "QEMU monitor did not open");
        e2e_stop_qemu(&ctx);
        return e2e_finish(&ctx);
    }

    e2e_check(&ctx, "boot-kde-session",
              e2e_wait_desktop(&ctx, "kde", 70, 2000, &nb, &colors, &w, &h),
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

    {
        static const struct {
            const char *check;
            const char *cmd;
            const char *needle;
            const char *detail;
        } procs[] = {
            {"kde-kwm-running", "ps -ef | awk '/[k]wm/ {print $8}'", "kwm",
             "KDE window manager kwm is running"},
            {"kde-kpanel-running", "ps -ef | awk '/[k]panel/ {print $8}'", "kpanel",
             "KDE panel kpanel is running"},
            {"kde-kfm-running", "ps -ef | awk '/[k]fm/ {print $8}'", "kfm",
             "KDE file manager kfm is running"},
            {"kde-kvt-running", "ps -ef | awk '/[k]vt/ {print $8}'", "kvt",
             "KDE terminal kvt is running"},
            {"kde-kedit-running", "ps -ef | awk '/[k]edit/ {print $8}'", "kedit",
             "KDE editor kedit is running"},
            {"kde-kcalc-running", "ps -ef | awk '/[k]calc/ {print $8}'", "kcalc",
             "KDE calculator kcalc is running"},
        };
        for (size_t i = 0; i < sizeof(procs) / sizeof(procs[0]); i++) {
            e2e_check(&ctx, procs[i].check,
                      e2e_guest_has(&ctx, procs[i].cmd, procs[i].needle, out, sizeof(out)),
                      procs[i].detail);
        }
    }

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
    e2e_shot(&ctx, "kde", "hybrid-ed");
    d = e2e_shot_diff(&ctx, "kde", "boot", "hybrid-ed", 40, 4);
    e2e_check(&ctx, "hybrid-ed-window",
              e2e_guest_has(&ctx, "ps -ef | awk '/[r]eunix-ed/ {print $8}'", "reunix-ed", out,
                        sizeof(out)),
              "hybrid reunix-ed window launched on DISPLAY=:0");
    e2e_telnet_shell(&ctx,
                     "(DISPLAY=:0 /work/reunix/bin/reunix-fm /work/reunix >/work/reunix/e2e-fm.log 2>&1 &);"
                     "sleep 3; echo LAUNCHED",
                     out, sizeof(out), 20000);
    e2e_sleep_ms(1200);
    e2e_shot(&ctx, "kde", "hybrid-fm");
    e2e_check(&ctx, "hybrid-fm-window",
              e2e_guest_has(&ctx, "ps -ef | awk '/[r]eunix-fm/ {print $8}'", "reunix-fm", out,
                        sizeof(out)),
              "hybrid reunix-fm window launched on DISPLAY=:0");
    {
        double d2 = e2e_shot_diff(&ctx, "kde", "hybrid-ed", "hybrid-fm", 40, 4);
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
