# Verified screenshots

Every image here was captured from a running QEMU guest or a host UDE test
binary; no mock-ups or unverified images are included. All captures are dated
**2026-12-25** unless noted. Originals remain under `docs/evidence/` where
noted; the copies here use showcase-oriented names.

| File | System | Desktop | How it was captured | Date | Evidence source |
|---|---|---|---|---|---|
| `v7-boot-login.png` | Research Unix V7 on IA-32 (`reunix-0.0.4-x86.img`) | None (console) | QEMU 11.2.0 `screendump` after ~6 s boot: V7/x86 boot loader, ReUnix kernel messages (RTC, rootfs, init) and the `ReUnix login:` prompt. | 2026-12-25 | In-repo QEMU capture; base image SHA-256 `d6b34ec940a39cbc38b4efb2a73b2b2004a09e5c398ba4739651aa694c22c0d3`. |
| `v7-login-shell.png` | Research Unix V7 on IA-32 (`reunix-0.0.4-x86.img`) | None (console) | QEMU monitor `sendkey` (`root` + Return twice), then `screendump`: authenticated login, ReUnix 0.0.4 banner and the V7 `#` shell prompt. | 2026-12-25 | In-repo QEMU capture, same image. |
| `ude-account-setup.png` | Research Unix V7 on IA-32 (`reunix-0.0.4-x86.img`) | Native C11 UDE (Breeze Dark) | At the `#` prompt sent `ude` + Return, waited ~6 s, `screendump` (1280×720×32): first-run Account Setup overlay. | 2026-12-25 | In-repo QEMU capture, same image; UDE binary installed by `tools/build-reunix-image.sh`. |
| `ude-lock-screen.png` | Research Unix V7 on IA-32 (`reunix-0.0.4-x86.img` with `feat/lock-screen-session` UDE) | Native C11 UDE (Breeze Dark) | QEMU 11.2.0 `screendump` after `Ctrl+Alt+L`, typing a wrong password and pressing Return: the lock card shows "Locked user: root", the running Files/Terminal windows stay open behind it, and the red status reads "Incorrect password - session stays locked". | 2026-12-26 | `docs/evidence/ude-lock-session-e2e.txt`, serial log `docs/evidence/ude-lock-session-serial.txt` (REUNIX_SESSION_LOCKED → DENIED → UNLOCKED → LOGOUT). |
| `ude-desktop.png` | Research Unix V7 on IA-32 (`reunix-0.0.4-x86.img`) | Native C11 UDE (Breeze Dark) | From Account Setup chose Sign In, entered `root`/`root`, waited ~5 s, `screendump`: logged-in UDE session with top panel, desktop icons, Files and Terminal windows, system monitor and bottom dock. | 2026-12-25 | In-repo QEMU capture, same image. |
| `reunix-original-desktop.png` | ReUnix Original — Research Unix V10 userland + native UDE on IA-32 (`reunix-v10-0.2.1-x86.img`) | ReUnix's own native UDE desktop (plain C, not Xfce) | QEMU 11.2.0 headless boot of release `v0.2.1-v10` (`d31647ce…2cecb`): typed `root`, Tab, `root`, Return on the UDE sign-in card; opened Files and navigated to `/usr/bin`; ran `cal 12 2026` in Terminal; launched System Monitor from the Applications menu; `screendump` (1280×720) → PNG. | 2026-12-27 | In-repo QEMU capture; commands and PNG SHA-256 `dd1e8a6a…b4cfa` in `docs/evidence/reunix-original-desktop-capture.md`. |
| `kde-ude-qemu-desktop.png` | Research Unix V7 on IA-32 (earlier image family) | KDE-style UDE (`feat/kde-style-ude`) | QEMU 11.2.0 `screendump` of the booted disk image after Account Setup: Breeze Dark, panel, Kickoff, task list, clock. | 2026-12-25 | In-repo QEMU capture; see UDE desktop branch history. |
| `kde-ude-qemu-setup.png` | Research Unix V7 on IA-32 (earlier image family) | KDE-style UDE (`feat/kde-style-ude`) | QEMU 11.2.0 `screendump` of the booted disk image on first boot: Account Setup overlay. | 2026-12-25 | In-repo QEMU capture. |
| `kde-ude-kickoff-host.png` | V7x86 UDE host test | KDE-style UDE (`feat/kde-style-ude`) | Host-rendered Kickoff launcher (categories, search, app list, Leave buttons) written by `ude-tests kde-style` as `ude_kde_kickoff.ppm`, converted to PNG. | 2026-12-25 | In-repo host test (`ude-tests kde-style`), not a QEMU capture. |
| `kde-ude-krunner-host.png` | V7x86 UDE host test | KDE-style UDE (`feat/kde-style-ude`) | Host-rendered KRunner overlay (Alt+Space) with ranked results written by `ude-tests kde-style` as `ude_kde_krunner.ppm`, converted to PNG. | 2026-12-25 | In-repo host test (`ude-tests kde-style`), not a QEMU capture. |
| `sysv-kde112-desktop.png` | AT&T UnixWare 1.0 (SVR4.2-derived), `UNIX_SV uxw 4.2 1 i386 386/AT`, QEMU | Real KDE 1.1.2 (`kwm` + `kpanel` + `krootwm`) + Qt 1.44 widget test | QEMU `screendump` of the Stage 3 session started by `tools/sysv/stage3-guest-kde.sh`; shows the KDE panel and the Qt 1.44 test window. | 2026-12-25 | Copy of `docs/evidence/sysv-kde-eval/unixware10-kde112-desktop.png`; see `docs/SYSV_KDE_TRACK.md` §3. |
| `sysv-kde112-session.png` | AT&T UnixWare 1.0 (SVR4.2-derived), `UNIX_SV uxw 4.2 1 i386 386/AT`, QEMU | Real KDE 1.1.2 (`kwm`, `kpanel`, `kfm`, `krootwm`, `kvt`, `kedit`, `kcalc`, `kfind`) | QEMU `screendump` of the Stage 4 session produced by `tools/sysv/kde-desktop.sh`: kpanel, kfm desktop icons, two kfm windows, kcalc, kedit editing `WELCOME.txt`, and kvt showing `uname -a` and the AT&T Bourne shell. | 2026-12-25 | Copy of `docs/evidence/sysv-kde-eval/unixware10-kde112-stage4-session.png`; see `docs/SYSV_KDE_TRACK.md` §4. |
| `sysv-hybrid-editor.png` | AT&T UnixWare 1.0 (SVR4.2-derived), QEMU | KDE 1.1.2 session + HYBRID C11/Xlib editor | QEMU `screendump` during `tools/sysv/hybrid-acceptance.sh`: `[HYBRID] ReUnix Editor` C11/Xlib window driving original `/usr/bin/ed`, showing the saved file and verified status. | 2026-12-25 | Copy of `docs/evidence/sysv-kde-eval/hybrid-acceptance-editor.png`; transcript in `hybrid-acceptance.txt` (PASS), see `docs/HYBRID_APPS.md`. |
| `sysv-hybrid-launcher.png` | AT&T UnixWare 1.0 (SVR4.2-derived), QEMU | KDE 1.1.2 session + HYBRID C11/Xlib launcher | QEMU `screendump` of the C11/Xlib provenance launcher listing ORIGINAL (AT&T System V), MODERN (KDE 1.1.2) and HYBRID entries. | 2026-12-25 | Copy of `docs/evidence/sysv-kde-eval/hybrid-launcher.png`; see `docs/HYBRID_APPS.md`. |
| `sysv-hybrid-files.png` | AT&T UnixWare 1.0 (SVR4.2-derived), QEMU | KDE 1.1.2 session + HYBRID C11/Xlib file utility | QEMU `screendump` of the C11/Xlib file utility showing live `/usr/bin/ls -la /work/reunix` output from the original System V tool. | 2026-12-25 | Copy of `docs/evidence/sysv-kde-eval/hybrid-files.png`; see `docs/HYBRID_APPS.md`. |
| `sysv-xfce38-gtk12-desktop.png` | AT&T UnixWare 1.0 (SVR4.2-derived), `UNIX_SV uxw 4.2 1 i386 386/AT`, QEMU | Xfce 3.8.18 pure-C desktop on GTK+ 1.2.10 / GLib 1.2.10 | QEMU `screendump` of the Stage 6 session: Xfwm, Xfce panel, Xftree and xterm on X11R5. | 2026-12-25 | Copy of `docs/evidence/sysv-cde-eval/unixware10-xfce38-gtk12-desktop.png`; see `docs/C_DESKTOP_EVALUATION.md`. |
| `sysv-reunix-desktop-1.0.png` | AT&T UnixWare 1.0 (SVR4.2-derived), `UNIX_SV uxw 4.2 1 i386 386/AT`, QEMU | ReUnix Desktop 1.0 Preview (native C11/Xlib, FreeType 2.1.10, 8-bit) | QEMU `screendump` of the Stage 9b desktop session: gradient wallpaper, desktop icons, top panel with Applications menu, workspace switcher and dock, Files, Calculator, Clock & Calendar (analog clock + December 2026 calendar) and System Info windows. | 2026-12-26 | `docs/evidence/sysv-modern/desktop-preview-hero.png` (plus `apps-menu.png`, `calculator.png`, `clock-calendar.png`, `terminal.png`, `settings.png`, `menu-editor.png`, `package-verify.png`, `workspace-2.png`, `image-viewer.png`, `archive-manager.png`, `disk-usage.png`); see `docs/SYSV_KDE_TRACK.md` Stage 9b. |
| `gtk3-demo-800x600.png` | AT&T UnixWare 1.0 (SVR4.2), `UNIX_SV uxw 4.2 1 i386 386/AT`, QEMU | Real GTK 3.24.38 demo + ReUnix X11 server | QEMU monitor `screendump` of `tests/sysv/run-w3-svr4-gtk3.sh`: full-screen GTK window, Pango/HarfBuzz/Cairo text in DejaVu Sans, custom Cairo drawing area, ReUnix panel hidden by fullscreen. | 2026-12-27 | `docs/evidence/gtk3-demo-800x600.png`; `tests/sysv/run-w3-svr4-gtk3.sh` (10/10 PASS). |
| `gtk3-reunix-app.png` | AT&T UnixWare 1.0 (SVR4.2), `UNIX_SV uxw 4.2 1 i386 386/AT`, QEMU | Real GTK 3.24.38 “ReUnix Notes” app on the ReUnix X11 server | QEMU monitor `screendump` of `tests/sysv/run-w3-svr4-gtk3-app.sh`: menu bar, toolbar, document sidebar, wrapped DejaVu text, System overview panel and status bar in a 700×470 window with the ReUnix WM title bar. | 2026-12-27 | `docs/screenshots/gtk3-reunix-app.png`; `tests/sysv/run-w3-svr4-gtk3-app.sh` (8/8 PASS). |
| `mate-session.png` | AT&T UnixWare 1.0 (SVR4.2), QEMU guest | Upstream MATE session (mate-session-manager 1.28.2, marco 1.28.2, mate-panel 1.28.8) on the ReUnix X11 server | QEMU `screendump` from `tests/sysv/run-w3-svr4-mate-session.sh`: GTK 3.24.38 “ReUnix Notes” client decorated by marco over the ReUnix wallpaper, bottom mate-panel with workspace switcher 1–4, task button and clock (1280×800). | 2026-12-31 | Captured in the UnixWare 1.0 guest at `develop` `de574487` (re-run after the #667/#668 merges); `docs/SVR4_MATE_PORT.md` (the suite's autostart markers fail, the screenshot shows the landed session). |
| `mate-panel.png` | AT&T UnixWare 1.0 (SVR4.2), QEMU guest | mate-panel 1.28.8 bottom panel | Bottom 36-pixel strip cropped from the same `mate-session.png` capture: workspace switcher 1–4, task button, clock. | 2026-12-31 | In-repo crop of `docs/screenshots/mate-session.png` at `de574487` (no resampling). |
| `mate-hybrid.png` | AT&T UnixWare 1.0 (SVR4.2), QEMU guest | MATE session + HYBRID UFiles wrapper driving the original AT&T System V tools | QEMU `screendump` from `tests/sysv/run-w3-svr4-mate-hybrid.sh`: `[HYBRID] UFiles` window showing the original AT&T System V `/usr/bin/ls` output (`hybrid-gui-probe.txt`), panel task button `HYBRID UFILES`. | 2026-12-31 | `tests/sysv/run-w3-svr4-mate-hybrid.sh` (12/12 PASS on `150f2841`). |
| `mate-appearance.png` | AT&T UnixWare 1.0 (SVR4.2), QEMU guest | MATE session appearance (Menta theme / menta icon theme from GSettings via the XSETTINGS bridge) | QEMU `screendump` from `tests/sysv/run-w3-svr4-mate-appearance.sh`: ReUnix wallpaper desktop, pointer and bottom mate-panel; the theme, icon, schema, GSettings and bridge probes pass (24 PASS / 1 FAIL, panel-liveness marker). | 2026-12-31 | `tests/sysv/run-w3-svr4-mate-appearance.sh` on `150f2841`. |
| `marco-wm.png` | AT&T UnixWare 1.0 (SVR4.2), QEMU guest | marco 1.28.2 window manager on the ReUnix X11 server | QEMU `screendump` from `tests/sysv/run-w3-svr4-marco.sh`: marco-decorated GTK 3 client window after the move/resize/iconify probe. | 2026-12-31 | `tests/sysv/run-w3-svr4-marco.sh` (19/19 PASS on `150f2841`). |
| `caja-desktop.png` | AT&T UnixWare 1.0 (SVR4.2), QEMU guest | MATE session desktop with the bottom panel (caja did not draw) | QEMU `screendump` from `tests/sysv/run-w3-svr4-caja.sh`; caja 1.28.1 aborts on `Icon 'image-missing' not present in theme Adwaita` before the window appears. | 2026-12-31 | `tests/sysv/run-w3-svr4-caja.sh` (3 PASS / 2 FAIL on `150f2841`); open issue. |
| `caja-folder.png` | AT&T UnixWare 1.0 (SVR4.2), QEMU guest | MATE session desktop with the bottom panel (folder window not drawn) | QEMU `screendump` from the same caja run after the folder-window attempt; caja aborted as above. | 2026-12-31 | Same run; open issue. |

## Capture environment

- **Research Unix V7/QEMU captures:** image `reunix-0.0.4-x86.img`, SHA-256
  `d6b34ec940a39cbc38b4efb2a73b2b2004a09e5c398ba4739651aa694c22c0d3`, size
  152,764,416 bytes; QEMU 11.2.0 (`qemu-system-i386`) on macOS arm64, headless
  with a monitor socket. Base command:

  ```sh
  qemu-system-i386 -M pc -m 32M -rtc base=utc \
    -drive file=reunix-0.0.4-x86.img,format=raw,media=disk \
    -vga std -display none \
    -serial file:serial.log \
    -monitor unix:/tmp/reunix-mon.sock,server,nowait
  ```

  Screenshots were taken with QEMU monitor `screendump <file.ppm>` and converted
  to PNG with ImageMagick (`magick file.ppm file.png`).

- **UnixWare 1.0 captures:** SVR4.2-derived UnixWare 1.0 Personal Edition guest
  in QEMU 11.2.0 (`-cpu pentium -m 96`, 1280×1024 VGA), 2026-12-25. Captures
  were QEMU monitor `screendump` PPM converted to PNG; no mock-ups.
  Reproducible scripts: `tools/sysv/kde-desktop.sh`,
  `tools/sysv/hybrid-acceptance.sh`, `tools/sysv/run-cde-session.sh`.

## Release maintenance

The `README.md` **Showcase** section must be refreshed on every ReUnix release
(and whenever a newer verified desktop capture replaces an older one). It keeps
exactly two full-frame, full-screen OS entries (no window crops), one paragraph
and download links each: **1. ReUnix Original** (Research Unix V10 + native
UDE) and **2. ReUnix Modern**, which holds the two AT&T UnixWare 1.0 flavors:
Flavor 1 — ReUnix Desktop 1.0 Preview (`reunix-sysv-desktop-1.0.img`) and
Flavor 2 — real KDE 1.1.2 with HYBRID apps (`reunix-sysv-kde112.img`). All
six images ship in the single `v0.2.2-v10` release; the separate base-image
release is no longer published.
On each release, confirm the captures still match the shipped systems, update
this index with the new dates and evidence sources, and update the Showcase
images, paragraphs, and download links.

## Not included

- Unverified or non-running desktop images are excluded. Raw install/login and
  failure evidence stays under `docs/evidence/sysv-kde-eval/` and
  `docs/evidence/sysv-cde-eval/`.
- The earlier Microwindows desktop (`reunix-0.0.3-mwm-alpha.iso`) is not part
  of the current showcase; its `v0.0.3-mwm-alpha` release was withdrawn in the
  release consolidation (see [CHANGELOG.md](../../CHANGELOG.md)).

