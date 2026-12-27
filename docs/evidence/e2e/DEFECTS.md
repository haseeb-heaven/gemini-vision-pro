# Automated desktop end-to-end validation — tracked defects

Defects found by `tests/e2e/run-all.sh` over the three ReUnix OS tracks.
Every failure stays a FAIL in the report (nothing is skipped).

## Current state — fresh branch build (2026-12-27)

Images were rebuilt from the branch sources instead of the shipped release
artifacts (`REUNIX_E2E_REQUIRE_RELEASE_SHA=0`, each runner prints the image
SHA-256 it booted):

| Track | Image build | Result |
| --- | --- | --- |
| ReUnix Original (Research Unix V10 + UDE) | `REUNIX_MATERIALS=<kit> tools/build-reunix-image.sh` from the branch → `build-x86/reunix-v10-0.2.1-x86.img` | 29/29 PASS |
| ReUnix Desktop 1.0 Preview (AT&T System V R4.2) | `stage9-fetch.sh` + `stage9-guest-build.sh` from the branch on the built UnixWare 1.0 toolchain guest | 8/8 PASS |
| KDE 1.1.2 (AT&T System V R4.2) | `hybrid-guest-build.sh` + `stage8-guest-autostart.sh` from the branch on the built UnixWare 1.0 toolchain guest | 15/15 PASS |

Full suite on the branch build (`tests/e2e/run-all.sh`): **52/52 PASS** —
29/29 V10, 8/8 Desktop 1.0 Preview, 15/15 KDE 1.1.2. No open FAIL remains.

Under heavy host load (load average 38–68 from unrelated builds and VMs) the
Desktop 1.0 Applications-menu step failed intermittently: the desktop was
still painting the auto-opened Files/System Info windows when the click
arrived and the menu came up late. Waiting for three consecutive stable
framebuffer pairs before the menu step made the run reproducible again.

## Defects fixed during this run

- **lock-logout-entries / logout-hook (KDE 1.1.2)** — the `v0.1.0-kde112`
  release image predated the branch's `tools/sysv/stage8-kde-session.sh`
  lock/logout staging (issue #131). A KDE image rebuilt from the branch now
  ships `/work/kdehome/Desktop/ORIGINAL-xlock.kdelnk`,
  `/work/kdehome/Desktop/ORIGINAL-xdm-logout.kdelnk` and
  `/work/reunix/bin/reunix-logout.sh`; both checks pass.
- **ReUnix Desktop 1.0 build from a clean tree** — `tools/sysv/stage9-fetch.sh`
  staged `rd_apps.c`/`rd_desktop.c` but omitted `rd_suite.c` and
  `rd_suite2.c`, so `stage9-guest-build.sh` (which fetches all of them over
  TFTP) could not rebuild `reunix-desktop` from the branch. Both sources are
  staged now.
- **UDE pointer accuracy (V7/V10)** — the V7 kernel input driver coalesced
  every queued mouse move into the newest entry, so a fast relative move that
  crossed the screen edge (for example the e2e re-home followed by the target
  delta) clamped to the wrong position. Moves are queued individually now and
  only folded when the queue is full.
- **UDE terminal capacity** — `UDE_TERMINAL_WINDOW_CAPACITY` was 4 and terminal
  windows stay open after their shell exits, so repeated launches in one
  session failed silently (`ude_terminal_window_open` returned false). Raised
  to 8.
- **UDE Appearance page toggles over the quick theme buttons** — after the
  MATE-style panel refresh the Appearance page drew "Desktop icons" and
  "24-hour clock" over the "Midnight Dark"/"Paper Light" buttons and the theme
  list, so the quick theme switch was unreachable by pointer. The toggles now
  sit below the wallpaper row, and the e2e theme step switches to Midnight
  Dark and checks the panel colour before and after a fresh sign-in.
- **e2e V10 panel layout after the MATE-style panel** — the driver still
  pointed at the old bottom dock, top-bar workspace tabs and the active-window
  taskbar button. It now uses the left icon column (double click, since the
  icons require one), the taskbar window button, the taskbar workspace pills
  and the Applications menu Settings row.
- **e2e V10 menu/editor steps** — the Calculator/Monitor menu checks clicked
  1 px off the item edges (hitting Monitor for Calculator and missing the
  Monitor row), and the editor-save step relied on a blind centre click after
  overlapping windows had opened. Menu rows now use item centres and the
  editor is brought to the front from the dock with a retry.
- **e2e click/screenshot robustness** — the drivers now wait for the guest to
  drain the pointer re-home moves before sending the target delta, and poll
  screenshots (up to a few seconds) instead of relying on one fixed sleep
  before asserting a workspace switch, lock/unlock, menu open or
  minimize/restore change.

## Verified release pass (for reference)

The shipped release artifacts passed the V10 and Desktop 1.0 tracks at the
time of the previous report (`v0.2.0-v10` 28/28, `v0.1.2-sysv-desktop` 8/8);
the KDE 1.1.2 release image had the two stale-staging defects above, which are
fixed on the branch and only reach a release image when the KDE image is
rebuilt with `tools/sysv/stage8-kde-session.sh`.
