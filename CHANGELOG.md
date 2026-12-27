# Changelog

All notable changes to ReUnix are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/), and release tags use the
`v<VERSION>` scheme (for example `v0.2.2-v10`).

## [0.2.2-v10] — 2026-12-27

**ReUnix Original** refresh: the Research Unix V10 userland on the ReUnix
IA-32 AT&T Research Unix V7 kernel with the native C11 UDE desktop, rebuilt
from current `develop`. Published as `reunix-v10-0.2.2-x86.img`,
`reunix-v10-0.2.2-x86.iso` and `SHA256SUMS` under tag `v0.2.2-v10`.
Supersedes the deleted `v0.2.1-v10` release.

### Changed

- **MATE-style UDE panel layout:** Applications / Places / System top
  menubar with search, quick-settings and clipboard indicators and a clock
  pill, plus a bottom panel with Show Desktop, window list, workspace
  switcher and trash; OpenIndiana-style wallpaper and wordmark.
- **Refreshed themes:** Paper Light default with updated Midnight and Paper
  palettes, luminance-based title ink and MATE-style coloured title buttons.
- **Appearance settings:** the quick theme buttons stay clickable after the
  toggles were moved below the wallpaper row.
- **Terminal:** up to eight terminal windows per session.

### Fixed

- **Kernel input queue:** UDE pointer moves are queued individually instead
  of being coalesced, so a re-home plus target delta no longer jumps to a
  clamped position.
- `v7fs_tool mkdir`; restored the C11 userland build for conformance runs.

## [0.1.3-sysv-desktop] — 2026-12-27

**ReUnix Desktop 1.0 Preview** refresh: rebuilt the AT&T UnixWare 1.0
(SVR4.2) image with the native C11/Xlib desktop from current `develop`,
published as `reunix-sysv-desktop-1.0.img`, `reunix-sysv-desktop-1.0.iso`
and `SHA256SUMS` under tag `v0.1.3-sysv-desktop`. Supersedes the deleted
`v0.1.2-sysv-desktop` release.

### Fixed

- `tools/sysv/stage9-fetch.sh` stages `rd_suite.c` and `rd_suite2.c`, so the
  Desktop 1.0 guest build rebuilds the full app suite from source.

## [0.1.2-kde112] — 2026-12-27

**System V track** KDE 1.1.2 refresh: rebuilt the AT&T UnixWare 1.0 (SVR4.2)
+ Qt 1.44 + KDE 1.1.2 image from current `develop`, published as
`reunix-sysv-kde112.img`, `reunix-sysv-kde112.iso` and `SHA256SUMS` under
tag `v0.1.2-kde112` (prerelease). Supersedes the deleted `v0.1.1-kde112`
release.

### Fixed

- Rebuilt hybrid C11 apps (`reunix-ed`, `reunix-fm`, `reunix-apps`) and the
  Stage 8 session (ORIGINAL lock/logout entries, `reunix-logout.sh`) from
  current sources.

## [0.1.1-kde112] — 2026-12-27

**System V track** KDE 1.1.2 refresh: rebuilt the AT&T UnixWare 1.0 (SVR4.2)
+ Qt 1.44 + KDE 1.1.2 image with the Stage 8 lock/logout staging included,
published as `reunix-sysv-kde112.img`, `reunix-sysv-kde112.iso` and
`SHA256SUMS` under tag `v0.1.1-kde112` (prerelease). Supersedes the deleted
`v0.1.0-kde112` release (issue #131).

### Fixed

- The KDE desktop now ships the **ORIGINAL Lock Screen (xlock)** and
  **ORIGINAL Log Out (xdm login)** desktop entries plus
  `/work/reunix/bin/reunix-logout.sh`, built from the same
  `tools/sysv/stage8-kde-session.sh` staging as the working image.
- `reunix-logout.sh` now runs under the AT&T SVR4 Bourne shell (no `!`
  negation) and stops the X server so AT&T `xdm` can take over display
  `:0` on logout.
- `tools/sysv/release-boot-test.sh` validates `kwm`, `kpanel`, `kfm`,
  `krootwm`, `kvt`, `kedit` and `kcalc`, the lock/logout entries, xlock
  locking and the xdm logout hand-back on the released image.

## [0.2.1-v10] — 2026-12-27

**ReUnix Original** refresh: the Research Unix V10 userland on the ReUnix
IA-32 AT&T Research Unix V7 kernel with the native C11 UDE desktop, now with
the complete W6 desktop app suite, pointer cursor, Snake game and the W5
system services. Published as `reunix-v10-0.2.1-x86.img`,
`reunix-v10-0.2.1-x86.iso` and `SHA256SUMS` under tag `v0.2.1-v10`.
Supersedes the deleted `v0.2.0-v10` release.

### Added

- **UDE pointer cursor** (`gui/ude/cursor.c`): a real 7-shape cursor (arrow,
  hand, text, move, resize-h, resize-v, crosshair) with hotspots, blitted
  into every full and partial present. The desktop framebuffer moved to
  16-bit RGB565 so the 1280x720 surface fits the V7/x86 4 MiB user address
  space and the guest no longer hits `SIGNAL 11` on login.
- **GUI app suite** (`gui/ude/UAppsExtra.c`, `upkg` v2): Archive Manager
  (`cpio`/`compress`), Screenshot tool (real PPM writer), Disk Usage
  analyzer, Package Manager UI (`upkg` with `/etc/upkg.db`, dependency
  install, `repo-add`, `upgrade`, `rollback`, CRC32 seal), Menu Editor
  (`/etc/ude-menu.conf`), Clock & Stopwatch, HTTP Browser (plain HTTP over
  V7 sockets), and Document Viewer (text; PDF rendering is out of scope and
  stated on screen).
- **Desktop features:** ORIGINAL / MODERN / HYBRID labels on every launcher
  entry, multiple workspaces (`Ctrl+Alt+Left/Right`), Alt+Tab task switcher,
  notifications, themes and wallpaper, keyboard shortcuts, Display and
  Accessibility settings tabs, pty-backed Terminal on `/dev/ptym*`, and File
  Manager Find / Permissions actions.
- **Snake:** a complete MODERN native C11 Snake game (`gui/ude/USnake.c`)
  with a 28x18 board, growing snake, food, score, pause, restart, game over,
  keyboard (arrows/WASD, Space, Enter, R, Q) and mouse controls, launched
  from the app launcher/desktop icon.
- **W5 system services and hardware infrastructure:** init supervision
  (`usvc`), logging (`syslogd`, `logger`), device manager (`devmgr`), network
  configuration (`netcfg`), time (`ntpdate`), mount manager (`mountmgr`),
  audio (`audioctl`, kernel `/dev/pcaudio`), printing (`lpd`, `lpr`, `lpq`,
  `lprm`, kernel `/dev/lp`), `poweroff`, `ulimit` and `svctest`.
- **Release verification tooling:** `src/tools/v7mon.c` QEMU monitor driver
  and `tests/kernel/run-qemu-w6-ude-test.sh` guest desktop validation.

## [0.2.0-v10] — 2026-12-26

**ReUnix Original** release: the Research Unix V10 userland integrated on the
ReUnix IA-32 AT&T Research Unix V7 kernel with the native C11 UDE desktop.
Published as `reunix-v10-0.2.0-x86.img`, `reunix-v10-0.2.0-x86.iso` and
`SHA256SUMS` under tag `v0.2.0-v10`.

### Added

- **Original Research Unix V10 userland commands.** The pinned upstream V10
  snapshot (`Alhadis/Research-Unix-v10` at
  `59b9cdae24725c9832d4ff615cf22507d26796f3`, fetched with
  `tools/fetch-v10-source.sh`) now supplies 41 original V10 commands compiled
  unmodified from source and installed in `/usr/bin`:
  `basename`, `cal`, `cat`, `cmp`, `col`, `comm`, `ctags`, `dd`, `echo`,
  `false`, `fgrep`, `fold`, `getopt`, `head`, `ln`, `look`, `mkdir`, `mknod`,
  `nice`, `number`, `od`, `paste`, `printenv`, `printf`, `pwd`, `random`,
  `rev`, `rmdir`, `sleep`, `sync`, `tee`, `touch`, `tr`, `true`, `tty`,
  `unexpand`, `uniq`, `uuencode`, `wc`, `xargs`, `yes`.
  Their pristine sources live under `vendor/research-unix-v10/v10/cmd/` with a
  checksum manifest; `tools/build-v10-userland.sh` builds them against the
  V10 compatibility runtime (`os/user/v10_userland_shim.c`).
- **V10 compatibility runtime for the V7 libc:** stdio one-character pushback
  (`ungetc`), `fileno`, `freopen`, `getopt`, `getwd`, `sprintf`, `putc`,
  `rewind`, `cfree`, `signal`, `system`, `execvp`, `nice`, `sleep`, `sync`,
  `mknod`, `ttyname`, `atof`, `srand`/`nrand`/`frand` and `sys_errlist`.
- **UDE desktop autostart:** the release image boots straight into the UDE
  desktop sign-in overlay (the UDE desktop itself is unchanged) and falls back
  to the V7 getty login if UDE exits.
- **Faster boot and UDE startup:** the boot splash was reduced from 21
  full-screen redraws with artificial sleeps to 4 redraws with no delay. Boot
  to the UDE-ready marker dropped from 3.19 s to 1.93 s on the documented
  QEMU configuration.

### Removed

- 40 stray `reunix-ude-auth-*` temporary directories (80 files) accidentally
  committed to the repository root.

## [0.1.2-sysv-desktop] — 2026-12-26

**ReUnix Desktop 1.0 Preview** release: full C11 desktop app suite on AT&T
UnixWare 1.0 (SVR4.2). Published as `reunix-sysv-desktop-1.0.img`,
`reunix-sysv-desktop-1.0.iso` and `SHA256SUMS` under tag
`v0.1.2-sysv-desktop`.

### Added

- **ReUnix Desktop 1.0 Preview** app suite for the AT&T System V Release 4.2 / UnixWare 1.0
  track (`tools/sysv/modern-desktop/`, pure C11 built in-guest with gcc 2.95.3): Image Viewer,
  Archive Manager, Disk Usage, System Monitor (CPU ticks, kernel counters, process list, kill),
  Settings (wallpaper/accent), Package Manager (offline MANIFEST install / FNV-1a verify /
  rollback), Menu Editor, Clock & Calendar, Calculator, Terminal on a pty, and a visible pointer
  cursor.
- Desktop shell features: 4 workspaces with panel switcher and Ctrl+Alt+Left/Right, Alt+Tab
  window cycling, notification toasts, root screenshot action, and Files copy / paste / rename /
  delete / permissions actions.
- Menu geometry and window paint ordering fixes (map before present) so the Applications menu,
  workspace switcher and notifications repaint reliably on the 8-bit X11R5 server.
- Verified screenshots under `docs/evidence/sysv-modern/`.


## [0.1.1-sysv-desktop] — 2026-12-26

System V track stable release: **AT&T UnixWare 1.0 (SVR4.2) + ReUnix Desktop 1.0**,
published as `reunix-sysv-desktop-1.0.img` (bootable qcow2, starts the desktop
automatically at boot), `reunix-sysv-desktop-1.0.iso` (ISO-9660 archive
carrier) and `SHA256SUMS` under tag `v0.1.1-sysv-desktop`. Supersedes the
deleted `v0.1.0-xfce38` prerelease, whose image no longer booted into Xfce.

### Added

- **ReUnix Desktop 1.0** — native C11/Xlib desktop for the real AT&T X11R5
  server: 212-colour dithered canvas, SHAPE rounded windows, repainting window
  manager, panel, dock and Applications menu, built-in Files, Editor and
  System Info apps, FreeType 2.1.10 anti-aliased Type 1 text from the original
  USL fonts, and launchers for the original AT&T `vi` and `ed`.
- Verified on a fresh headless reset of the image: `xdm` absent, X :0 and
  `reunix-desktop` running, Files and System Info shown, non-blank 1280x1024
  screendump, and Text Editor typing plus Ctrl+S save through the Applications
  menu.
- `SHA256SUMS` published with the release alongside the `.img` and `.iso`.

### Notes

- Xfce 4 and GTK 2/3 are impossible on this guest: the X11R5 XWIN server
  (protocol 11.0) exposes only SHAPE and XIdle, gcc 2.95 is C89, there are no
  pthreads, and the kernel caps memory at 64 MiB. See
  `docs/C_DESKTOP_EVALUATION.md` and `docs/SYSV_KDE_TRACK.md` Stage 9.
- The `.iso` is an archive-style carrier, not a bootable El Torito disc; the
  image boots under the LEMU QEMU fork.
- USL/AT&T UnixWare 1.0 binaries are included for historical preservation and
  hobby testing.

## [0.1.0-v7] — 2026-12-25

Stable Research Unix V7 release: the consolidated V7/x86 track release,
published as `reunix-v7-0.1.0-x86.img`, `reunix-v7-0.1.0-x86.iso` and
`SHA256SUMS` under tag `v0.1.0-v7`. It carries the same bootable IA-32 V7/x86
system with the native C11 UDE desktop described in
[`0.0.4-alpha`](#004-alpha--2026-12-25); the earlier `v0.0.4-alpha` and
`v0.0.3-mwm-alpha` GitHub releases were deleted in the consolidation. The
`v0.1.0-v7` GitHub release is no longer published; the live image for this
lineage is ReUnix Original `v0.2.1-v10`.

## [0.1.0-sysv-uw] — 2026-12-25

System V track prerelease: the pristine **UnixWare 1.0 Personal Edition**
(UNIX System V Release 4.2) disk image from the LEMU kit, published as
`reunix-sysv-unixware10-base.img` (bootable qcow2) and
`reunix-sysv-unixware10-base.iso` (ISO-9660 archive carrier with launcher,
README and image checksum). Tag `v0.1.0-sysv-uw`, marked prerelease.

### Added

- `tools/sysv/release-sysv.sh` — deterministic System V artifact build: stages
  the qcow2 `.img`, builds a byte-reproducible ISO carrier (fixed
  timestamps/ownership), verifies the extracted image matches, runs the
  headless boot test, writes `RELEASE_NOTES.md` and `SHA256SUMS`, and creates
  or updates the GitHub prerelease.
- `tools/sysv/release-boot-test.sh` — headless LEMU QEMU validation: boots a
  temporary copy, logs in over guest telnet, asserts `UNIX_SV uxw 4.2`, asserts
  the expected session processes (KDE/Xfce) or the stock graphical login
  (base), and captures a screendump that must not be blank.
- Base image boots to the stock Univel graphical login; `boot-test.log` and
  `boot-screen.png` are attached to the release.
- Documented in [docs/RELEASE_PROCESS.md](docs/RELEASE_PROCESS.md) and
  `tools/sysv/README.md`.

### Notes

- The `.iso` is an archive-style carrier, not a bootable El Torito disc; the
  image boots under the LEMU QEMU fork (standard QEMU lacks the UnixWare 1.0
  IDE quirk and the WD8003 NIC).
- USL/AT&T UnixWare 1.0 binaries are included for historical preservation and
  hobby testing.

## [0.1.0-kde112] — 2026-12-25

System V track prerelease: **AT&T UnixWare 1.0 (SVR4.2) + Qt 1.44 + KDE 1.1.2**
with the ReUnix hybrid C11 apps, published as `reunix-sysv-kde112.img`
(bootable qcow2, starts the desktop automatically at boot) and
`reunix-sysv-kde112.iso` (ISO-9660 archive carrier). Tag `v0.1.0-kde112`,
marked prerelease.

### Added

- KDE 1.1.2 session image: `kwm`, `kpanel`, `kfm`, `krootwm`, `kvt` (AT&T
  Bourne shell), `kedit`, `kcalc`, `kfind` and desktop entries labelled
  ORIGINAL / MODERN / HYBRID; hybrid C11 `reunix-ed` and `reunix-fm` wrappers.
- Headless boot validation passes on the released image: telnet login,
  `UNIX_SV uxw 4.2`, `kwm` + `kpanel` running, non-blank 1280x1024 screendump.
- Built and published with the new `tools/sysv/release-sysv.sh` pipeline;
  `boot-test.log`, `boot-screen.png` and `SHA256SUMS` attached to the release.

### Notes

- Known limits: WD8003E NIC behind QEMU user-mode NAT only (no default route or
  DNS); 128 MiB RAM / 486 MiB disk; KDE 2.x/3.x and Plasma cannot build on this
  base (see `docs/KDE_CEILING.md`).
- USL/AT&T UnixWare 1.0 binaries and third-party KDE/Qt are included for
  historical preservation and hobby testing.

## [0.1.0-xfce38] — 2026-12-25

System V track prerelease: **AT&T UnixWare 1.0 (SVR4.2) + glib 1.2.10 +
GTK+ 1.2.10 + Xfce 3.8.18** (pure-C desktop), published as
`reunix-sysv-xfce38.img` (bootable qcow2, starts the desktop automatically at
boot) and `reunix-sysv-xfce38.iso` (ISO-9660 archive carrier). Tag
`v0.1.0-xfce38`, marked prerelease. **Superseded and deleted:** the release and
tag were removed when the image stopped booting into Xfce; see
[`0.1.1-sysv-desktop`](#011-sysv-desktop--2026-12-26).

### Added

- Xfce 3.8.18 session image: `xfwm`, `xfce` panel, `xftree` and `xterm` on the
  solid desktop, started at boot via `/etc/rc2.d/S99reunix-desktop`.
- Headless boot validation passes on the released image: telnet login,
  `UNIX_SV uxw 4.2`, `xfwm` + `xfce` running, non-blank 1280x1024 screendump.
- Built and published with the new `tools/sysv/release-sysv.sh` pipeline;
  `boot-test.log`, `boot-screen.png` and `SHA256SUMS` attached to the release.

### Notes

- Known limits: WD8003E NIC behind QEMU user-mode NAT only; GTK+ 1.2-era
  desktop ceiling on X11R5 + gcc 2.95.3 (MATE/LXDE/Xfce 4 need GTK 2, see
  `docs/C_DESKTOP_EVALUATION.md`); 128 MiB RAM / 486 MiB disk.
- USL/AT&T UnixWare 1.0 binaries and third-party glib/GTK+/Xfce are included
  for historical preservation and hobby testing.

## [0.0.4-alpha] — 2026-12-25

First integrated ReUnix V7/x86 release that boots to an authenticated login on
a reproducible IA-32 disk image, runs the native C11 UDE desktop, and carries
the System V KDE 1.1.2 evaluation evidence.

### Added

- **Bootable V7/x86 image and ISO packaging**
  - Reproducible `tools/build-kernel.sh`, `tools/build-reunix-image.sh` and
    `tools/build-reunix-iso.sh` pipeline producing
    `build-x86/reunix-0.0.4-x86.img` and `build-x86/reunix-0.0.4-x86.iso`.
  - Seedless-boot hands-free loader patch, `/etc/motd`, `/etc/rc`, `/.profile`,
    device nodes, and an installed `/usr` partition.
  - Scripted headless boot test (`tools/test-boot.sh`, `tests/boot/`) asserting
    kernel, RTC, root filesystem, init and shell markers over COM1.
- **Authentication and sessions**
  - C11 `getty`, `login`, `passwd` (setuid) and `logout` commands installed in
    the image.
  - Salted SHA-256 `/etc/shadow` password storage, `/etc/passwd` and
    `/etc/group` accounts (`root`, `reunix`, `guest`), and per-user home
    directories with restricted permissions.
  - Default image boots to the `ReUnix login:` prompt; root/reunix/guest
    accounts are provisioned with documented default passwords.
- **Security enforcement**
  - Protected root and system path/inode checks in `unlink`, `chmod`, `chown`
    and `link`; sticky-directory unlink semantics; device and `mknod`
    restrictions; root-only `mount`/`umount`; `kill` and `setprio` guards.
- **Memory management and kernel core**
  - IA-32 user virtual address space expanded to 64 MiB; page-table-backed
    `mmap`/`munmap`/`mprotect` with `MAP_SHARED` refcounting and `futex`.
  - Hardened memory discovery and coremap allocator with host invariant tests.
  - Byte-exact user copies, panic halt cleanup and init checks.
- **Process model, filesystem and drivers**
  - Native IA-32 ELF32 `ET_EXEC` loader, `PT_INTERP`, shared-library
    `dlopen`/`dlsym` loader and pthread-style threads.
  - Process fixes: caught-handler reset on `exec`, wider file-refcount
    handling and scripted QEMU process-model suite.
  - Filesystem fixes: directory-removal bookkeeping, bounded empty-directory
    link counts, `v7fs_tool check`, free-list edge cases and QEMU filesystem
    suite.
  - Drivers: framebuffer `/dev/fb0`, PS/2 mouse and keyboard devices,
    pseudo-terminal pairs (`/dev/ptym0..3`, `/dev/ptys0..3`) and headless QEMU
    driver tests; PTY reads return `EIO` when the peer is not open.
- **Networking**
  - `AF_UNIX` stream/dgram sockets, `socketpair`, `SO_PEERCRED`, `poll()`,
    `AF_INET` loopback stream/dgram sockets, and an offline local
    `dbus-daemon` built on the socket/poll layer (no TCP/IP NIC stack yet).
- **Userland**
  - 26 C11 V10-style commands (`cut`, `paste`, `head`, `tail`, `fold`,
    `expand`, `unexpand`, `fmt`, `xargs`, `dirname`, `printenv`, `strings`,
    `seq`, `printf`, `id`, `groups`, `vmstat`, `renice`, `ps`, `mk`,
    `useradd`, `userdel`, `hoc`, `cpio`, `compress`, `tput`), `libcurses` and
    `libtermlib`, plus shell/V7-command/libc audit tests.
- **UDE desktop (native C11)**
  - Restored IA-32 UDE desktop: framebuffer, compositor, window manager,
    Breeze-dark theme, bottom panel, Kickoff launcher, KRunner overlay, desktop
    icons, Terminal, Files, Editor and service applications.
  - First-run Account Setup and Sign In overlays; verified QEMU screenshots for
    boot/login, shell and the logged-in desktop.
- **System V + real KDE 1.1.2 track (separate evaluation branch work)**
  - AT&T SVR4.0 v2.1 and UnixWare 1.0 (SVR4.2-derived) boot hosts in QEMU.
  - Bootstrapped g++ 2.95.3, built Qt 1.44 and KDE 1.1.2 (`kwm`, `kpanel`,
    `krootwm`, `kstart`, `kwmcom`) inside UnixWare 1.0; desktop screenshot
    recorded.
- **Tooling and release engineering**
  - `tools/release.sh` builds and verifies the release, writes `dist/SHA256SUMS`
    and creates or updates the GitHub release.
  - `docs/RELEASE_PROCESS.md` defines the release gate, artifact list and
    checksum verification.
  - `docs/screenshots/` now records verified QEMU screenshots with SHA-256
    checksums, source commands and dates.

### Fixed

- Linux/GCC `-Werror` portability issues across UDE and host tools.
- PTY `EIO` return on unopened peer; PTY winsize and poll behavior.
- Directory removal and free-list edge cases in the V7 filesystem.
- Process signal handlers surviving `exec`; file refcount truncation.
- Serial TX reliability and byte-exact `copyin`/`copyout`.
- Provenance scan boundary for tracked V10 userland sources.

### Verified in this release

- `cmake -S . -B build && cmake --build build --parallel`: exit 0.
- `ctest --test-dir build --output-on-failure`: 38/38 tests passed.
- `./tools/verify-provenance.sh`: 1265 historical files verified.
- `./tools/verify-materials.sh`: materials OK.
- `./tools/build-reunix-image.sh`: `reunix-0.0.4-x86.img` built.
- `./tools/build-reunix-iso.sh`: `reunix-0.0.4-x86.iso` built.
- `./tools/test-boot.sh`: PASS, all serial markers found.
- ISO content check: the disk image embedded in the ISO boots the same
  headless boot test.

### Known limitations

- The network stack is loopback-only (`AF_UNIX` plus `AF_INET` loopback); there
  is no NIC driver or TCP/IP stack.
- `reunix-0.0.4-x86.iso` packages the bootable disk image; the V7 kernel roots
  from the IDE disk (`hd0`), so boot the `.img` directly in QEMU (see
  `docs/RELEASE_PROCESS.md`).
- The System V / UnixWare 1.0 + KDE 1.1.2 track is an evaluation in a scratch
  guest; no System V product image is shipped in this release. KDE 1.1.2 core
  desktop (`kwm`/`kpanel`/`krootwm`) works; `kfm`, `kedit` and `kcalc` are not
  complete.
- The native UDE is a KDE-style C11 desktop, not real KDE; hybrid KDE-front-end
  apps are not part of this release.

## [0.0.3-mwm-alpha] — 2026-12-09

- Archive release of the Microwindows-based UDE (`reunix-0.0.3-mwm-alpha.iso`):
  KDE-style panel, launcher, desktop widgets and in-process desktop apps on
  the IA-32 V7/x86 foundation.
- Superseded on `master` by the restored native C11 UDE desktop.

## [0.0.2-alpha] — 2026-12-08

- Imported the pristine original Research Unix V7 source tree into the
  repository root: `kernel/`, `userland/`, `utils/`, and `shell/` with
  per-directory `NOTICE.md` markers.
- Added `vendor/unix-v7/` provenance map, checksum manifest, and `vendor/`
  boundary documentation.
- Added the C `vendor-v7-sources` integrity test.
- Added the UDE end-to-end desktop session test and screenshot evidence.

## [0.0.1-alpha] — 2026-12-08

- Created the pure-C11 ReUnix repository foundation on the Unix V7 lineage.
- Added initial build and smoke test.
- Added historical attribution and preservation policy.
- Added project governance and contribution documentation.
- Added the UDE framebuffer, bitmap font, window manager, input queue, theme,
  compositor, host platform layer, file manager, terminal session, and terminal
  and file manager window bindings.
- Added version metadata with a drift guard test.
- Recorded the upstream V7/x86 boot probe result; no UDE image exists yet.

## Release process

ReUnix releases are cut from `master`. The complete procedure, including the
definition of "fully working", is in [docs/RELEASE_PROCESS.md](docs/RELEASE_PROCESS.md);
the short version:

1. **Version bump and changelog**
   - Update `VERSION` (for example `0.0.5-alpha`).
   - Update `CHANGELOG.md` with the release date and changes.
   - Update `docs/RELEASE_PROCESS.md` or this changelog when the artifact list
     changes.
   - Commit on a `feature/*` branch and merge through a pull request into
     `master`.
2. **Verify the release (verify-all) on `master`**
   ```sh
   export REUNIX_MATERIALS=/absolute/path/to/reunix-materials
   cmake -S . -B build
   cmake --build build --parallel
   ctest --test-dir build --output-on-failure
   ./tools/verify-provenance.sh
   ./tools/verify-materials.sh
   ./tools/build-kernel.sh
   ./tools/build-reunix-image.sh
   ./tools/build-reunix-iso.sh
   ./tools/test-boot.sh
   ```
   A release is "fully working" only when every command above succeeds, CTest
   reports 100% passing, `test-boot.sh` prints `PASS` (never `SKIP`), and the
   disk image extracted from the ISO passes the same boot test.
3. **Build artifacts, checksums and the GitHub release**
   ```sh
   export GH_TOKEN=$(gh auth token --user haseeb-heaven)
   ./tools/release.sh
   ```
   `tools/release.sh` runs the verify-all gate, stages
   `dist/reunix-<version>-x86.img`, `dist/reunix-<version>-x86.iso`,
   `dist/CHANGELOG.md`, the boot log and `dist/SHA256SUMS`, tags `v<VERSION>`,
   and creates or updates the GitHub release. It creates a **draft** release
   whenever any verify-all step fails or is skipped; it publishes a release
   only when the whole gate is green. Large artifacts stay in `dist/` (ignored
   by git) and are attached to the GitHub release only.
4. **Tag and checksum verification**
   - Release tag: `v<VERSION>` on the verified commit.
   - Verify a download with `sha256sum -c SHA256SUMS` (Linux) or
     `shasum -a 256 -c SHA256SUMS` (macOS).
