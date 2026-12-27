# System V / KDE track — QEMU helper scripts

This directory belongs to the isolated AT&T System V + KDE 1.x track (issues #62, #61, ADR-006).
It does not touch the Research Unix V7 tools (`tools/*.sh`), kernel, userland or UDE desktop.

All disk images, floppy media and downloaded archives stay **outside** the repository, under
`~/.capy/work/sysv/` on this workstation. Only scripts and documentation are versioned here.

## Verified environment (Stage 2, 2026-12-25)

| Target | Media | Status |
|---|---|---|
| AT&T UNIX System V/386 Release 4.0 Version 2.1 | `RawImages/UNIX_SYSVr4v21_01..10_base_XXof10.img` from archive.org item `att-unix-sysv-386-r4.0v2.1` | Installed to disk and booted to login (`uname -a`: `svr4 svr4 4.0 2.1 i386 386/AT`). Base package has no C compiler or make. |
| UnixWare 1.0 Personal Edition (SVR4.2, Univel 1992) | Tenox LEMU portable kit `unixware10x86-lemu.tar.lz` (74 MB) | Boots to X graphical login, text shell over telnet, USL `cc` + `make`, `gcc` + `g++` 2.5.8, GNU make 3.70, X11R5 libraries and Xlib/Xt headers. |

The UnixWare 1.0 kit already carries the development toolchain and is the practical build-host base for
Stages 3+. Its disk image is a scratch download and was not copied into this repository.

## Scripts

```sh
# Boot the installed AT&T SVR4.0 v2.1 disk headless.
SVR4_MON_PORT=4444 tools/sysv/run-svr4v21.sh

# Boot the UnixWare 1.0 image with Tenox's LEMU QEMU fork.
# The telnet console listens on 127.0.0.1:25023 (user/user, then su - root/root).
UNIXWARE_MON_PORT=4445 tools/sysv/run-unixware10.sh
```

Both scripts expect the scratch media directory at `~/.capy/work/sysv/` (override with
`REUNIX_SYSV_WORKDIR`). `tools/sysv/monitor.sh <port> <monitor command>` sends one QEMU monitor command
using `nc`; for example:

```sh
tools/sysv/monitor.sh 4444 "screendump /tmp/screen.ppm"
tools/sysv/monitor.sh 4445 "screendump /tmp/uxw.ppm"
```

With `-display none`, read the guest screen with `screendump` (PPM; convert with `sips -s format png`)
and drive the keyboard with `sendkey`.

## Media and SHA-256 (all kept outside the repository)

AT&T SVR4.0 v2.1 base floppies (`https://archive.org/download/att-unix-sysv-386-r4.0v2.1/RawImages/`):

```
68d1a89e92599b723342ef4020432efc8ccc4ad30e3d63645573a0e7f2f9ffb3  base_01.img  UNIX_SYSVr4v21_01_base_01of10.img
f10142f68d2b5257e953e11bd8e2c3ae976b29e303542eb39ecb9deb237507cb  base_02.img  UNIX_SYSVr4v21_02_base_02of10.img
03e38d6146de14ac91792bb5b49b847c75308c7edb02468133b754c692a0832d  base_03.img  UNIX_SYSVr4v21_03_base_03of10.img
249a42be54dbf669176414b81668e125c079c434fec3a4d32da39b2cddd38970  base_04.img  UNIX_SYSVr4v21_04_base_04of10.img
7699a1d94c7553486ee138a00f15e48dff8f986751daf395b7204d70aa68d812  base_05.img  UNIX_SYSVr4v21_05_base_05of10.img
347a90b65d70912815b5a880577c571a1bab4e465752efc040eb02d2aeb889ec  base_06.img  UNIX_SYSVr4v21_06_base_06of10.img
6243bbc0150adcf39cae8690709792662ed7101c69f937f5f8a0366568565070  base_07.img  UNIX_SYSVr4v21_07_base_07of10.img
255e1ab8188df9862d5d01bf82675fec623eb4fa2f216a2ccd2abbe19eebdc6c  base_08.img  UNIX_SYSVr4v21_08_base_08of10.img
df5a2a60abb2cd8470a5f3a83670bef53b54dc1eda29044b6a647ca87c48b645  base_09.img  UNIX_SYSVr4v21_09_base_09of10.img
d7be3a48bf0e50e5135abb8bcee6b9f0fc833668d526bf49ee0d750c90d4ca8d  base_10.img  UNIX_SYSVr4v21_10_base_10of10.img
```

UnixWare 1.0 LEMU kit and sources:

```
8ea39ed5fea30f0d9e3669fd9da95947c952114cbddf95813330ff721f2d6aab  unixware10x86-lemu.tar.lz
fb44eabfb88eabdc245b761e25c6856ddb24b6ed35d75abf7db4e84cd34afc36  unixware10.qcow2  (inside the kit)
999513daec736b961d2392bfb9da53fa24dc0e328a46c02b32a9445c46b8b4e3  bin/macos-arm64/qemu-system-i386
```

## Stage 3 (2026-12-25): g++ 2.95.3, Qt 1.44, KDE 1.1.2 on UnixWare 1.0

Media staged by `tools/sysv/stage3-fetch.sh` into `$REUNIX_SYSV_WORKDIR/srcarch/`
(default `~/.capy/work/sysv/srcarch/`) and copied/split into the guest TFTP root
(`$UNIXWARE_TFTP_DIR`, default `~/.capy/work/sysv/tftproot/`). No media is committed.

```
2a950e220c2f64c4abf781be3bb6d4c472ef8b3685873e77061788df85c6d5da  gcc-2.95.3.tar.gz        https://gcc.gnu.org/pub/gcc/releases/gcc-2.95.3/gcc-2.95.3.tar.gz
58d01daa576d8779e064922171276795f00ff1388b1b0f87aa1a00eb0da6c6bb  binutils-2.9.1.tar.gz    https://ftp.gnu.org/gnu/binutils/binutils-2.9.1.tar.gz
fb5851098a0ab0d6b1d2c18ef834453943bebda7169b583f0cdd4c41d139ff4d  qt-1.44.tar.gz           SourceForge sources-kde-1-1-2-classic
3a0615cce0ca0c4542ed513cad66335f293709341c24b7cd2f79f54371e98f9d  mit-1.tar.Z              https://xorg.freedesktop.org/archive/X11R5/mit-1.tar.Z
95cd625e9e6ac077c805ba54cb5e4ad69e40c5ba38f200b96256160f8c68497a  contrib-2.tar.Z          https://xorg.freedesktop.org/archive/X11R5/contrib-2.tar.Z
3667cecd972e122442b42d66d2923d4e9cf85451670940fa9a7535d8833b34c8  kdelibs-1.1.2.tar.gz     SourceForge sources-kde-1-1-2-classic
441d181dd3199f2be13513ffaa4224b3881613edc062b489089cfe424a927c32  kdebase-1.1.2.tar.gz     SourceForge sources-kde-1-1-2-classic
f378874af610ecbc5dbef5c6494dec2fc4449b306030adadc64813468d8df455  kdesupport-1.1.2.tar.gz  SourceForge sources-kde-1-1-2-classic
```

`stage3-fetch.sh` also builds two guest-bound tarballs from the X11R5 archives:
`x11headers.tar.gz` (Xaw/Xmu/shape/XShm/xpm headers installed under `/usr/X/include`)
and `xpm-3.0c.tar.gz` (the Xpm sources from `contrib/lib/xpm`, built into
`/usr/X/lib/libXpm.so.4.0`). Large archives are split into 4,000,000-byte TFTP parts
because the LEMU TFTP server truncates at 8 MiB.

### Stage 3 guest run

```sh
# 1. Fetch/verify media and populate the TFTP root (host).
tools/sysv/stage3-fetch.sh

# 2. Boot UnixWare 1.0 with an extra 2 GB scratch disk and the guest TFTP root.
UNIXWARE_TFTP_DIR=$HOME/.capy/work/sysv/tftproot \
UNIXWARE_EXTRA_DISK=$HOME/.capy/work/sysv/uxw-work.qcow2 \
UNIXWARE_RAM=64 \
  tools/sysv/run-unixware10.sh

# 3. Copy the three guest scripts into the guest (telnet/tftp) and run in order:
sh stage3-guest-toolchain.sh   # compat shims, binutils, g++ 2.95.3, Xpm
sh stage3-guest-qt.sh          # Qt 1.44 + widget test on :0
sh stage3-guest-kde.sh         # kdesupport, kdelibs, kdebase (kwm/kpanel/krootwm/kstart/kwmcom)
```

`stage3-guest-toolchain.sh` expects the guest compiler from the UnixWare kit
(`/opt/bin/gcc` 2.5.8) and installs the new toolchain under `/opt/gcc295`. The
`stage3-guest-kde.sh` script launches X11 + `kwm` + `kpanel` + `krootwm` on `:0`;
capture with the host-side QEMU monitor `screendump` command.

### Stage 3 results (UnixWare 1.0, 64 MiB QEMU guest)

| Milestone | Status | Evidence |
|---|---|---|
| **M0 — boot UnixWare 1.0** | **PASS** | telnet shell, `uname -a` = `UNIX_SV uxw 4.2 1 i386 386/AT` |
| **M1 — C/C++ baseline** | **PASS** | USL `cc`, `gcc` 2.5.8, GNU make |
| **M2 — g++ 2.95.3 bootstrap** | **PASS** | `/opt/gcc295/bin/g++ --version` 2.95.3; template + MI probe prints `gcc295=42 mi=10,20`, rc 0 |
| **M3 — X11R5 compat + Xpm** | **PASS** | Xaw/Xmu/shape/XShm/Xpm headers installed; `/usr/X/lib/libXpm.so.4.0`; `libcompat.so` + `libkshim.so` |
| **M4 — Qt 1.44** | **PASS** | `libqt.so.1.44` built; widget test runs on `:0` ([screenshot](../../docs/evidence/sysv-kde-eval/unixware10-qt144-widget-test.png)) |
| **M5 — KDE 1.1.2 libs** | **PARTIAL** | `libkdecore`, `libkdeui`, `libkhtmlw`, `libkfile`, `libkfm`, `libkimgio`, `libjscript` built; `kab`/`kspell` skipped at configure |
| **M6 — KDE 1.1.2 desktop** | **PASS** | `kwm` + `kpanel` + `krootwm` + `kstart` + `kwmcom` built and launched; screenshot recorded |
| **M7 — full KDE apps** | **NOT COMPLETE** | `kfm` fails `virtual memory exhausted` on `kfmgui.cpp`; `kwmmodules`/`kwmsound` need unavailable `mediatool.h`/`kaudio.h`; `kedit`/`kcalc` not built |

Full transcript: [unixware10-stage3-toolchain.txt](../../docs/evidence/sysv-kde-eval/unixware10-stage3-toolchain.txt).
Screenshots: [Qt 1.44 widget](../../docs/evidence/sysv-kde-eval/unixware10-qt144-widget-test.png),
[KDE 1.1.2 desktop](../../docs/evidence/sysv-kde-eval/unixware10-kde112-desktop.png).

Known limits: the 32–64 MiB guest hits `virtual memory exhausted` on large KDE
translation units (`kfmgui.cpp`); kdelibs `kab`/`kspell` and `kdebase` components
beyond the core window manager/panel set are out of scope for this stage. UnixWare's
default `ulimit -f 8192` must be raised (`ulimit -f 100000`) before large link steps.

### Stage 3 environment overrides

| Variable | Default | Purpose |
|---|---|---|
| `REUNIX_SYSV_WORKDIR` | `~/.capy/work/sysv` | Scratch root for images and staged media |
| `UNIXWARE_TFTP_DIR` | unset | Host directory served by QEMU's built-in TFTP server |
| `UNIXWARE_EXTRA_DISK` | unset | Additional qcow2 disk attached to the guest (e.g. `uxw-work.qcow2`) |
| `UNIXWARE_RAM` | `32` | Guest RAM in MB (Stage 3 used `64`) |
| `UNIXWARE_MON_PORT` | `4445` | QEMU monitor port |

## Stage 4 (2026-12-25): complete KDE 1.1.2 desktop — one command

```sh
tools/sysv/kde-desktop.sh
```

The pipeline fetches/prepares all media (`stage4-fetch.sh`, which calls
`stage3-fetch.sh` and adds kdeutils 1.1.2 and X11R5 libXau), boots UnixWare 1.0
in QEMU with 96 MiB RAM, logs in over the guest telnet port, installs the
guest-side scripts via TFTP, runs the idempotent build/verify stage
(`stage4-guest-all.sh`), starts the KDE 1.1.2 session
(`stage4-guest-session.sh`), captures a QEMU `screendump` via the monitor, and
writes `docs/evidence/sysv-kde-eval/unixware10-kde112-stage4-session.png`.
Set `KEEP_QEMU=1` to leave the VM running. A built guest is ready in about a
minute; a pristine guest rebuilds the Stage 3 stack first (2–4 hours in QEMU).

Stage 4 media (kept outside the repo, fetched by `stage4-fetch.sh`):

```
7ddf2f976df123df98ed11dc472eac8228ba745d0cf08f5175d246e545c3c2eb  kdeutils-1.1.2.tar.gz  SourceForge sources-kde-1-1-2-classic
xau-r5.tar.gz                                                   packaged from X11R5 mit-1 lib/Xau (built from the SHA-verified archive above)
```

Stage 4 guest fixes:
- `stage4-guest-prep.sh` raises the kernel's 16 MiB per-process VM limit
  (`SVMMLIM`/`HVMMLIM` 0x7FFFFFFF, `MAXUMEM` 32768, etc.) and runs
  `idbuild -B`; this is the real cause of the Stage 3 `kfm` "virtual memory
  exhausted" failure. It also adds the missing SVR4.2 header prototypes and
  libcompat shims (`seteuid`, `index`/`rindex`, C++-guarded `bcopy`,
  `__thr_errno`, `killpg`).
- `stage4-guest-apps.sh` builds X11R5 libXau, kdelibs `kspell`, the KDE
  mimetype database, `kfm`, `kvt`, `kfind`, `kcheckpass`, `kdm`, and kdeutils
  `kedit` + `kcalc`.
- `stage4-guest-session.sh` starts X on `:0` and launches `kfm`, `krootwm`,
  `kpanel`, `kwm`, `kvt` (AT&T Bourne shell), `kedit`, `kcalc` and a kfm
  directory window with desktop entries labelled ORIGINAL/MODERN/HYBRID.

Verified evidence: [session screenshot](../../docs/evidence/sysv-kde-eval/unixware10-kde112-stage4-session.png),
[app verification transcript](../../docs/evidence/sysv-kde-eval/unixware10-stage4-apps.txt),
[Stage 4 section in docs/SYSV_KDE_TRACK.md](../../docs/SYSV_KDE_TRACK.md#stage-4--complete-kde-112-desktop-and-one-command-pipeline-2026-12-25).


No USL/AT&T binaries or media are stored in ReUnix. Licence status remains unresolved; this track
is evaluation-only until the owner makes the licensing decision recorded in ADR-006.

## Stage 6 — pure-C desktop track (GTK 1.2 + Xfce 3.8.18)

Media staged by `tools/sysv/stage6-fetch.sh` into `$REUNIX_SYSV_WORKDIR/srcarch/`:

```
6e1ce7eedae713b11db82f11434d455d8a1379f783a79812cd2e05fc024a8d9f  glib-1.2.10.tar.gz     https://download.gnome.org/sources/glib/1.2/glib-1.2.10.tar.gz
3fb843ea671c89b909fd145fa09fd2276af3312e58cbab29ed1c93b462108c34  gtk+-1.2.10.tar.gz    https://download.gnome.org/sources/gtk+/1.2/gtk+-1.2.10.tar.gz
f73f06928a140fd2090c439d1d55c6682095044495af6bf886f8e66cf21baee5  libXpm-3.5.10.tar.gz  https://www.x.org/releases/individual/lib/libXpm-3.5.10.tar.gz
1b1767550449fc1ec23275c8cc51f8928a056ed0db994c30039aeaca332f97b7  xfce-3.8.18.tar.bz2   https://ftp.osuosl.org/pub/slackware/slackware-9.0/source/xap/xfce/xfce-3.8.18.tar.bz2
```

`stage6-fetch.sh` also repacks Xfce as `.tar.gz` (the guest has no `bunzip2`) and copies
`stage6-compat6.c`, `stage6-guest-cde.sh` and `stage6-cde-session.sh` into the TFTP root.

Guest build (needs the Stage 3 toolchain and `/work/compat/compat.o`):
`sh stage6-guest-cde.sh` builds glib 1.2.10, GTK+ 1.2.10, libXpm 3.5.10, the Stage 6 libc shims and
Xfce 3.8.18, then installs `xfwm`, `xfce`, `xftree`, `xfpager` and Xfce data under `/usr/local`.

Host-side session + screenshot: `tools/sysv/run-cde-session.sh` boots the guest if needed, runs
`/tmp/cde-session.sh demo` in the guest (X :0 + xfwm + xfce + xterm + xftree) and captures
`docs/evidence/sysv-cde-eval/unixware10-xfce38-cde-session.png`.

Result: pure-C GTK+ 1.2 / Xfce 3.8.18 desktop running on UnixWare 1.0; evaluation and blockers in
[docs/C_DESKTOP_EVALUATION.md](../../docs/C_DESKTOP_EVALUATION.md).

## Stage 8 — boot-time desktop autostart (2026-12-25)

Makes each UnixWare 1.0 image boot straight into its desktop instead of the Univel `xdm` login dialog:

```sh
# install + reboot + verify (KDE 1.1.2 image, default mon 4445 / telnet 25023)
tools/sysv/stage8-autostart.sh kde

# install + reboot + verify (Xfce 3.8 image, default mon 4465 / telnet 25333)
tools/sysv/stage8-autostart.sh xfce
```

`stage8-guest-autostart.sh` disables `/etc/rc2.d/S69xdm`, installs the session
as `/usr/local/sbin/reunix-desktop` (`stage8-kde-session.sh` or
`stage8-xfce-session.sh`), and adds `/etc/rc2.d/S99reunix-desktop` so init/rc2
starts X `:0` and the desktop in the background at boot. The host-side script
fetches the scripts over the guest TFTP root, reboots via the QEMU monitor,
checks that `xdm` is gone and the desktop processes are up, and captures the
booted desktop with `screendump`.

Launch the ready images with a visible QEMU window (one command each):

```sh
# KDE 1.1.2 desktop
UNIXWARE_RAM=96 UNIXWARE_MON_PORT=4445 UNIXWARE_TELNET_PORT=25023 \
  tools/sysv/run-unixware10.sh -display cocoa,zoom-to-fit=on

# Xfce 3.8.18 desktop
REUNIX_UNIXWARE_DIR=$HOME/.capy/work/sysv/cde/uxdir UNIXWARE_RAM=128 \
  UNIXWARE_MON_PORT=4465 UNIXWARE_TELNET_PORT=25333 \
  tools/sysv/run-unixware10.sh -display cocoa,zoom-to-fit=on
```

The KDE image also carries the ReUnix HYBRID apps (`reunix-ed`, `reunix-fm`,
`reunix-apps`, `kvt`) rebuilt in the guest from `tools/sysv/hybrid/` with
`hybrid-guest-build.sh`, wired as ORIGINAL / MODERN / HYBRID desktop entries.

Evidence: `docs/evidence/sysv-kde-eval/unixware10-kde112-stage8-autostart.png`,
`docs/evidence/sysv-kde-eval/unixware10-kde112-stage8-hybrid-windows.png`,
`docs/evidence/sysv-cde-eval/unixware10-xfce38-stage8-autostart.png`.

## Release artifacts (System V track)

The System V track publishes releases built and validated by
`tools/sysv/release-sysv.sh`:

| Tag | Image | What boots |
|---|---|---|
| `v0.1.0-sysv-uw` | `reunix-sysv-unixware10-base.img` / `.iso` | Pristine UnixWare 1.0 base (stock Univel graphical login). Prerelease. |
| `v0.1.1-kde112` | `reunix-sysv-kde112.img` / `.iso` | AT&T SVR4.2 + Qt 1.44 + KDE 1.1.2 + hybrid C11 apps + ORIGINAL lock/logout entries (desktop autostarts). Prerelease. |
| `v0.1.2-sysv-desktop` | `reunix-sysv-desktop-1.0.img` / `.iso` | AT&T SVR4.2 + ReUnix Desktop 1.0 Preview (full app suite), native C11/Xlib desktop (desktop autostarts). Stable. |

The `v0.1.0-xfce38` prerelease was deleted after its image stopped booting into
Xfce; `v0.1.2-sysv-desktop` replaces it and publishes `SHA256SUMS` alongside the
`.img` and `.iso`.

Each `.img` is a bootable qcow2 disk for the LEMU QEMU fork; each `.iso` is an
ISO-9660 archive carrier holding the image, a launcher, README and image
checksum (not a bootable El Torito disc). `tools/sysv/release-boot-test.sh`
performs the headless boot validation (telnet login, `UNIX_SV uxw 4.2`,
desktop processes, non-blank screendump). Full procedure and rebuild steps:
[../../docs/RELEASE_PROCESS.md](../../docs/RELEASE_PROCESS.md) section 7.

## Stage 9 (2026-12-25): ReUnix Desktop 1.0 — modern C11/Xlib desktop (replaces Xfce 3.8)

The Xfce 3.8 image now boots **ReUnix Desktop 1.0**, a new desktop written in C (C89-compatible C11
subset) for the real USL X11R5 server: 8-bit PseudoColor canvas, dithered 212-colour palette, SDF
vector icons, gradients, SHAPE rounded windows, a reparenting WM, panel/dock/Applications menu,
FreeType 2.1.10 anti-aliased text from the original USL Type 1 fonts, and built-in Files, Editor and
System Info apps plus xterm / AT&T `vi` / AT&T `ed` launchers.

Xfce 4.x and GTK 2/3 remain impossible: the running server (`USL's XWIN WGS with VGA256 display`,
protocol 11.0) exposes only SHAPE and XIdle (no RENDER/XFIXES/Composite/RANDR/MIT-SHM), the compiler
is gcc 2.95.3 (C89), there are no pthreads/iconv, and the kernel has a 64 MiB memory ceiling. See
`docs/C_DESKTOP_EVALUATION.md` §8 and `docs/SYSV_KDE_TRACK.md` Stage 9 for the evidence.

```sh
# 1. Stage sources + FreeType 2.1.10 (VER-2-1-10) into the TFTP root
REUNIX_SYSV_WORKDIR=$HOME/.capy/work/sysv \
UNIXWARE_TFTP_DIR=$HOME/.capy/work/sysv/modern/tftproot \
  tools/sysv/stage9-fetch.sh

# 2. Boot the Xfce/desktop image copy with TFTP
REUNIX_UNIXWARE_DIR=$HOME/.capy/work/sysv/modern/uxdir \
UNIXWARE_RAM=128 UNIXWARE_MON_PORT=4525 UNIXWARE_TELNET_PORT=25623 \
UNIXWARE_TFTP_DIR=$HOME/.capy/work/sysv/modern/tftproot \
  tools/sysv/run-unixware10.sh -display cocoa,zoom-to-fit=on

# 3. In the guest (root over telnet): build FreeType + desktop, install session
sh /tmp/stage9-guest-build.sh
```

Session: `/usr/local/sbin/reunix-desktop` (installed from `stage9-modern-session.sh`) starts
`/usr/X/bin/X :0`, then `/usr/local/bin/reunix-desktop` with
`REUNIX_DESKTOP_OPEN="${REUNIX_DESKTOP_OPEN:-files,info}"`. `/etc/rc2.d/S69xdm` stays disabled and
`/etc/rc2.d/S99reunix-desktop` runs the session at boot. Sources live in
`tools/sysv/modern-desktop/` (`rd.h`, `rd_ui.h`, `rd_gfx.c`, `rd_apps.c`, `rd_desktop.c`,
`xprobe.c`, `ftconfig.h`, `ftmodule.h`).

Published as stable release `v0.1.2-sysv-desktop` with assets `reunix-sysv-desktop-1.0.img`,
`reunix-sysv-desktop-1.0.iso` and `SHA256SUMS`.
