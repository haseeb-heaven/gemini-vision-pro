# SVR4.2 GTK 3 dependency chain — build and guest evidence

- **Date:** 2026-12-27
- **Thread:** Make GTK 3 on ReUnix actually usable (issue #573)
- **Target:** AT&T SVR4.2 (UnixWare 1.0), IA-32; demo harness 96/128 MiB, app harness 128 MiB
- **Toolchain:** clang 23 (`i386-unknown-none-elf`, `-march=i486`), `ld.lld`,
  ReUnix freestanding C11 sysroot `build-x86/sysroot-s4` with the S4 syscall
  backend (`os/user/svr4/s4_syscalls.S`).

GTK 3.24.38 now builds, starts and renders real DejaVu text on the ReUnix X11
server inside UnixWare 1.0. The MATE component port tracked under issue #573
is separate remaining work; nothing here claims MATE is complete.

## 1. Scope delivered

| Stage | Upstream version | Result | Guest state |
| --- | --- | --- | --- |
| sysroot/libc fixes | ReUnix | builds | used by every probe |
| zlib | 1.3.1 | builds (baseline) | PASS (baseline chain) |
| libffi | 3.4.6 | builds (baseline) | linked into GLib |
| GLib/GObject/GIO | 2.74.7 | builds (baseline) | **PASS** `REUNIX_W3_GLIB_OK`, `REUNIX_W3_GIO_OK` |
| FreeType | 2.13.2 | builds | **PASS** version 2.13.2 in guest |
| Expat | 2.6.0 | builds | static input for Fontconfig |
| Fontconfig | 2.14.2 | builds | **PASS** version 2.14.2 in guest |
| pixman | 0.42.2 | builds | **PASS** pixel `0xffff0000` in guest |
| Cairo (+cairo-gobject) | 1.18.0 | builds with Xlib/XRender backend | **PASS** version 1.18.0, pixel `0xffff0000`, stride 64 |
| fribidi | 1.0.13 | builds | static input for Pango |
| libpng | 1.6.43 | builds (static `libpng16.a`) | input for the gdk-pixbuf PNG loader |
| gdk-pixbuf | 2.42.10 | builds with built-in PNG loader (`-Dpng=enabled -Dbuiltin_loaders=png`) | **PASS** version 2.42.10, 2×2 RGBA pixbuf, real PNG decode and GTK 3 PNG icon window |
| ATK | 2.38.0 | builds | **PASS** version 2.38.0 + `atk_no_op_object_new` |
| user-space thread layer | ReUnix C11 | builds into `libpthread.a` | **PASS** 2 threads, mutex counter=200, TLS, join |
| HarfBuzz | 8.3.0 | builds (`libharfbuzz.a`, minimal C++11 headers) | linked into Pango |
| Pango | 1.42.4 | builds (`libpango-1.0.a`, `libpangoft2-1.0.a`, `libpangocairo-1.0.a`) | linked into GTK configure |
| GTK 3 | 3.24.38 | builds (`libgtk-3.a`, `libgdk-3.a`) | **PASS** real window/app, Pango text, glyph pixels, screenshots |
| DejaVu fonts | 2.37 | bundled under `tools/sysv/fonts/` | **PASS** Fontconfig sees 3 faces, Pango/GTK render them |
| XRender glyphs | ReUnix C11 | `XRenderCreateGlyphSet`/`AddGlyphs`/`CompositeText8/16/32` | **PASS** antialiased Cairo/Pango text in guest |
| S4 STREAMS/TLI sockets | ReUnix C11 | builds into S4 `libc.a` | **PASS** two-process AF_UNIX stream connect/accept/send/recv |
| S4 X11 RENDER server | ReUnix C11 | builds (`Xorg`) | **PASS** headless 800x600, SHAPE/RANDR 1.2/RENDER 0.11, RENDER fill |

All component binaries and probes are built by
`tools/w3/build-svr4-gtk.sh` into `build-x86/svr4/`:
`w3gtkchain`, `w3threads`, `w3gtktoolkit` (in addition to the baseline
`w3zlib`, `w3glib`, `w3gio`).

## 2. Guest evidence (UnixWare 1.0, 64 MiB RAM)

Raw probe logs are kept under `build-x86/svr4/`:
`chain-guest.log`, `gtkchain-guest.log`, `threads-guest.log`,
`toolkit2-guest.log`.

### 2.1 Baseline chain (GLib/GObject/GIO)

```
REUNIX_W3_GLIB glib=2.74.7 lookup=v7
REUNIX_W3_GLIB_OK
REUNIX_W3_GOBJECT type=W3Probe counter=42
REUNIX_W3_GOBJECT_OK
W3_S4_RC=0
PASS glib
REUNIX_W3_GIO file=passwd path=/etc/passwd inet=(null)
REUNIX_W3_GIO_OK
W3_S4_RC=0
PASS gio
```

### 2.2 FreeType + Fontconfig + pixman + Cairo

Command issued in the guest (TFTP staged):

```
/w3gtkchain; echo W3_S4_RC=$?
```

Output captured by `tests/sysv/w3-s4-probe.py`:

```
REUNIX_W3_FREETYPE version=2.13.2
REUNIX_W3_FONTCONFIG version=2.14.2
REUNIX_W3_PIXMAN pixel=0xffff0000
REUNIX_W3_CAIRO version=1.18.0 pixel=0xffff0000 stride=64
REUNIX_W3_CHAIN_OK
W3_S4_RC=0
```

### 2.3 gdk-pixbuf + ATK

```
REUNIX_W3_GDKPIXBUF version=2.42.10 size=2x2 channels=4
REUNIX_W3_ATK version=2.38.0
REUNIX_W3_TOOLKIT_OK
W3_S4_RC=0
```

### 2.4 S4 user-space thread layer

```
REUNIX_S4_THREADS counter=200 ret1=110 ret2=220 self=1
REUNIX_S4_THREADS_OK
W3_S4_RC=0
```

## 3. S4 stubs filled / investigated

- **User-space pthread layer** (`os/user/v7_threads.c`, C11 + i386
  setjmp/longjmp in `os/user/setjmp_i386.S`): 8 slots, 64 KiB stacks per
  thread, round-robin cooperative switching, per-thread TLS, mutex/cond waits
  that yield before futex/poll. `pthread_create`, `pthread_join`,
  `pthread_exit`, `pthread_self`, `pthread_yield` and TLS now use it instead
  of returning `ENOSYS`. Verified above under the 64 MiB cap.
- **S4 syscall backend** (`os/user/svr4/s4_syscalls.S`): added `v7_sync` (36),
  `v7_stime` (25) and a `v7_w5sys` unsupported stub so the existing libc links
  against S4.
- **STREAMS/TLI socket adapter** (`os/user/svr4/s4_tli_sockets.c`, built into
  S4 `libc.a`): implements the `v7_socketcall` ABI for AF_UNIX
  `SOCK_STREAM` on `/dev/ticotsord` + `sockmod`.
  - `socket()` opens `/dev/ticotsord`, pushes `sockmod`, sets `I_SWCLTIME`/
    `I_SWROPT`, and reads `SI_GETUDATA`.
  - `bind()` creates the FIFO path and encodes a `bind_ux` vnode (dev/ino)
    reference, then issues `TI_BIND` through `ioctl(I_STR)`.
  - `listen()` uses the `SI_LISTEN` ioctl; `connect()` sends a `T_CONN_REQ`
    with `putmsg` and waits for `T_OK_ACK` plus `T_CONN_CON`; `accept()` reads
    `T_CONN_IND`, opens a fresh endpoint, and returns `T_CONN_RES` using
    `ioctl(I_FDINSERT)`.
  - `send()`/`recv()` use the connected stream (`write`/`getmsg`), and
    `shutdown()` uses `SI_SHUTDOWN`.
  - `os/user/svr4/s4_mmap.c` adds the matching S4 mmap bridge (anonymous
    mappings come from a static arena because SVR4.2 i386 has no `MAP_ANON`).
  Verified in the guest by `w3s4sockd` + `w3s4sockc`:
  `W3CLI_OK`, `W3SRV_OK`, `W3_S4_RC=0`.
- **S4 X11 RENDER server**: `Xorg` builds for the S4 sysroot and starts
  headless (800x600x32 software backbuffer when `/dev/fb0` is absent). A
  wire-protocol client (`x11wire`) confirms setup, atoms, properties, SHAPE,
  RANDR 1.2 and RENDER 0.11 including CreatePicture + FillRectangles:
  `REUNIX_X11_WIRE_OK` over the TLI socket adapter in the 64 MiB guest.
- **SVR4 LWP syscalls** (reference: `SYS_lwpcreate=173`, `lwpexit=174`,
  `lwpwait=175`, `lwpself=176`, `lwpinfo=177`, `lwpkill=193`,
  `lwpsuspend=203`, `lwpcontinue=204`) remain unused; the cooperative
  user-space layer satisfies the current chain.

## 4. Host/guest blockers

### 4.1 HarfBuzz 8.3.0 — resolved

HarfBuzz builds with a minimal C++11 freestanding header set under
`os/user/cxx/include` and `tools/w3/i386-reunix-cxx` (`-DHB_NO_MT`), producing
`libharfbuzz.a`. It is consumed by Pango.

### 4.2 Pango 1.42.4 — builds

Pango builds against the ReUnix HarfBuzz/FreeType/Fontconfig/Cairo chain and
installs `libpango-1.0.a`, `libpangoft2-1.0.a`, `libpangocairo-1.0.a` plus
pkg-config files.

### 4.3 GTK 3.24.38 — builds and runs with real text

The Xlib internals and libepoxy assumptions noted in the earlier revision are
resolved. `tools/w3/build-svr4-gtk.sh gtk` produces `gtk/libgtk-3.a`,
`gdk/libgdk-3.a` and `gdk/x11/libgdk-x11.a`; `gtk-demo` links the real GTK
demo and the ReUnix Notes app. `tests/sysv/run-w3-svr4-gtk3.sh` boots the
demo full-screen (EWMH path) and verifies the mapped window, XGetImage pixels,
and non-blank antialiased glyph rows. `tests/sysv/run-w3-svr4-gtk3-app.sh`
runs the 700x470 ReUnix Notes app, verifies real glyph ink and a captured
window screenshot, and exits 0.

The two fixes that made text visible were:

- **Font sizing/math**: the freestanding `sqrt` in `os/user/v7_libm.c` used a
  wrong double-bit estimate, so Pango's Cairo context scale factor collapsed
  to zero and every layout became 0x0. With the corrected estimate Pango
  layouts have real pixel sizes and FreeType glyphs rasterise.
- **XRender glyph path**: `XRenderCreateGlyphSet`, `XRenderAddGlyphs` and
  `XRenderCompositeText8/16/32` were no-ops in `libX11`, so Cairo on an Xlib
  surface dropped all text. They now upload A8/ARGB32 glyph images to the
  server and blend them into the destination drawable. The X server's RENDER
  picture table was also raised from 16 to 128 entries for widget-heavy apps.

The demo and app harnesses also set `ulimit -d unlimited` and `ulimit -v 98304`
inside the guest. UnixWare's default `rlpath` for a login shell caps
`RLIMIT_DATA`/memory at 16 MiB, which causes GTK's GLib allocation of 256 KiB to
fail even though the VM has 128 MiB; with the limits raised both apps run.

### 4.4 Fonts and System V image growth

`tools/sysv/fonts/` carries DejaVu Fonts 2.37 (`DejaVuSans.ttf`,
`DejaVuSans-Bold.ttf`, `DejaVuSansMono.ttf`, `fonts.conf`, `LICENSE`).
`stage9-fetch.sh` stages them and `stage9-guest-build.sh` installs the TTFs
under `/usr/share/fonts/reunix/` and `fonts.conf` as `/etc/fonts/fonts.conf`.
The installed font payload is **1,804,249 bytes (1.72 MiB)** uncompressed
(757,076 + 705,684 + 340,712 + 777 bytes), which is the expected direct rootfs
growth in the System V image; the stage9 qcow2 itself was not rebuilt in this
change, so no compressed-image delta is claimed here.

### 4.5 libc allocator and getdents fixes

- `os/user/v7_libc.c` / `os/user/v7_libm.c`: kept the address-ordered
  coalescing allocator; a non-coalescing free-list variant was tried but
  stalled GTK window creation on the SVR4.2 guest and was reverted. The `sqrt`
  fix is in `os/user/v7_libm.c`.
- `os/user/sysroot/include/dirent.h`, `posix_shim.c`, `v7_sys.h`,
  `s4_syscalls.S`: added S4 `getdents` (syscall 81) and widened `d_name` so
  Fontconfig can scan `/usr/share/fonts/reunix` and find the three faces.
- `tools/w3/build-svr4-sysroot.sh`: rebuilds `posix_shim.c` with
  `-DREUNIX_SVR4` so the S4 sysroot picks up the S4 directory and socket
  bridge.

### 4.6 ReUnix Notes content paint timing and window manager path

The server-side window pixels and the composited back buffer both receive the
full GTK frame (menu bar, toolbar, document sidebar, text view, status bar).
The blank client area was a timing artifact of the app harness, not a missing
X request or drawable format: the guest starts slowly, so the fixed 4.5 s probe
and 7 s screenshot timer could fire while GTK was still preparing its first
frame, after which the server had only the black window background to show.
The app now reports `REUNIX_GTK3_APP_DRAWN` from its first post-paint frame,
schedules the pixel probe 1.2 s later, writes `/tmp/gtk3app-probed` once the
probe has completed, and the guest script waits for that marker before
capturing the screenshot. Xlib's synchronous reply wait now allows 15 s on the
host-slow guest instead of 4 s.

The window chrome around the app and the bottom taskbar both come from the
display server's built-in ICCCM-style window manager (`os/user/x11_wm.c` and
`os/user/x11_draw.c`); no separate desktop or window-manager process runs in
the GTK harness. That built-in ReUnix window manager is the desktop recorded
for the windowed app screenshot.

### 4.7 gdk-pixbuf PNG loader (raster icons)

`tools/w3/build-svr4-gtk.sh` built gdk-pixbuf with `-Dbuiltin_loaders=none`
so the guest had zero loaders (`png_loader=0`) and raster PNG icons could not
be decoded or drawn. The chain now pins libpng 1.6.43 in
`tools/w3/sources.sha256`, builds it with the S4 sysroot (`libpng` stage) and
builds gdk-pixbuf with `-Dpng=enabled -Dbuiltin_loaders=png`, so the PNG
loader is compiled into `libgdk_pixbuf-2.0.a` (`io-png.c.o`). The
`gdk-pixbuf-2.0.pc` and `gtk+-3.0.pc` files link `-lpng16`. SVG pixbuf icons
would need librsvg (Rust) and are not part of this chain.

Guest test: `tests/sysv/run-w3-svr4-png-loader.sh` boots UnixWare 1.0, starts
the S4 `Xorg` and runs `/gtk3icon --png /icon.png`: it decodes a 64×64 PNG with
gdk-pixbuf (`format=png`, red/blue pixel counts), sets it as the GTK 3 window
icon and draws it in the window, then reads the window back with `XGetImage`.
Host guard: `svr4-png-loader-config` in `tests/svr4/`.

## 5. ReUnix sysroot/libc additions required by the chain

Added in this change set (all C11, freestanding, IA-32):

- `setjmp.h` + `setjmp_i386.S` (setjmp/longjmp)
- `stddef.h`/`wchar.h`: `wchar_t`; `stdlib.h`: `alloca`, `ldiv`/`lldiv`,
  `rand`/`srand`/`lrand48`, `realpath`; `stdio.h`: `vprintf`/`vfprintf`,
  `rewind`, `tmpfile`, `sscanf`/`vsscanf`; `unistd.h`: `mkstemp`;
  `sys/time.h`: timer macros + `utimes`; `math.h` + `libm`: `hypot`, `fmax`,
  `fmin`, `copysign`, `cbrt`, `sincos`/`sincosf`, `lrint`/`lround`/
  `llrint`/`llround`, `M_SQRT2`/`M_LN2`/…, `FP_*` classification constants;
  `limits.h`: `LLONG_*`/`ULLONG_MAX`; `stdint.h`: `INTPTR_*`, `UINTPTR_MAX`,
  `PTRDIFF_*`, `WCHAR_*`, `SIG_ATOMIC_*`, `*_C` macros.
- Build fixes for pre-existing develop breakage found on the way:
  duplicate `v7_sync` in `os/user/v7_syscalls.S`, duplicate `v7_sync`
  declaration in `os/user/include/v7_sys.h`, duplicate `ungetc` in
  `os/user/v7_posix_extra.c`.
- `tools/w3/i386-reunix-pkg-config` now rewrites `-I/usr/...` and
  `-L/usr/lib` to the overlay (`build-x86/w3-s4`), required by upstream meson
  projects that emit absolute `/usr` paths.

## 5.1 Window-manager Xlib surface, RandR fixes and pkg-config cleanup

Added for marco/MATE on top of the GTK 3 chain:

- **Xlib core**: `XAddToSaveSet`, `XRemoveFromSaveSet`, `XAllowEvents`,
  `XChangeActivePointerGrab`, `XGrabButton`, `XUngrabButton`, `XWindowEvent`,
  `XCheckWindowEvent`, `XPutBackEvent`, `XDisplayName`, `XGetGCValues`,
  `XFillRectangles`, `XInstallColormap`, `XUninstallColormap`, `XSetFont`,
  `XDrawSegments`, `XSetWindowBorderWidth`, `XListProperties` (returns
  `Atom *`), `XLoadQueryFont`, `XQueryFont`, `XUnloadFont`, `XFreeFontInfo`,
  `XKeysymToString`, `Xmalloc`/`Xcalloc`/`Xrealloc`/`Xfree`,
  `_XGetAsyncData` (7-argument Xlibint form), plus `XWindowAttributes.win_gravity`,
  `Display.resource_mask`, `XMapRequestEvent.parent`, XPoint/XSegment/XArc,
  `XFontStruct`, and the missing X11 constants (save-set/allow-events/mapping/
  property and Bad* error codes).
- **Xutil regions + SHAPE**: `Region` with `XCreateRegion`, `XDestroyRegion`,
  `XUnionRectWithRegion`, `XUnionRegion`, `XIntersectRegion`,
  `XSubtractRegion`, `XOffsetRegion`, `XPointInRegion`, `XClipBox`,
  `XEmptyRegion`, `XEqualRegion`, `XXorRegion`, and `XShapeCombineRegion`
  which forwards the region rectangles to `XShapeCombineRectangles`.
- **RandR**: `X11/X.h` no longer defines `RROutput`/`RRCrtc`/`RRMode`/
  `Rotation`; they now live in `X11/extensions/Xrandr.h` as in upstream
  libXrandr. `XRRScreenResources`, `XRRCrtcInfo` and `XRROutputInfo` use the
  upstream field names, and the client implements `XRRGetScreenSizeRange`,
  `XRRSetScreenSize`, `XRRSetOutputPrimary`, gamma helpers,
  `XRRGetMonitors`/`XRRFreeMonitors` and `XRRGetOutputProperty`. `xrandr.pc` is
  kept visible to the MATE build.
- **libc**: `clock()`/`CLOCKS_PER_SEC` (with a `gettimeofday` fallback on S4,
  which has no realtime-clock syscall), `sys/time.h` exposes `<sys/select.h>`,
  and `s4_syscalls.S` stubs `v7_rtcall` so `libc.a` links on SVR4.2.
- **pkg-config**: the GTK chain (and `tools/build-trueunix-sysroot.sh`) writes
  `gtk+-3.0.pc` with `atk` and `libepoxy` in `Requires`, complete static
  `Libs` (`-lgtk-3 -lgdk-3 ...`), and `normalize_pc()` rewrites overlay `.pc`
  paths to `prefix=/usr` so no build-worktree path leaks into the staged
  prefix. `tools/w3/build-svr4-gtk.sh all` now also builds the GTK stage.

Guest test: `tests/sysv/run-w3-svr4-x11-surface.sh` runs
`tests/sysv/x11-surface-probe.c` against the S4 `Xorg` and checks every
function above at runtime (built by `tools/w3/build-svr4-x11.sh`).

## 6. Reproduce

```sh
tools/w3/fetch-sources.sh            # pins + verifies all tarballs
tools/w3/build-svr4-gtk.sh all       # sysroot + chain through GTK 3/Pango
tools/w3/build-svr4-gtk.sh gtk-demo  # build build-x86/svr4/gtk3demo + gtk3app + gtk3icon
tools/w3/build-svr4-x11.sh           # S4 Xorg (incl. RENDER glyphs) + probes
tests/sysv/run-w3-svr4-gtk3.sh       # GTK demo full-screen, glyph pixels, screenshot
tests/sysv/run-w3-svr4-gtk3-app.sh   # ReUnix Notes app, glyph pixels, screenshot
tests/sysv/run-w3-svr4-gtk-chain.sh  # private UnixWare 1.0 guest, 64 MiB, own ports
tests/sysv/run-w3-svr4-x11.sh        # TLI socket + S4 X11 RENDER guest tests
```

The GTK 3 harness evidence is `docs/evidence/gtk3-demo-800x600.png` and
`docs/screenshots/gtk3-reunix-app.png`; both are QEMU monitor `screendump`
captures converted to PNG from the guest framebuffer.

The guest runners use their own work directories and monitor/telnet ports and
never touch other threads' VMs.
