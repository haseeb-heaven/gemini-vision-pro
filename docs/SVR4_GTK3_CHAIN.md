# SVR4.2 GTK 3 dependency chain — build and guest evidence

- **Date:** 2026-12-26
- **Thread:** REUN-64 (ReUnix Modern — GTK 3 chain on AT&T System V)
- **Target:** AT&T SVR4.2 (UnixWare 1.0), IA-32, 64 MiB guest memory cap
- **Branch:** `feature/svr4-gtk3-chain`
- **Toolchain:** clang 23 (`i386-unknown-none-elf`, `-march=i486`), `ld.lld`,
  ReUnix freestanding C11 sysroot `build-x86/sysroot-s4` with the S4 syscall
  backend (`os/user/svr4/s4_syscalls.S`).

Nothing in this document claims GTK 3 is bootable or complete. It records what
cross-builds, what runs inside UnixWare 1.0, and the precise remaining
blockers.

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
| gdk-pixbuf | 2.42.10 | builds (main library; loaders disabled) | **PASS** version 2.42.10, 2×2 RGBA pixbuf |
| ATK | 2.38.0 | builds | **PASS** version 2.38.0 + `atk_no_op_object_new` |
| user-space thread layer | ReUnix C11 | builds into `libpthread.a` | **PASS** 2 threads, mutex counter=200, TLS, join |
| HarfBuzz | 8.3.0 | builds (`libharfbuzz.a`, minimal C++11 headers) | linked into Pango |
| Pango | 1.42.4 | builds (`libpango-1.0.a`, `libpangoft2-1.0.a`, `libpangocairo-1.0.a`) | linked into GTK configure |
| GTK 3 | 3.24.38 | configure passes; full toolkit compile still blocked on Xlib internals; the standalone GTK 3 demo links and runs (see §4.4) | demo window drawn on the ReUnix X11 server (text missing glyphs: no fonts in guest) |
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

### 4.3 GTK 3.24.38 — configure passes, compile blocked

`meson setup` now passes all dependency checks (glib, gdk-pixbuf, atk, pango,
harfbuzz, cairo-xlib, xrandr/xi/xcursor/xfixes/xdamage/xcomposite, epoxy).
The compile stage is blocked on Xlib internals that GTK's X11 backend uses
directly (`Xlibint.h`: `_XAsyncHandler`, `xReply`, `Display` internals for
`gdkasync.c`, `XESetCloseDisplay`/`XAddExtension`) and on libepoxy's
header/OS assumptions. ReUnix exposes only the public Xlib wire subset so far.
Those Xlib internal entry points are the next step for a compiled GTK 3
library; the runtime X11/RENDER server itself is now verified on S4.

### 4.4 GTK 3.24.38 demo — runs fullscreen on the ReUnix X11 server

Separate from the full GTK 3 library (which still stops on the Xlib internals
listed above), a standalone GTK 3.24.38 demo program
(`os/user/cmd_gtk3_demo.c`, built by `tools/w3/build-svr4-gtk.sh gtk-demo`)
links against the static GTK/Pango/Cairo chain and runs inside the UnixWare 1.0
guest on the ReUnix X11 server (`build-x86/svr4/Xorg`, RENDER-capable). The
server gained `_NET_WM_STATE_FULLSCREEN` handling and an S4 VBE presenter
(`os/user/svr4/s4_vbe_present.c`) so the fullscreen window reaches the guest
VGA. Harness: `tests/sysv/run-w3-svr4-gtk3.sh` (9 checks, PR #569, merged;
run recorded in Captain report REUN-77: 800x600x32, draw area 776x512).

Known gaps, not claimed as working: text renders as missing-glyph boxes because
the guest has no fonts or fontconfig cache installed; the full GTK 3 library
still does not compile; no raw guest log for the demo is committed to the repo
(it lives under untracked `build-x86/svr4/guest-gtk3`).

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

## 6. Reproduce

```sh
tools/w3/fetch-sources.sh            # pins + verifies all tarballs
tools/w3/build-svr4-gtk.sh all       # sysroot + working chain through Pango
tools/w3/build-svr4-x11.sh           # S4 Xorg, x11wire, TLI socket probes
tests/sysv/run-w3-svr4-gtk-chain.sh  # private UnixWare 1.0 guest, 64 MiB, own ports
tests/sysv/run-w3-svr4-x11.sh        # TLI socket + S4 X11 RENDER guest tests
```

The guest runners use their own work directories and monitor/telnet ports and
never touch other threads' VMs.
