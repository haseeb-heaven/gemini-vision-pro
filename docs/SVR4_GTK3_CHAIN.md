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
| Cairo (+cairo-gobject) | 1.18.0 | builds (`-Dxlib=disabled`) | **PASS** version 1.18.0, pixel `0xffff0000`, stride 64 |
| fribidi | 1.0.13 | builds | static input for Pango |
| gdk-pixbuf | 2.42.10 | builds (main library; loaders disabled) | **PASS** version 2.42.10, 2×2 RGBA pixbuf |
| ATK | 2.38.0 | builds | **PASS** version 2.38.0 + `atk_no_op_object_new` |
| user-space thread layer | ReUnix C11 | builds into `libpthread.a` | **PASS** 2 threads, mutex counter=200, TLS, join |
| HarfBuzz | 8.3.0 | **BLOCKED** (C++ standard library) | not run |
| Pango | 1.42.4 (and 1.50.14) | **BLOCKED** (requires HarfBuzz) | not run |
| GTK 3 | 3.24.38 | **BLOCKED** (requires Pango) | not run |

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
- **STREAMS/TLI socket adapter — not implemented yet.**
  Measured source facts (USL SVR4.2 tree `calmsacibis995/usl-svr42`):
  - i386 syscall table has **no `socketcall`** (`i386/uts/svc/syscall.h`);
    only `getmsg` (85) / `putmsg` (86) STREAMS primitives.
  - `libsocket` is a user-land library over STREAMS: `socket()` opens a device
    from `getnetconfig` (`/dev/ticotsord` for AF_UNIX loopback, `/dev/tcp` /
    `/dev/udp` for INET), pushes `sockmod` with `I_PUSH`, and drives TPI
    messages (`T_BIND_REQ`, `T_CONN_REQ`, `T_CONN_IND`, `T_CONN_RES`, …).
  - AF_UNIX addresses are encoded by `sockmod` as a `bind_ux` vnode reference
    (a FIFO `mknod` + `stat` dev/ino), while the loopback provider itself
    treats the address as opaque bytes.
  - `t_accept()` uses `ioctl(I_FDINSERT)` to insert the accepting endpoint's
    queue pointer into `T_CONN_RES`.
  This adapter (AF_UNIX first, then `/dev/tcp`) is the next concrete step for
  the X11 server port; it was not written in this increment.
- **SVR4 LWP syscalls** (reference: `SYS_lwpcreate=173`, `lwpexit=174`,
  `lwpwait=175`, `lwpself=176`, `lwpinfo=177`, `lwpkill=193`,
  `lwpsuspend=203`, `lwpcontinue=204`) remain unused; the cooperative
  user-space layer satisfies the current chain.

## 4. Host/guest blockers

### 4.1 HarfBuzz 8.3.0 requires a C++ standard library

HarfBuzz core is C++11 (`src/*.cc`, `hb-algs.hh`, `hb-meta.hh`) and includes
`<algorithm>`, `<type_traits>`, `<memory>`, `<new>`, `<functional>`,
`<initializer_list>`, `<atomic>`, `<mutex>`. The ReUnix IA-32 sysroot is C11
only. A cross C++ driver (`tools/w3/i386-reunix-cxx`) compiling against
header-only libc++ was prototyped; compilation gets past libc++ configuration
but conflicts with the minimal freestanding C library surface (e.g. missing
`wchar`/`ldiv`/`FP_*`/standard C++ header dependencies), so HarfBuzz does not
build yet.

### 4.2 Pango requires HarfBuzz

- Pango 1.50.14 requires HarfBuzz >= 2.6 at configure time.
- Pango 1.42.4 (meson) also gates its FreeType/Fontconfig backends on
  `harfbuzz_dep.found()` (`meson.build:297-298`), so with no HarfBuzz there
  are "No Cairo font backends found" and no usable `pangoft2`/`pangocairo`.

### 4.3 GTK 3.24.38 requires Pango

GTK 3.24.38's meson setup reaches `pango` and falls back to its bundled pango
subproject (which requires GLib >= 2.88; this tree has GLib 2.74.7). GTK also
needs `libepoxy`, `xkbcommon`, the X11 client libraries and, at runtime, an
X server with RENDER; those are downstream of Pango.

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
tools/w3/build-svr4-gtk.sh all       # sysroot + all working stages
tests/sysv/run-w3-svr4-gtk-chain.sh  # private UnixWare 1.0 guest, 64 MiB, own ports
```

The guest runner uses its own work directory and monitor/telnet ports
(4705 / 26635) and never touches other threads' VMs.
