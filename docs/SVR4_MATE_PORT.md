# AT&T SVR4.2 upstream MATE port — status and evidence (issue #573)

- **Date:** 2026-12-27
- **Agent:** Agent E2 (REUN-91), upstream MATE side (GTK 3 itself is Agent E / REUN-78)
- **Target:** AT&T SVR4.2 / UnixWare 1.0, plain C, 32-bit x86
- **Branch:** `feature/reun-91-mate-upstream`
- **Upstream source:** `https://github.com/mate-desktop` release tarballs only,
  pinned and SHA-256 verified in `tools/sysv/mate/sources.sha256`.
  Licenses (`COPYING`, `COPYING.LIB`) stay verbatim in each tarball and are
  copied unchanged into the staged prefix.

Nothing below is claimed to run unless a QEMU guest run or a real compile
produced it. Configure-only success is listed as configure-only.

## 1. Tooling

- `tools/sysv/mate/sources.sha256` — pinned versions, checksums, URLs for
  mate-desktop, mate-menus, marco, mate-panel, mate-session-manager,
  mate-settings-daemon, mate-control-center, caja, pluma, mate-terminal.
- `tools/sysv/mate/fetch-sources.sh` — download + SHA-256 verify.
- `tools/sysv/mate/build-mate.sh` — stages the GTK 3 overlay into
  `build-x86/mate-s4`, applies the documented patch series, builds components
  in dependency order, and builds the guest probe.
- `tools/sysv/mate/patches/<component>/` — isolated port patches, each with a
  stated reason (see section 4).
- `tests/sysv/mate-probe.c` + `tests/sysv/run-w3-svr4-mate.sh` — guest regression
  test that links real upstream `libmate-desktop-2.a` and runs it in UnixWare.

Build commands (host):

```sh
sh tools/sysv/mate/fetch-sources.sh
sh tools/sysv/mate/build-mate.sh all
sh tests/sysv/run-w3-svr4-mate.sh
```

## 2. Verified results

| Component | Version | Configure | Compile | Guest run |
| --- | --- | --- | --- | --- |
| mate-desktop | 1.28.3 | PASS | **PASS** (`libmate-desktop-2.a`, 32-bit ELF) | **PASS** (`REUNIX_MATE_DESKTOP_OK`, `W3_S4_RC=0`) |
| mate-menus | 1.28.1 | PASS | **PASS** (`libmate-menu.a`) | not run yet |
| marco | 1.28.2 | PASS (with patch series) | **BLOCKED** — missing ReUnix Xlib/libc surface | not run |
| mate-session-manager | 1.28.2 | **BLOCKED** — needs `dbus-glib-1` | — | — |
| mate-settings-daemon | 1.28.0 | **BLOCKED** — needs `libxklavier` (after gthread fix) | — | — |
| mate-panel | 1.28.8 | **BLOCKED** — needs `ice`, `sm` (X Session Management) | — | — |
| mate-control-center | 1.28.2 | **BLOCKED** — needs `libmarco-private` (marco) | — | — |
| caja | 1.28.1 | **BLOCKED** — needs `gail-3.0` (and session support) | — | — |
| pluma | 1.28.1 | **BLOCKED** — needs `gtksourceview-4`, `libpeas-1.0`, `libpeas-gtk-1.0` | — | — |
| mate-terminal | 1.28.3 | **BLOCKED** — needs `vte-2.91` | — | — |

Guest evidence (`tests/sysv/run-w3-svr4-mate.sh`, UnixWare 1.0, 96 MiB):

```
REUNIX_MATE_DESKTOP_ITEM name=ReUnix Mate Probe exec=/bin/true type=2
REUNIX_MATE_DESKTOP_RC=0
REUNIX_MATE_DESKTOP_OK
W3_S4_RC=0
```

The probe is a static 32-bit ELF executable linking upstream
`libmate-desktop-2.a` and the ReUnix GTK 3 / GLib / Cairo / Pango / ATK chain.
It parses a `.desktop` entry with upstream `mate_desktop_item_new_from_string`
and reads its attributes inside the SVR4 guest.

## 3. What blocks each component

- **marco (window manager):** configures after the port patches; compile stops
  with 14 failing translation units. Required Xlib/sysroot APIs that ReUnix does
  not provide yet:
  - Xlib core: `XAddToSaveSet`, `XRemoveFromSaveSet`, `XAllowEvents`,
    `XChangeActivePointerGrab`, `XGrabButton`, `XUngrabButton`, `XWindowEvent`,
    `XPutBackEvent`, `XDisplayName`, `XGetGCValues`, `XFillRectangles`,
    `XInstallColormap`, `XUninstallColormap`, `XLoadQueryFont`, `XUnloadFont`,
    `XFreeFontInfo`, `XKeysymToString`.
  - Xutil/Shape: `XCreateRegion`, `XDestroyRegion`, `XSubtractRegion`,
    `XUnionRectWithRegion`, `XShapeCombineRegion`, `Region`, `XFontStruct`,
    `font_info`.
  - Xlib internals: `Xmalloc`, `Xcalloc`, `_XGetAsyncData`, `CARD32`.
  - Constants/macros: `AnyModifier`, `AsyncPointer`, `AsyncKeyboard`,
    `ReplayPointer`, `ReplayKeyboard`, `MappingKeyboard`, `MappingModifier`,
    `PropertyNewValue`, `PropertyDelete`, `BadAlloc`, `BadAccess`,
    `BadImplementation`.
  - libc: `select`/`fd_set`/`FD_SET`/`FD_ZERO`, `clock`/`CLOCKS_PER_SEC`.
- **mate-session-manager:** `pkg-config dbus-glib-1` missing (ReUnix has
  `libdbus` only, no GLib D-Bus bindings module).
- **mate-settings-daemon:** `gthread-2.0.pc` was missing (GThread is part of the
  GLib archive on ReUnix; compatibility `.pc` now staged by the MATE build
  script), then blocks on `libxklavier` (XKB keyboard layout library).
- **mate-panel:** needs `ice`, `sm` (X Session Management client libraries) and
  `libwnck-3.0`.
- **mate-control-center:** needs `libmarco-private` from a built marco.
- **caja:** needs `gail-3.0` (GTK 3 accessibility module) and `ice`/`sm`.
- **pluma:** blocks on `gtksourceview-4` and `libpeas-1.0`/`libpeas-gtk-1.0`
  (or `--disable-spell` removes Enchant, but not the source view/plugin deps).
- **mate-terminal:** needs `vte-2.91` (VTE terminal widget, itself a GTK 3
  client library that must be built and ported first).

Shared-file needs reported to the platform owners (not edited here):

1. `tools/w3/build-svr4-gtk.sh` / sysroot `gtk+-3.0.pc` omits `atk` and
   `libepoxy` from `Requires`, although GTK 3 headers include `atk/atk.h` and
   epoxy unconditionally. The MATE build script stages corrected `.pc` files
   under `tools/sysv/mate/pkgconfig/`; the GTK chain should emit them itself.
2. Overlay `.pc` files copied from a GTK build embed the absolute build worktree
   in include/lib paths; the MATE build script rewrites them to the staged
   prefix.
3. ReUnix `libX11` / `X11/X.h` needs the Xlib surface listed above before marco
   or any window manager can compile; `X11/X.h` also defines `RROutput`,
   `RRCrtc`, `RRMode`, `Rotation` unconditionally (port patch 0001 for
   mate-desktop accounts for that).
4. ReUnix Xrandr is a RandR 1.0 client subset; mate-desktop and marco treat
   RandR 1.3 as optional, so the MATE build hides `xrandr.pc`.

## 4. Patch series (all documented upstream behavior changes)

- `patches/mate-desktop/0001-disable-randr-fallback-typedefs.patch` — drop the
  upstream `!HAVE_RANDR` fallback `int` typedefs in `mate-rr.c` because ReUnix
  `X11/X.h` unconditionally defines `RROutput`/`RRCrtc`/`RRMode`/`Rotation`.
- `patches/marco/0001-make-libcanberra-and-xres-optional.patch` — make
  `libcanberra-gtk3` (bell/workspace sounds) and `libXres` (process lookup)
  optional dependencies in marco's meson build and guard their call sites with
  `HAVE_LIBCANBERRA` / `HAVE_XRES`; also make `zenity` (runtime dialog helper)
  a non-required program. On the SVR4 guest these features are absent; macro
  fallbacks (classic X11 bell, no XRes PID lookup) are upstream behavior.
