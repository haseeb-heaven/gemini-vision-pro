# AT&T SVR4.2 upstream MATE port — status and evidence (issue #573)

- **Date:** 2026-12-27 (latest guest verification 2026-12-31 on `develop` at
  `150f2841`, re-checked at `de574487`; see the last section)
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
| marco | 1.28.2 | PASS (with patch series) | **PASS** (`libmarco-private.a`, static 32-bit `marco`) | **PASS (launch + lifecycle)** — `MARCO_STARTED`, `MARCO_ALIVE_EARLY`, `REUNIX_GTK3_APP_OK`, `MARCO_ALIVE_LATE`, `W3_S4_RC=0` via `tests/sysv/run-w3-svr4-marco.sh` |
| mate-session-manager | 1.28.2 | PASS (with `dbus-glib` dependency) | **PASS** (static 32-bit `mate-session`) | **PASS (starts and stays alive)** — `REUNIX_MATE_SESSION_STARTED`, `REUNIX_MATE_SESSION_ALIVE` and `REUNIX_MATE_SESSION_ALIVE_AFTER_PROBE` via `tests/sysv/run-w3-svr4-mate-session.sh`; autostart liveness markers still fail, see the 2026-12-31 snapshot |
| mate-settings-daemon | 1.28.0 | PASS | **PASS** (static 32-bit `mate-settings-daemon` with the built-in xsettings plugin) | **PASS** — `sysv-mate-msd` 8/8 PASS (owns `org.mate.SettingsDaemon`, XSETTINGS `Menta`/`menta`) |
| mate-panel | 1.28.8 | PASS (with `ice`/`sm`) | **PASS** (static 32-bit `mate-panel`, in-process applets) | **PASS for the panel itself** — registers `org.mate.Panel` and draws the bottom panel (workspace switcher, task button, clock) in `docs/screenshots/mate-session.png`; the `REUNIX_PANEL_ALIVE` marker of the appearance test races with the session-autostarted panel |
| mate-control-center | 1.28.2 | not built (needs `libmarco-private` staging) | — | — |
| caja | 1.28.1 | PASS | **PASS** (static 32-bit `caja`) | **FAIL (open)** — starts and takes a window, then aborts on `Icon 'image-missing' not present in theme Adwaita`; see `docs/screenshots/caja-folder.png` |
| gtksourceview | 4.8.4 | PASS | **PASS** (`libgtksourceview-4.a`, static 32-bit with linked GResource) | loaded by pluma |
| libpeas | 1.36.0 | PASS (with introspection stub) | **PASS** (`libpeas-1.0.a`, `libpeas-gtk-1.0.a`) | loaded by pluma |
| pluma | 1.28.1 | PASS | **PASS** (`pluma`, static 32-bit ELF, 11 MB) | **PASS** — opens its text file inside a real MATE session; screendump shows the file text (`tests/sysv/run-w3-svr4-mate-apps.sh`) |
| vte | 0.70.6 | PASS (C++17 with small libc++ shim) | **PASS** (`libvte-2.91.a`) | linked into mate-terminal |
| mate-terminal | 1.28.3 | PASS | **PASS** (`mate-terminal`, static 32-bit ELF, 10 MB) | **PASS** — window maps in the MATE session, the child shell runs and VTE paints its prompt and command output (`REUNIX_TERM_DEMO` marker plus screendump) |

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

Marco guest evidence (`tests/sysv/run-w3-svr4-marco.sh`, UnixWare 1.0, 320 MiB):

```
MARCO_STARTED
MARCO_ALIVE_EARLY
REUNIX_GTK3_APP_OK
MARCO_ALIVE_LATE
W3_S4_RC=0
```

## 3. What blocks each component

- **marco (window manager):** builds as a static 32-bit ELF (`marco` 1.28.2)
  including `libmarco-private.a` (patched to `library()` in
  `0002-build-libmarco-private-as-static-archive.patch` because ReUnix has no
  dynamic loader), and runs in the guest as an external X11 window manager.
  The ReUnix X server now detects root `SubstructureRedirectMask` selection,
  suppresses the built-in WM, and delivers ICCCM `MapRequest` events. Remaining
  gap for full management: `marco` creates its frame window on `MapRequest`
  but does not yet reparent/map the client window, so the client stays
  unmapped; the guest test currently verifies launch, lifecycle, and clean
  co-existence with the GTK 3 app. The Xlib/libc surface it needed is now implemented in
  `os/user/libx11_trueunix.c` and the sysroot headers: save-set, button grabs,
  allow-events, `XWindowEvent`/`XPutBackEvent`, `XGetGCValues`,
  `XFillRectangles`, colormap install, fonts (`XLoadQueryFont`, `XQueryFont`,
  `XUnloadFont`, `XFreeFontInfo`), keysym names, Xutil regions
  (`XCreateRegion`/`XUnionRectWithRegion`/`XIntersectRegion`/`XSubtractRegion`
  /`XPointInRegion`/`XClipBox`), `XShapeCombineRegion`, `Xmalloc`/`Xcalloc`
  /`Xrealloc`/`Xfree`, `_XGetAsyncData`, `XDrawSegments`,
  `XSetWindowBorderWidth`, `XListProperties`, `XWindowAttributes.win_gravity`,
  `Display.resource_mask`, plus `select`/`fd_set` and `clock`/`CLOCKS_PER_SEC`.
- **mate-session-manager:** `pkg-config dbus-glib-1` missing (ReUnix has
  `libdbus` only, no GLib D-Bus bindings module).
- **mate-settings-daemon:** `gthread-2.0.pc` was missing (GThread is part of the
  GLib archive on ReUnix; compatibility `.pc` now staged by the MATE build
  script), then blocks on `libxklavier` (XKB keyboard layout library).
- **mate-panel:** needs `ice`, `sm` (X Session Management client libraries) and
  `libwnck-3.0`.
- **mate-control-center:** needs `libmarco-private` from a built marco.
- **caja:** needs `gail-3.0` (GTK 3 accessibility module) and `ice`/`sm`.
- **pluma / mate-terminal:** both build and install as static 32-bit ELF
  binaries. `tests/sysv/run-w3-svr4-mate-apps.sh` starts a real
  mate-session + mate-panel session in a private UnixWare 1.0 guest, launches
  both apps and refreshes `docs/screenshots/mate-pluma.png` and
  `mate-terminal.png`.
  - **pluma 1.28.1: PASS.** Opens its text file inside the session and the
    screendump shows the file text ("ReUnix editor proof", "AT&T System V R4.2 /
    UnixWare 1.0", "pluma 1.28.1 inside the MATE session").
  - **mate-terminal 1.28.3: PASS.** The window maps, the spawned shell runs
    its commands (`REUNIX_TERM_DEMO` in `/tmp/reunix-term-ran`) and the
    screendump shows VTE painting the "ReUnix UnixWare 1.0 MATE terminal"
    banner, `uname -a`, `id` and the `reunix#` prompt.
  - Guest-side fixes needed to spawn the child at all: `posix_openpt` /
    `ptsname` now use UnixWare's `/dev/ptypN` and `/dev/ttypN` devices
    (`os/user/posix_shim.c`), and `poll()` maps `POLLIN`/`POLLOUT` to the
    STREAMS `POLLRDNORM`/`POLLWRNORM` bits for those pty masters only.
    `posix_openpt` also honours `O_NONBLOCK`/`O_CLOEXEC` in the shim fd table.
    VTE's `fdwalk` fallback was taught to use `getrlimit(RLIMIT_NOFILE)` on
    SVR4 (`patches/vte/0006-fdwalk-open-max-on-svr4.patch`), with the sysroot
    `sys/resource.h` declarations wrapped in `extern "C"`.
  - **Why VTE showed no output (fixed):** the pty master read path works
    (a guest probe read `ptyprobe-hi` from `/dev/ptyp0`), and VTE's
    `g_unix_fd_add_full` source was registered, but `pty_io_read()` never ran.
    `vte_terminal_watch_child()` calls GLib's `g_child_watch_add_full()`,
    which calls `waitpid(pid, &status, WNOHANG)` while setting up the watch.
    The SVR4 shim's `waitpid()` ignored `WNOHANG` and blocked in `wait(2)`
    until the shell child exited, so the spawn callback and the GLib main loop
    stalled before VTE could read or paint. SVR4.2 exposes `waitid(2)` as
    syscall 107 (`waitsys`); `os/user/svr4/s4_syscalls.S` now provides
    `v7_waitsys`, and `waitpid()` implements `P_PID`/`P_PGID`/`P_ALL` with
    `WNOHANG`/`WUNTRACED` through it, converting the returned `siginfo_t`
    (pid/status/code) back to a wait status.
- **tooling added:** `tools/sysv/mate/build-pluma-terminal.sh` builds
  gtksourceview 4.8.4, libpeas 1.36.0, pluma 1.28.1, vte 0.70.6 and
  mate-terminal 1.28.3 in dependency order into `build-x86/mate-s4` and
  stages `build-x86/svr4/{pluma,mate-terminal,pluma-terminal-data.tar}`.
  Its patches live under `tools/sysv/mate/patches/{gtksourceview,libpeas,vte}`.
  Host prerequisite: network access to the pinned tarballs in
  `tools/sysv/mate/sources.sha256` and `~/.capy/work/reunix-mate` sources.
- **S4 platform fixes needed by these apps:**
  - `os/user/v7_posix_extra.c`: `pthread_sigmask()` is a no-op on S4. The
    previous implementation called `sigprocmask()`, which returned with EBX
    clobbered; GLib's `g_get_worker_context()` then crashed on its next
    global store when called from GTask type init.
  - `patches/gtksourceview/0002-keep-gresource-linked.patch` keeps the
    bundled GResource linked into the static library (GtkSourceView's
    completion UI resource must be registered or GtkSourceView aborts).
  - `os/user/posix_shim.c`: `poll()` on S4 now busy-polls with `v7_thread_yield()`
    while waiting, because the S4 pthread implementation is cooperative and a
    blocking `poll()` (the GLib main loop's idle wait) starved GLib worker
    threads. Before this change GTask async file loads never completed and
    GtkApplication windows were never mapped; mate-terminal now maps its
    window and passes the framebuffer check.
  - `pluma-terminal-data.tar` must be ustar (no AppleDouble/PAX entries) and
    extract with `cd /usr/share && tar xf` since the guest's SVR4 tar has no
    `-C` support; it carries
    `/usr/share/{gtksourceview-4,pluma,applications,icons}`. The placeholder
    Hicolor icons under `tools/sysv/mate/icons/` keep GTK's fatal
    `image-missing` icon lookup satisfied.
  - `build-pluma-terminal.sh` now cross-builds libpng 1.6.43 (installing
    `png.h`/`pngconf.h`/`pnglibconf.h` and `libpng16.a`) and rebuilds
    gdk-pixbuf 2.42.10 with `-Dpng=enabled -Dbuiltin_loaders=png`, appending
    `-lpng16 -lz` to the staged `gdk-pixbuf-2.0.pc`. The previous GTK chain
    built gdk-pixbuf with all loaders disabled, so GTK aborted in
    `ensure_surface_for_gicon` when it tried to load any icon PNG.
  - The shared `build-mate.sh session` call is made with a clean pkg-config
    environment so host tool checks do not see the cross wrapper. The
    GtkSourceView install removes any `libgtksourceview-4.so` left beside the
    static archive so pluma always links the archive.
- **shared-file hook for `tools/sysv/mate/build-mate.sh`:**
  `pluma-terminal) sh "$ROOT/tools/sysv/mate/build-pluma-terminal.sh" all ;;`
  (one case line; the shared script is not edited here).

Shared-file needs reported to the platform owners (not edited here):

1. **Done in this branch:** `tools/w3/build-svr4-gtk.sh` and
   `tools/build-trueunix-sysroot.sh` now write `gtk+-3.0.pc` with `atk` and
   `libepoxy` in `Requires` and complete static link flags (`-lgtk-3 -lgdk-3
   ...`). `tools/sysv/mate/pkgconfig/gtk+-3.0.pc` is kept in sync.
2. **Done in this branch:** overlay `.pc` files no longer embed build-worktree
   paths; `normalize_pc()` in `tools/w3/build-svr4-gtk.sh` rewrites them to
   `prefix=/usr` after every stage.
3. **Done in this branch:** `X11/X.h` no longer defines `RROutput`, `RRCrtc`,
   `RRMode` or `Rotation`; those live in `X11/extensions/Xrandr.h` like
   upstream libXrandr. The full Xlib surface marco needed is implemented.
4. **Done in this branch:** the Xrandr header/implementation covers the RandR
   1.0–1.2 client subset used by mate-desktop/marco (`XRRScreenResources`,
   `XRRCrtcInfo`, `XRROutputInfo` field names match upstream, plus
   `XRRGetScreenSizeRange`, `XRRSetScreenSize`, `XRRSetOutputPrimary`,
   gamma helpers, `XRRGetMonitors`). `xrandr.pc` stays visible to the MATE
   build so mate-desktop compiles its RandR path (`HAVE_RANDR`).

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

## 5. MATE session stack bring-up (2026-12-28, issue #573)

This follow-up branch (`feature/mate-session-components`) builds the missing
dependency libraries and the real MATE session components, and proves a live
MATE session in the UnixWare 1.0 guest.

### Dependency libraries built and staged

All sources are pinned in `tools/sysv/mate/sources-deps.sha256` and fetched by
`tools/sysv/mate/fetch-sources.sh`. The reproducible builder is
`tools/sysv/mate/build-mate-deps.sh`, which stages static 32-bit ELF archives
into `build-x86/mate-s4/usr`:

| Library | Version | Result |
| --- | --- | --- |
| xorgproto | 2024.1 | headers installed |
| xtrans | 1.5.2 | headers installed |
| libXau | 1.0.11 | `libXau.a` |
| libICE | 1.1.1 | `libICE.a` (patch: `iceauth.c` time declaration) |
| libSM | 1.2.4 | `libSM.a` |
| libxml2 | 2.12.5 | `libxml2.a` |
| sqlite | 3.45.1 | `libsqlite3.a` |
| dbus | 1.14.10 | `libdbus-1.a` + `dbus-daemon` (patch: no sysconf/urandom dependency) |
| dbus-glib | 0.112 | `libdbus-glib-1.a` + generated `dbus-glib-bindings.h` |
| libsoup | 2.74.3 | `libsoup-2.4.a` (patch: libpsl optional) |
| libwnck | 3.36.0 | `libwnck-3.a` (patch: build static library) |
| libmateweather | 1.28.0 | `libmateweather.a` |

### Components built

- `mate-session-manager` 1.28.2 — static 32-bit `mate-session`, built with
  `tools/sysv/mate/build-mate.sh mate-session-manager` (patch: GLib 2.74
  `g_variant_builder_init` for the statically-generated builder).
- `mate-panel` 1.28.8 — static 32-bit `mate-panel` with in-process applets,
  built with `tools/sysv/mate/build-mate.sh mate-panel` (patch: guard XInput2
  force-quit code behind `XINPUT_2`).
- `marco` 1.28.2 — window manager from the earlier bring-up.
- Missing panel GSettings enums are supplied by
  `tools/sysv/mate/gschemas/00-org.mate.panel.enums.gschema.xml` and compiled
  together with the component schemas by `build-mate.sh schemas`.

### Guest test

`tests/sysv/run-w3-svr4-mate-session.sh` boots a private UnixWare 1.0 QEMU
guest, starts the ReUnix X server (`Xorg`), a real session `dbus-daemon`,
`mate-session --debug`, `marco`, and `mate-panel`, verifies each process is
alive, and captures `docs/screenshots/mate-session.png` showing the MATE panel
(workspace switcher and clock) on the X root window.

The last run produced:

```
PASS REUNIX_DBUS_STARTED
PASS REUNIX_MATE_SESSION_STARTED
PASS REUNIX_MATE_SESSION_ALIVE
PASS REUNIX_MARCO_ALIVE
PASS REUNIX_PANEL_ALIVE
PASS SCREENDUMP-mate-session
PASS W3_S4_RC=0
```

Known limitation: `mate-session` does not autostart `marco` and `mate-panel`
through the ReUnix GSettings/dconf adapter yet (`GModule-CRITICAL` when loading
autostart modules). The test launches both manually after the session manager
and session bus are up; the session binary itself is alive for the whole test.

### Shared ReUnix compatibility additions made for this stack

- `os/user/posix_shim.c`: SVR4 `waitpid` via `waitsys` (syscall 107, `waitid(2)`) with `WNOHANG`, `labs`, `socket()`
  handling of `SOCK_CLOEXEC`/`SOCK_NONBLOCK`, SVR4 `getrlimit` resource number
  mapping for `RLIMIT_NOFILE`/`RLIMIT_NPROC`.
- `os/user/v7_posix_extra.c`: `inet_ntoa`, `getgrnam_r`, `initgroups`, syslog
  stubs, `popen`/`pclose`, `execl`/`execlp`, `tzset`/`tzname`, regex stubs.
- `os/user/libx11_trueunix.c` / `os/user/libxext_trueunix.c`:
  `XGetWMHints`, `XMapRaised`, `XGetClassHint`, `XDisplayOfScreen`, and XSync
  stubs split into libXext.
- Sysroot headers extended for the above (`grp.h`, `sys/resource.h`,
  `sys/socket.h`, `netinet/in.h`, `syslog.h`, `fenv.h`, `regex.h`,
  `time.h`, `X11/extensions/sync*.h`).
- `os/user/svr4/s4_syscalls.S`: added `v7_pause` stub.
- `tools/build-trueunix-sysroot.sh`: `libm.a` stub and libXext/libXrender
  archives; `tools/w3/build-svr4-gtk.sh`: GLib `.pc` dependency fixes.

### Clean-tree reproducibility fixes (2026-12-29)

- `tools/sysv/mate/build-mate-deps.sh all` now succeeds from an empty dependency
  work directory and a fresh MATE overlay prefix:
  - xorgproto is installed into a staging directory; its `pkg-config` files
    are copied, while only headers absent from the S4 sysroot are installed so
    the ReUnix X11 headers are not shadowed.
  - The S4 `fd_set` exposes `bits`, `fds_bits`, and `__fds_bits` aliases in an
    anonymous union, satisfying xorgproto's configure probe without changing
    the 128-byte ABI. `unistd.h` adds the missing `_PC_*` pathconf constants,
    `syslog.h`/`v7_posix_extra.c` add `vsyslog`, and `netinet/ip.h` is added
    for dbus tools.
  - The `i386-reunix-pkg-config` wrapper also searches `usr/share/pkgconfig`
    (where xtrans and several upstream `.pc` files install).
  - dbus-glib builds `dbus-gmain` first and skips its non-cross-buildable
    examples; the host-generated `dbus-glib-bindings.h` is built cleanly with
    host clang in the MATE work directory.
  - libsoup disables the cross-host TLS check (`-Dtls_check=false`); libwnck
    builds as a static archive with tools/tests skipped (no libXi dependency).
- `tools/sysv/mate/build-mate.sh mate-session-manager` now builds
  `mate-submodules/libegg` before `mate-session`, installs the mate-menus
  `.pc`/headers for `mate-panel`, and applies the GL test dependency patch
  (`xcomposite/gl/epoxy` → `glib-2.0/libepoxy`) so the clean tree configures.
- `sh tools/sysv/mate/build-mate.sh session` completes from this clean state,
  and the guest test still produces all PASS and the MATE screenshot.

### Fresh dbus-daemon runtime fixes (2026-12-29)

- `os/user/posix_shim.c`: SVR4 `setrlimit()` now maps `RLIMIT_NOFILE` and
  `RLIMIT_NPROC` to the SVR4 resource numbers (5/7) like `getrlimit()`;
  `socketpair()` now strips `SOCK_CLOEXEC`/`SOCK_NONBLOCK` like `socket()`
  and records close-on-exec.
- `os/user/svr4/s4_tli_sockets.c`: implemented `V7_SOCKOP_SOCKETPAIR` for
  `AF_UNIX`/`SOCK_STREAM` using a private `/tmp/.s4sp-*` TLI listener, client
  connect, and accepted peer, so the freshly built dbus-daemon's reload
  socketpair succeeds on AT&T SVR4.2.
- `tools/sysv/mate/build-mate-deps.sh` and `build-mate.sh` now stage the
  freshly built `dbus-daemon` into `build-x86/svr4/`.
- `tests/suites.manifest`: registered `sysv-mate-session`.
- Guest test with the fresh daemon: all PASS (`REUNIX_DBUS_STARTED` ...
  `W3_S4_RC=0`).

### Session-bus TLI socket fixes (2026-12-30)

- `os/user/svr4/s4_tli_sockets.c`: fixed the AF_UNIX bind/connect address to
  use the SVID Issue 2 stat layout returned by UnixWare 1.0 (16-bit `st_dev`
  and `st_ino`). The earlier 32-bit raw read picked up `st_mode` as part of
  the TLI `ux_extaddr` inode, so dbus-daemon's `chmod(path, 0777)` changed the
  address after bind and every client connect was rejected with
  `T_DISCON_IND` (surfaced as `EADDRINUSE` from the stale error state).
- `build_bind_ux()` is now split by operation: bind creates the socket FIFO
  node, while connect only stats the destination and never creates or mutates
  the socket path. `listen()` verifies the `T_BIND_ACK` response instead of
  ignoring errors; connect reports the `T_DISCON_IND` reason to `v7_errno`
  instead of leaving a stale `EEXIST`.
- `os/user/sysroot/include/sys/stat.h`: `S_ISSOCK()` now checks the file type
  instead of always returning false.
- `tools/sysv/mate/patches/dbus/0002-unlink-stale-socket-node.patch`: on SVR4,
  AF_UNIX socket nodes are FIFO vnodes, so dbus-daemon's `S_ISSOCK()` check
  skipped cleanup and a killed session left a stale `/tmp/reunix-bus` that
  blocked the next bind with `EADDRINUSE`. The daemon now unlinks any
  non-directory at the configured path before binding.
- UnixWare 1.0 has no Linux abstract socket namespace; the session bus uses
  the filesystem path `unix:path=/tmp/reunix-bus`, which this shim supports.
- `tests/sysv/run-w3-svr4-dbus-tli.sh` boots the UnixWare 1.0 guest, runs a
  real upstream `dbus-daemon` and the real static `libdbus` client, checks
  connect-to-missing (`ENOENT`) and duplicate-bind (`EADDRINUSE`) semantics,
  and restarts the daemon over the stale FIFO node.

### Session-bus bring-up test on the TLI shim (2026-12-30)

The TLI socket fixes above are exercised end to end by a real session bus:

- `tools/sysv/mate/build-mate-deps.sh` and `build-mate.sh` now stage
  `dbus-daemon`, `dbus-send` and `dbus-launch` into `build-x86/svr4/`.
- `tests/sysv/run-w3-svr4-dbus-session.sh` boots the UnixWare 1.0 guest,
  writes a permissive session config to `/tmp/session.conf`, and starts the
  bus with `dbus-launch --config-file=/tmp/session.conf --sh-syntax` on the
  filesystem socket `unix:path=/tmp/reunix-bus` (UnixWare 1.0 has no abstract
  socket namespace). The exported `DBUS_SESSION_BUS_ADDRESS` is checked
  against `/tmp/reunix-bus` and the daemon pid is confirmed alive.
- Real upstream `dbus-send --session --print-reply --dest=org.freedesktop.DBus`
  runs `ListNames` (the daemon replies with its name array), `NameHasOwner`
  for the test service (returns `boolean true`), and a method call to
  `org.reunix.Test.Echo` returns `string "echo:hello"`.
- `tests/sysv/dbus-service-probe.c` is a static libdbus service that owns
  `org.reunix.TestService` on `/org/reunix/Test` and replies to `Echo`;
  `tests/sysv/dbus-client-probe.c` is a libdbus client that completes a
  round trip with `reply=echo:client`.
- Host run (`REUNIX_LOGIN_TIMEOUT=400 sh tests/sysv/run-w3-svr4-dbus-session.sh`):
  all PASS (`REUNIX_DBUS_ADDRESS_EXPORTED`, `REUNIX_DBUS_ADDRESS_TMP`,
  `REUNIX_DBUS_DAEMON_ALIVE`, `REUNIX_DBUS_SEND_DAEMON_OK`,
  `REUNIX_DBUS_SERVICE_OWNED_OK`, `REUNIX_DBUS_SEND_ECHO_OK`,
  `REUNIX_DBUS_SEND_OWNER_OK`, `REUNIX_DBUS_CLIENT_OK`, `W3_S4_RC=0`).

### GSettings keyfile backend and XSETTINGS bridge (2026-12-30)

- Root cause of the GSettings crash in the UnixWare 1.0 guest:
  - With `GSETTINGS_BACKEND` unset, GLib 2.74.7 selects its built-in
    `GKeyfileSettingsBackend` (no dconf GIO module is installed for S4).
    Constructing that backend calls `g_file_monitor()` on the settings file
    and directory.
  - GIO has no native local file-monitor backend on AT&T SVR4.2, so
    `g_file_monitor_file()` falls back to `GPollFileMonitor`, whose initial
    `g_file_query_info_async()` uses `g_task_run_in_thread()`. The GTask
    thread-pool dispatch segfaults on SVR4, taking down every process that
    creates a GSettings object with the default backend. The
    `GSETTINGS_BACKEND=memory` workaround avoided this only because the
    memory backend creates no file monitors.
  - `os/user/posix_shim.c` also implemented V7 directory creation via
    `mknod(S_IFDIR)` + directory hard links; SVR4 rejects directory hard
    links, so `mkdir()` returned `EINVAL` and `g_settings_set()` could never
    create `$XDG_CONFIG_HOME/glib-2.0/settings`.
- Fixes:
  - `tools/w3/patches/glib/0001-synchronous-poll-file-monitor.patch`
    (applied by `tools/w3/build-deps.sh` for the S4 sysroot only): the
    polling file monitor performs its file query synchronously instead of
    through a GTask worker thread. Upstream GLib stays pristine in the
    tarball; the patch is isolated and documented here.
  - `os/user/posix_shim.c`: SVR4 builds use the real `mkdir(2)`/`rmdir(2)`
    syscalls (`v7_mkdir`/`v7_rmdir`) instead of the V7 directory-link
    emulation.
  - `tools/sysv/mate/reunix-settings-bridge.c`: small C11 helper that reads
    `org.mate.interface` through GSettings and publishes `Net/ThemeName`,
    `Net/IconThemeName`, `Gtk/FontName`, `Gtk/ButtonImages` and
    `Gtk/MenuImages` as an XSETTINGS manager on `_XSETTINGS_S0`. The image
    session and guest test start it after Xorg, so GTK 3 applies the Menta
    theme and menta icon theme from real GSettings without `GTK_THEME` or
    `GSETTINGS_BACKEND` environment overrides.
  - `tools/sysv/mate/build-mate-image.sh`: removed the
    `GSETTINGS_BACKEND=memory` and `GTK_THEME=Menta` overrides and installed
    the settings bridge.
  - `tests/sysv/mate-appearance-probe.c` and
    `tests/sysv/run-w3-svr4-mate-appearance.sh`: verify the default backend is
    `GKeyfileSettingsBackend`, `g_settings_set_string()` creates and
    round-trips through the keyfile, and `GtkSettings`/`GtkIconTheme` receive
    `Menta`/`menta` through the XSETTINGS bridge.

Guest verification (2026-12-30):

```sh
sh tests/sysv/run-w3-svr4-mate-gsettings.sh
```

produced 19/19 PASS in the UnixWare 1.0 guest, including
`REUNIX_APPEARANCE_BACKEND env=(unset) type=GKeyfileSettingsBackend`,
`REUNIX_APPEARANCE_SET keyfile=/tmp/.config/glib-2.0/settings/keyfile exists=1 value=DejaVu Sans 11`,
`REUNIX_APPEARANCE_GTK_THEME theme=Menta icon-theme=menta`,
`REUNIX_APPEARANCE_GTK_ICON name=start-here loaded=1` and `W3_S4_RC=0`.
The pre-existing appearance test still reports its unrelated
`mate-session`/`marco`/`mate-panel` liveness markers as failed on the current
develop binaries (marco theme warnings and the separate session-bus blocker);
all GSettings/theme/icon markers in that test pass.

### mate-panel panel-shell registration fix (2026-12-31)

- Root cause: GLib's `GSocket` always puts client sockets in non-blocking
  mode, so `g_socket_connect()` calls `connect()` on a socket with the
  `posix_shim` `st->nonblock` flag set. The shim sent `V7_SOCKOP_NONBLOCK`
  ahead of `V7_SOCKOP_CONNECT`, but `os/user/svr4/s4_tli_sockets.c` had no
  case for that op and returned `-1`, leaving the stale `v7_errno=38`
  (`ENOSYS`) from an earlier unsupported realtime call. `g_bus_get_sync()`
  surfaced it as `Could not connect: Function not implemented`, so
  mate-panel could not register `org.mate.Panel`.
- Fix: `s4_tli_sockets.c` now handles `V7_SOCKOP_NONBLOCK`, records the
  non-blocking flag in the TLI socket state and returns success, so the
  subsequent TLI `T_CONN_REQ`/`T_CONN_CON` handshake proceeds.
- Guest verification (UnixWare 1.0, 320 MiB): Xorg up, session `dbus-daemon`
  up, real mate-panel 1.28.8 started with the default layout:
  `REUNIX_PANEL_ALIVE`, a GDBus `NameHasOwner("org.mate.Panel")` query
  returned `REUNIX_NAME_PROBE org.mate.Panel=1`, and the screen capture in
  `docs/screenshots/mate-panel.png` shows the bottom panel with the
  workspace-switcher applet and clock. The panel log no longer contains the
  `Cannot register the panel shell` warning; upstream `GModule` warnings
  (`g_module_symbol: module != NULL failed`) remain a separate issue.
### mate-panel default layout and menus (2026-12-31)

- `tools/sysv/mate/patches/mate-panel/0002-run-without-dconf-on-reunix.patch`
  (renumbered from `0003` after the panel-shell fix landed): with
  `REUNIX_MATE_NO_GDBUS`, `panel-layout.c` starts with an empty object /
  toplevel id list instead of calling `mate_dconf_list_subdirs()`,
  `panel_profile_find_new_id()` uses an in-process counter and
  `panel_profile_delete_dir()` returns early. The guest has no dconf daemon.
- `tools/sysv/mate/build-mate.sh`: passes
  `CPPFLAGS="$CPPFLAGS -DREUNIX_MATE_NO_GDBUS"` to the mate-panel configure.
- `tools/sysv/mate/build-mate-image.sh`: stages `/etc/xdg/menus/*.menu`,
  `/usr/share/desktop-directories/*.directory` and
  `/usr/share/mate-panel/layouts/default.layout` from mate-panel and
  mate-menus so the Applications / Places / System menu bar and the launcher
  icons can resolve their entries.

Verification after #649/#650 (2026-12-31, UnixWare 1.0 guest, 320 MiB):
with the new runtime, Xorg, `dbus-daemon`, `marco` and the rebuilt
mate-panel, the panel registers its shell (no `Cannot register the panel
shell` warning and no `GModule` symbol warnings), and its layout debug output
reports `layout_file=/usr/share/mate-panel/layouts/default.layout` and the
first group `Toplevel top`. It then stalls inside layout group application;
the screen capture still shows only the workspace switcher and clock, so the
menu-bar, launchers and window-list are not yet drawn.

### mate-panel deferred layout id-list writes (2026-12-31)

- `tools/sysv/mate/patches/mate-panel/0003-defer-layout-id-list-updates-on-reunix.patch`:
  under `REUNIX_MATE_NO_GDBUS`, `panel_layout_append_group_helper()` no
  longer calls `g_settings_set_strv()` inline while applying the layout.
  The ReUnix GSettings backends deliver `changed::toplevel-id-list` /
  `changed::object-id-list` synchronously, which re-entered
  `panel_profile_toplevel_id_list_notify()` mid-apply and spun forever.
  Pending id-list appends are coalesced and flushed from a single idle after
  every layout group has been applied.
- Guest evidence: with the patch the panel applies all `Object` groups of
  `default.layout` (menu-bar, files, terminal, editor, window-list,
  workspace-switcher, clock) without hanging; the subsequent applet/object
  materialization still does not draw the left-side objects in the current
  payload, so menu-bar rendering remains open.

### mate-settings-daemon liveness and XSETTINGS theme application (2026-12-31)

- Root cause of the `libnotify-WARNING **: Name taken or bus went away -
  shutting down` exit: `mate-settings-daemon` owns `org.mate.SettingsDaemon`
  through `g_bus_own_name()`, which treats a failed GDBus client connection
  exactly like a lost name. On the pre-#650 TLI shim, GLib's `GSocket` client
  connect marked the socket non-blocking and `connect()` issued
  `V7_SOCKOP_NONBLOCK`, which `os/user/svr4/s4_tli_sockets.c` rejected with
  `ENOSYS`. `g_bus_get()` therefore failed and `name_lost_handler()` quit the
  daemon before any D-Bus authentication happened (verified with
  `G_DBUS_DEBUG=all`, which showed only `Address: Returning ...` and no
  transport/auth lines). PR #650 added the missing `V7_SOCKOP_NONBLOCK` case;
  with that fix `mate-settings-daemon` authenticates (EXTERNAL is rejected
  because GLib reports unknown client credentials on S4, so GDBus falls back to
  DBUS_COOKIE_SHA1), acquires the name and stays alive.
- `mate-settings-daemon` plugins are GModule `.so` modules, but the S4 build
  is static-only and cannot build loadable plugins. The isolated patch
  `tools/sysv/mate/patches/mate-settings-daemon/0001-load-builtin-xsettings-plugin.patch`
  makes `mate-settings-module.c` call the compiled-in xsettings plugin when no
  `libxsettings.so` exists, and `build-mate.sh` links
  `plugins/xsettings/libxsettings.a` into the daemon. The xsettings plugin now
  owns `_XSETTINGS_S0` and publishes `Net/ThemeName=Menta` and
  `Net/IconThemeName=menta` from the GSettings keyfile defaults.
- Root cause of GDK's `Invalid XSETTINGS property (read off end)` warning: the
  ReUnix X11 server capped GET_PROPERTY replies at 512 bytes and the ReUnix
  Xlib `XGetWindowProperty()` only buffered 1 KiB, discarding larger replies.
  The full XSETTINGS blob is ~1.4 KiB (41 settings). The server now sends up to
  64 KiB and the client sizes its reply buffer to the request.
- Guest verification (UnixWare 1.0, 320 MiB):

  ```sh
  sh tests/sysv/run-w3-svr4-mate-msd.sh
  ```

  verifies `REUNIX_XSETTINGS_OWNER none` before the daemon starts,
  `REUNIX_MSD_ALIVE_10`, `REUNIX_MSD_NAME_OWNER true`,
  `REUNIX_MSD_ALIVE_AFTER_35S`, `REUNIX_XSETTINGS_THEME Menta`,
  `REUNIX_XSETTINGS_ICON menta`, `REUNIX_XSETTINGS_OK` and `W3_S4_RC=0`.


### S4 heap growth and mate-panel materialization (2026-12-31)

- Root cause of the mate-panel "failed to allocate 262144 bytes" GLib-ERROR
  (and `failed to allocate 16384 bytes` on the image boot): the S4
  `brk(2)` heap cannot grow past roughly 22 MB past `_end` on UnixWare
  1.0, so a large static GTK/GLib process runs out of heap regardless of how
  much RAM the guest has. The old allocator also scanned one global block
  list on every `malloc`/`free`, which turned GTK startup into a
  multi-minute stall.
- Fix: `os/user/svr4/s4_mmap.c` serves anonymous mappings from
  `/dev/zero` + `MAP_SHARED` via the native mmap(2) syscall; the old 4 MB
  static arena is gone. `os/user/v7_libc.c` falls back to that mapping
  when `brk` refuses to grow, and replaces the single-list allocator with
  a boundary-tagged first-fit allocator backed by size-class free lists and
  physical coalescing.
- `tools/w3/build-svr4-sysroot.sh` compiles `v7_libc.c` with
  `-DREUNIX_SVR4` into the S4 `libc.a`.
- Guest evidence: an allocation probe on a 512 MiB UnixWare 1.0 guest now
  allocates 32 MB in 64 KB blocks and the 256 KB block that used to fail;
  with the fixed allocator the panel reaches `gtk_main()`, flushes the
  deferred layout id lists, loads every object, and spends no time spinning
  inside `malloc`/`free`. The top-level panel window is mapped at
  800x33.
- Still open in the test payload: the in-process applet modules
  (`/usr/lib/mate-panel/*.so` + `/usr/share/mate-panel/applets`
  descriptors) are not staged, so the loaded applets never produce widgets
  and the panel only shows its background strip. Also the local
  `gtk-3.24.38/gtk/gen-gtk-gresources-xml.py` used for the S4 GTK build had
  been trimmed to the Adwaita CSS only, dropping `/org/gtk/libgtk/ui/*.ui`
  templates (every GtkDialog/GtkBox template failed with Gtk-CRITICAL);
  regenerating the resource bundle with the UI files included removed those
  warnings.

- `tools/w3/build-svr4-gtk.sh` now rewrites
  `gtk/gen-gtk-gresources-xml.py` before the meson configure step so the
  S4 GTK resource bundle keeps every `gtk/ui/*.ui` template plus the two
  Adwaita CSS files; the previous generator only emitted the CSS, which is
  why all libgtk widget templates were missing at runtime.

### Applets exist but are never allocated (2026-12-31, still open)

- Instrumented guest runs show the mate-panel toplevel is mapped at 800x33
  and every built-in applet (menu-bar, launcher files/terminal/editor) is
  created with `visible=1 mapped=1`, yet its allocation is still the
  allocation-less default `-1,-1 1x1`, so nothing is painted inside the
  panel. The nautilus-style module applets never reach applet registration
  because the S4 build is static-only (`--disable-shared`), so no
  `/usr/lib/mate-panel/lib*-applet.so` or `/usr/share/mate-panel/applets`
  descriptors can be produced from it.
- `panel_widget_size_allocate` runs exactly once, before any applet is
  added (`n=0`), and never again even though the toplevel keeps
  `alloc_needed=1` and `gtk_widget_queue_resize()` is called on it every
  10 s from a panel timer. GTK's resize queue is processed by
  `gtk_container_start_idle_sizer`, which waits on the GDK frame clock's
  `layout` phase; hooking that clock shows no `layout` phase ever fires
  even after `gdk_frame_clock_begin_updating()`.
- The same failure explains why a minimal GTK3 test program
  (GtkWindow + GtkButton + GtkLabel) prints `SHOWN` and ticks its main
  loop but leaves only the X root gradient on screen: GDK's toplevel
  update freeze/thaw (thawed on MapNotify, frozen on a pending configure
  request from the WM) is the next thing to inspect.

### Session autostart liveness, child display and guest memory ceiling (2026-12-31)

- Root cause of the `sysv-mate-session` gate failure at c974dd28: in a clean
  build the static `mate-session` grew past 12 MB once the GTK 3 chain embedded
  the full gresource bundle, so `split -b 6000000` produced three parts while
  the guest script concatenated only `s1` and `s2`. The truncated executable
  exited before writing `/tmp/session.log`. The guest script now concatenates
  every split chunk with a numeric glob for all six binaries.
- `build_schemas` now compiles mate-panel's `org.mate.panel.object` and
  `org.mate.panel.toplevel` schemas together with the GSettings enum ids
  generated by `glib-mkenums` from `panel-enums-gsettings.h`, so mate-panel no
  longer aborts with `Settings schema 'org.mate.panel.toplevel' is not
  installed`.
- Isolated patch
  `tools/sysv/mate/patches/mate-session-manager/0008-keep-session-display-on-reunix.patch`
  keeps an explicit `DISPLAY` from the environment instead of overwriting it
  with `gdk_display_get_name()` (`reunix:0` on the ReUnix X server), which
  caja and mate-settings-daemon could not open.
- The static MATE component links use `REUNIX_LD_GC=1` (`--gc-sections`) to
  stay well under the SVR4.2 per-process memory ceiling on top of the S4 heap
  fix above.
- The ReUnix X11 server's resource caps were sized for one or two clients
  (`X11_MAX_WINDOWS 40`, `X11_MAX_PIXMAPS 12`, `X11_MAX_GCS 24`,
  `X11_MAX_ATOMS 200`, `X11_MAX_CLIENTS 10`). With marco, mate-panel, caja,
  mate-settings-daemon and a GTK 3 client all connected, `CreateWindow`
  silently failed once the window table filled, so the GTK client hung in
  `gtk_widget_show_all` and marco lost its frames. The caps are now sized for
  a full session (128 windows, 48 pixmaps, 96 GCs, 64 properties, 512 atoms,
  16 clients).
- The session guest test stages caja's UI XML/CSS files, three icons and its
  desktop file, and caja's build now applies its documented patch series. In
  the guest the session runs as root with `DESKTOP_AUTOSTART_ID` set, so bare
  `caja` skips the desktop (root) and opens no default window (autostart) and
  exits at once; the autostart entry now runs
  `caja --no-desktop --browser ... /tmp/Desktop`, matching the focused caja
  test. The after-probe liveness check used `grep -q`, which UnixWare's grep
  does not accept, and reported a live marco as dead; it now redirects output
  instead.
- Guest verification: `sh tests/sysv/run-w3-svr4-mate-session.sh` (UnixWare
  1.0, 320 MiB) exits 0 with all markers PASS:
  `REUNIX_DBUS_STARTED`, `REUNIX_MATE_SESSION_STARTED`,
  `REUNIX_MATE_SESSION_ALIVE`, `REUNIX_AUTOSTART_OK_MARCO`,
  `REUNIX_AUTOSTART_OK_PANEL`, `REUNIX_AUTOSTART_OK_CAJA`,
  `REUNIX_AUTOSTART_OK_MSD`, `REUNIX_MARCO_ALIVE_AFTER_PROBE`,
  `REUNIX_MATE_SESSION_ALIVE_AFTER_PROBE`, `PROBE_FOUND`,
  `PROBE_REPARENTED`, `PROBE_VIEWABLE`, `PROBE_DECORATED`,
  `PROBE_TITLEBAR_PIXELS` (unique=29 bright=8522), `PROBE_MOVE`,
  `PROBE_RESIZE`, `PROBE_CLIENT_PIXELS` (bright=8522), `PROBE_ICONIFY`,
  `PROBE_RESTORE`, `PROBE_CLOSE`, `MARCO_PROBE_OK`, `SCREENDUMP`,
  `W3_S4_RC=0`.
### Frame clock layout stall: root cause and WM liveness (2026-12-31)

- The GDK frame-clock layout phase never firing is a downstream symptom of the
  external window manager dying. With a marco binary linked against the
  pre-#657 S4 libc, marco failed right after MapRequest with
  "failed to allocate 171859 bytes" and exited. The ReUnix X server never
  cleared x11_external_wm on the WM disconnect, so the panel's MapRequest was
  swallowed forever and GDK's toplevel update freeze (thawed by
  MapNotify/ConfigureNotify) stayed frozen: allocations remained 1x1 and no
  frame-clock layout phase ever ran.
- After rebuilding marco against the #657 fixed S4 libc (heap growth via
  v7_s4_anon_map), a minimal GTK3 window (GtkWindow 320x120 with a GtkButton and
  GtkLabel) and the 800x33 dock test map, allocate and paint under marco.
- ReUnix fix: x11_destroy_client_resources now clears the disconnecting
  client's masks, recomputes x11_external_wm, and maps windows that were waiting
  for a MapRequest (map_pending) itself when no WM remains. Verified in the
  guest by killing marco between two GTK clients: the second client (started
  after marco was killed) still maps and paints its menubar, button and label
  (shot-wmkill.png).
- Additional S4 libc fixes found while loading GTK applets: GLib's GSlice
  posix_memalign()/free() pair corrupted the heap because free() did not
  understand the aligned pointer; and the S4 user-thread default stack (64 KiB)
  was too small for GLib/GIO worker threads.
- Still open: mate-panel 1.28.8 loads and registers its menu-bar applet but
  segfaults inside gtk_fixed_put() while adding the first launcher applet; the
  process dies with SIGSEGV even with a SIGSEGV handler installed, so the fault
  occurs where the S4 kernel cannot deliver the handler. A minimal GtkFixed
  late-add probe (gwfix) succeeds, so this is specific to the mate-panel widget
  stack.

### S4 file-backed heap for the no-swap 64 MiB guest (2026-12-31)

- Root cause of `mate-panel` dying in `g_system_thread_new`/`pthread_create`
  (`Cannot allocate memory`) and of `marco` + `mate-panel` failing to coexist:
  the UnixWare 1.0 guest exposes a 64 MiB RAM ceiling with no configured swap
  area.  `brk(2)`, `/dev/zero` mappings and thread stacks share one small
  anonymous-memory budget, so once GTK 3, marco and a second static GTK
  workload add up, the next 64 KiB or 256 KiB `malloc` fails and GLib aborts.
  Thread-slot reclamation is not at fault: 200 detached + 200 joined threads
  complete with slot limit 32 and three live workers.
- Fix: `os/user/v7_libc.c` (`heap_grow`, `REUNIX_SVR4`) now serves every heap
  chunk from `v7_s4_heap_map()` in `os/user/svr4/s4_mmap.c`, which maps a
  temporary `/tmp/.reunix-anon.<pid>-<seq>` file with `MAP_SHARED` (sized and
  zero-filled before mapping) so the VM pages the heap to disk and leaves the
  anonymous budget for stacks.  The session wrapper removes stale backing
  files and stops the NFS/RPC base services to free headroom.
- Guest evidence (UnixWare 1.0 under LEMU QEMU, 384 MiB): the thread/heap
  probe reports `slots=32`, `detached=200`, `joined=200`, `alive=3 active=4`,
  `alias_check=ok`, `64k_blocks=480 allocated=31457280` and
  `REUNIX_S4_THREAD_STRESS_OK` (with `ulimit -v unlimited`); mate-panel and
  marco both stay alive past 68 s with `ulimit -v 700000` as set by the
  session script, and marco decorates the panel window and a client window.

### Icon-theme fallback icons for caja (2026-12-31)

- GTK 3's `gtkiconhelper.c:ensure_surface_for_gicon()` aborts the process when
  its built-in fallback icon `image-missing` cannot be found in the active
  icon theme or in `hicolor`; caja hit that assertion as a mate-session
  autostart child and exited immediately.
- `tools/sysv/mate/build-appearance.sh` now copies the MATE
  `image-missing.png` and `image-loading.png` into the `menta` and `hicolor`
  themes at 16/22/24/32/48 px, and `tests/sysv/run-w3-svr4-mate-session.sh`
  stages the same pair into `hicolor/48x48/status`.
- `tools/sysv/mate/build-mate-image.sh` now refers to the staged icon theme by
  its real lowercase name (`mate`) in the Adwaita fallback copy, the GTK
  settings `gtk-icon-theme-name`, and the desktop-shell raw icon source.
- The session test waits for the autostart children before taking its `ps`
  snapshot (and checks the session at least 40 s after start) and logs
  gtk3app output, so a caja that starts after marco/panel is still in the
  snapshot. With the S4 file-backed heap the session is green at 320 MiB.

### Verification snapshot at develop 150f2841 (2026-12-31)

Fresh guest verification of the MATE stack on `develop` at `150f2841`. The S4
sysroot (libc with the #663 file-backed heap), the X11 server, the GTK 3 chain
and the MATE components were rebuilt from this commit; each suite booted its
own UnixWare 1.0 (AT&T SVR4.2) QEMU guest.

| Suite / command | Result (2026-12-31, develop 150f2841) | Screenshot |
| --- | --- | --- |
| `sh tests/sysv/run-w3-svr4-mate-gsettings.sh` | **19/19 PASS** — default backend `GKeyfileSettingsBackend`, keyfile round-trip, `GtkSettings` theme `Menta` and icon theme `menta` through the XSETTINGS bridge, `W3_S4_RC=0` | — |
| `sh tests/sysv/run-w3-svr4-mate-appearance.sh` | **24 PASS / 1 FAIL** — theme, icon, schema, dconf and GSettings checks, the settings bridge, probes, mate-session and marco all pass; `REUNIX_PANEL_ALIVE` fails because the session-autostarted mate-panel already owns `org.mate.Panel` when the test launches its own copy (`Cannot register the panel shell: there is already one running`) | `docs/screenshots/mate-appearance.png` |
| `sh tests/sysv/run-w3-svr4-dbus-session.sh` (suite `sysv-dbus-session`) | **9/9 PASS** — real `dbus-daemon` on `unix:path=/tmp/reunix-bus` over the TLI shim, `ListNames`, `NameHasOwner`, method-call echo, libdbus client/service round trip | — |
| `sh tests/sysv/run-w3-svr4-mate-msd.sh` (suite `sysv-mate-msd`) | **8/8 PASS** — msd owns `org.mate.SettingsDaemon`, alive after 35 s, XSETTINGS `Net/ThemeName=Menta` and `Net/IconThemeName=menta` | — |
| `sh tests/sysv/run-w3-svr4-marco.sh` (suite `sysv-marco-wm`) | **19/19 PASS** — marco decorates, moves, resizes, iconifies, restores and closes a GTK 3 client; titlebar and client pixels verified | `docs/screenshots/marco-wm.png` |
| `sh tests/sysv/run-w3-svr4-mate-hybrid.sh` (suite `sysv-mate-hybrid`) | **12/12 PASS** — MATE session alive, HYBRID provenance labels for UNote/UDrive/UCalculator/UTerminal/UFiles/UEditor, UFiles window shows original AT&T System V `/usr/bin/ls` output | `docs/screenshots/mate-hybrid.png` |
| `sh tests/sysv/run-w3-svr4-mate-uapps.sh` (suite `sysv-mate-uapps`) | **32/32 PASS** — desktop entry, label, start and registry checks for the U* wrappers | — |
| `sh tests/sysv/run-w3-svr4-thread-stress.sh` (suite `sysv-thread-stress`) | **8/8 PASS** — `REUNIX_S4_THREAD_STRESS_OK`: 32 slots, 200 detached + 200 joined threads, 30 MiB heap, alias check | — |
| `sh tests/sysv/run-w3-svr4-caja.sh` | **3 PASS / 2 FAIL** — both screenshots captured, but `REUNIX_CAJA_ALIVE` and `REUNIX_CAJA_ALIVE_AFTER_FOLDER` fail: caja aborts on `Icon 'image-missing' not present in theme Adwaita` (same result when re-run at `de574487` after the #667 fallback-icon staging) | `docs/screenshots/caja-desktop.png`, `docs/screenshots/caja-folder.png` |
| `sh tests/sysv/run-w3-svr4-mate-session.sh` (suite `sysv-mate-session`) | **11 PASS / 13 FAIL** (same result on two runs at `150f2841` and once at `de574487`) — dbus and mate-session start and stay alive, and the screenshot shows the landed session (marco-decorated GTK 3 client + bottom mate-panel); marco, mate-panel and caja are not yet running at the autostart check and the late-autostarted marco fails the decoration geometry/titlebar probe checks | `docs/screenshots/mate-session.png`, `docs/screenshots/mate-panel.png` |

Open items after this snapshot:

- **`sysv-mate-session` timing/liveness:** the session manager starts the
  `INITIALIZATION` phase (mate-settings-daemon) but reaches the
  `WINDOW_MANAGER`/`PANEL` phases only after the test's 34 s snapshot, so the
  autostart markers fail; the marco probe then runs against a WM that has just
  started and fails the decoration checks.
- **caja:** the 1.28.1 file manager aborts while looking up the
  `image-missing` icon in the Adwaita theme, so the folder window never draws.
- **appearance test panel marker:** the test launches its own mate-panel while
  mate-session has already autostarted one, so the second instance cannot
  register the panel shell.
- **Not built yet:** `mate-control-center` (needs `libmarco-private` staged),
  `pluma` (needs `gtksourceview-4`/`libpeas`) and `mate-terminal` (needs
  `vte-2.91`).

Re-check after the #667/#668 merges (`de574487`, 2026-12-31): the S4 sysroot,
X11 server, appearance assets, and MATE binaries were rebuilt from that head
and `run-w3-svr4-mate-session.sh` and `run-w3-svr4-caja.sh` were re-run. Both
results are unchanged (11 PASS / 13 FAIL and 3 PASS / 2 FAIL). In the session
log `mate-settings-daemon` reports `Unable to register client: Timeout was
reached`, so `mate-session` never leaves the `INITIALIZATION` phase and marco,
mate-panel and caja are not autostarted before the probe; the caja test still
hits `Icon 'image-missing' not present in theme Adwaita` with the new
fallback-icon staging. The refreshed `docs/screenshots/mate-session.png`
(1280x800) and the panel strip `docs/screenshots/mate-panel.png` come from
this `de574487` run.

### Session polish: logout, notifications, deterministic autostart (2026-12-31)

- `tools/sysv/mate/patches/mate-session-manager/0009-reunix-logout-option.patch`:
  `mate-session --logout` reads the running session pid from
  `/tmp/reunix-session.pid` (overridable via `REUNIX_SESSION_PIDFILE`) and
  sends SIGTERM.  The running session handles SIGTERM as a forced logout and
  exits; this works without the `org.gnome.SessionManager` D-Bus object that
  the S4 build skips (`REUNIX_MATE_NO_GDBUS`).
- `tools/sysv/mate/build-mate-image.sh`: the image now stages
  `mate-session` (with the logout option), `mate-settings-daemon` and
  `dbus-send` in the payload.  The wrapper waits for the session bus
  (`ListNames`), records the session pid, and after the session exits kills
  the remaining components and Xorg, removes the pid files and records
  `REUNIX_SESSION_ENDED`.
- Deterministic autostart: a single Initialization entry,
  `/usr/local/mate/bin/reunix-session-components`, starts
  settings daemon -> panel -> caja -> marco one at a time; each step waits
  for the previous component (D-Bus name ownership for the settings daemon
  and panel, process liveness for caja and marco) and records
  `REUNIX_AUTOSTART_START` / `REUNIX_AUTOSTART_READY` in
  `/work/reunix-session-order.log`.  The separate `mate-panel.desktop`
  application entry was dropped so mate-session's required-component lookup
  cannot start a second panel in parallel with the ordered sequence.
- The image now carries the current GSettings schema bundle (including
  `org.mate.caja.preferences`) and the current S4 X server build; without
  those caja aborted on its missing schema and marco died on an X protocol
  error.
- Notification liveness: `tests/sysv/mate-notify-probe.c` calls
  `notify_init` and attempts a libnotify notification in the guest.  The guest
  has no notification daemon; the probe reports its outcome while the session
  components (settings daemon owning `org.mate.SettingsDaemon`, panel, caja,
  marco, session manager, dbus, Xorg) remain alive.
- Verification: `sh tests/sysv/run-w3-svr4-mate-session-polish.sh` boots the
  ReUnix MATE 1.0 image in UnixWare 1.0 and checks the ordered autostart log,
  component liveness past 65 s, notification survival, and a clean
  `mate-session --logout` teardown.  Raw markers from the passing run:
  `REUNIX_AUTOSTART_ORDER_OK`, `REUNIX_ALIVE_60S` for dbus-daemon,
  mate-session, mate-settings-daemon, mate-panel, caja, marco and Xorg,
  `REUNIX_NAME_MSD boolean true`, `REUNIX_NOTIFY_SURVIVED`,
  `REUNIX_LOGOUT_OUT: mate-session: logout requested for pid 278`,
  `REUNIX_LOGOUT_ENDED`, `REUNIX_LOGOUT_CLEAN`, `W3_S4_RC=0`.

### mate-panel applets render and the panel stays alive (2026-12-31)

- Root cause of the mate-panel startup abort/dies after the heap fixes: the
  S4 GTK resource bundle was generated by a trimmed
  `gtk/gen-gtk-gresources-xml.py` that omitted the built-in GTK icons
  (`icons/16x16..48x48/{actions,status,categories}/*.png` and the gesture
  aliases). GTK's icon fallback then aborted with
  `ensure_surface_for_gicon: assertion failed: Icon 'image-missing' not
  present in theme Adwaita`. `tools/w3/build-svr4-gtk.sh` now regenerates the
  full resource list and passes `--manual-register` for
  `gtkresources` because GTK 3.24.38's `gtkprivate.c` calls
  `_gtk_register_resource()` itself.
- The S4 build is static-only (`--disable-shared`), so the in-process applet
  modules (`libwnck-applet.so`, `libclock-applet.so`) could not be loaded with
  `g_module_open` and the panel logged "Failed to load applet". New isolated
  patch `tools/sysv/mate/patches/mate-panel/0004-link-builtin-applets-statically.patch`
  adds a `REUNIX_MATE_STATIC_APPLETS` path in the applet manager that calls
  the built-in factory symbols and `mate_panel_applet_get_applet_widget()`.
  `build_mate_panel()` in `tools/sysv/mate/build-mate.sh` now builds the
  applet libraries first, renames each factory symbol with
  `llvm-objcopy --redefine-sym`, links them with the libwnck resource object
  into `mate-panel`, and stages the `.mate-panel-applet` metadata under
  `$PREFIX/usr/share/mate-panel/applets` (also copied into the image by
  `tools/sysv/mate/build-mate-image.sh`).
- `os/user/libx11_trueunix.c` now implements `XGetTextProperty()` (used by
  libwnck's window-title fallback).
- The startup crash seen in `v7_thread_trampoline -> v7_thread_tls_cleanup ->
  g_slice` disappears when mate-panel is linked against the current S4
  sysroot (`libc.a` with the #662 aligned-allocation and 2 MiB thread-stack
  fixes).
- `build_schemas()` now also compiles the
  `00-reunix-mate-appearance.gschema.override` defaults into
  `gschemas.compiled`, and the mate-panel guest test payload carries the
  generated dconf profile and appearance overrides.
- Guest evidence (UnixWare 1.0, 512 MiB):
  `sh tests/sysv/run-w3-svr4-mate-panel.sh` exits 0 with
  `REUNIX_XORG_READY`, `REUNIX_PANEL_ALIVE`, `REUNIX_PANEL_ALIVE_LATE`,
  `REUNIX_PANEL_APPLETS_OK`, `REUNIX_GTK3_CLIENT_ALIVE`,
  `REUNIX_PANEL_CPU 0:02`, `SCREENDUMP-mate-panel.png` and
  `W3_S4_RC=0`; `docs/screenshots/mate-panel.png` captures the bottom panel
  with the workspace switcher, window list and clock. A clean-panel guest
  run with the full layout payload (`docs/screenshots/mate-panel-full.png`)
  shows the Applications/Places/System menu-bar, the three launcher icons and
  the clock, with the panel alive after 25 s at `0:02` CPU.

### Panel module applets: window-list, workspace switcher, clock (2027-01-01)

- The applets reach the static panel through
  `tools/sysv/mate/patches/mate-panel/0004-link-builtin-applets-statically.patch`
  (D-Bus applet manager activates the linked factories
  `reunix_wncklet_shlib_factory` / `reunix_clock_shlib_factory` in-process) and
  the objcopy symbol rename plus explicit `LIBS` link in
  `tools/sysv/mate/build-mate.sh`.
- `os/user/x11_wm.c`: the built-in bottom-panel click interceptor now only runs
  when no external window manager is active, so real panel clicks reach marco.
- `os/user/posix_shim.c`: `localtime()` reads SVR4 TZif zone files under
  `/usr/lib/locale/TZ` for both the `TZ=:US/Eastern` colon form and a bare zone
  name, and still parses POSIX `TZ=EST5EDT` strings.
- Test: `tests/sysv/run-w3-svr4-mate-applets.sh` stages the static panel, two
  GTK 3 client windows (`tests/sysv/mate-win-probe.c`), the X server, a session
  bus, marco and the XSETTINGS bridge into the UnixWare 1.0 guest;
  `tests/sysv/w3-s4-mate-applets.py` boots the LEMU QEMU guest and injects PS/2
  pointer clicks through the QEMU monitor on guest stage markers;
  `tests/sysv/mate-applets-probe.c` reads the EWMH root-window state
  (`_NET_NUMBER_OF_DESKTOPS`, `_NET_CURRENT_DESKTOP`, `_NET_ACTIVE_WINDOW`,
  `_NET_CLIENT_LIST`, `WM_STATE`, `_NET_WM_STATE_HIDDEN`) and writes the raw
  `REUNIX_STATE*` markers the script checks.
- Guest evidence (UnixWare 1.0 under LEMU QEMU, 512 MiB):
  - `REUNIX_PANEL_ALIVE` and `REUNIX_PANEL_ALIVE_LATE` — mate-panel alive past
    60 s with the window-list, workspace-switcher and clock applets linked in.
  - `REUNIX_STATE desktops=4` — the workspace switcher registers four
    workspaces; clicking its second cell sets `current=1`.
  - Window list: the panel's task buttons appear for the client windows
    (`REUNIX_STATE_CLIENT name=ReUnix Alpha Window`, `ReUnix Beta Window`; in a
    good run the panel showed one "ReUnix ... Window" button per window), and
    clicking a button sets `active=1` for `ReUnix Alpha Window`
    (`_NET_ACTIVE_WINDOW=0x10400001`). The committed screendumps
    (`docs/screenshots/mate-applets-start.png`, `mate-applets-late.png`) are
    from the last guest run: they show the panel with the menu bar and the
    clock at guest local time (06:26 EST) next to the `ReUnix Beta Window`
    client.
  - Clock: clicking the clock opens the 344x209 `Calendar` window
    (`REUNIX_STATE_CLIENT id=0x10600119 name=Calendar wmstate=1 active=1`);
    with `TZ=EST5EDT` the clock and `date` both report guest local time
    (05:xx EST).
- Still open in this environment: the guest desktop is timing sensitive — on
  some boots the panel's applet widgets do not paint after start; the
  workspace-switcher pager cells and the clock's calendar popup open but paint
  black; and the second click on an active window-list button (iconify) only
  registers in some runs.

### Full MATE session stability soak (2027-01-01)

`tests/sysv/run-w3-svr4-mate-soak.sh` is the 11-minute stability soak for the
complete MATE session in a private UnixWare 1.0 guest (320 MiB).  It stages
the same binaries, autostart entries, icons and fonts as
`run-w3-svr4-mate-session.sh`, then samples every 30 s for 660 s:
`ps -el` PID and SZ (4 KiB pages) for `dbus-daemon`, `mate-session`, `marco`,
`mate-panel`, `caja` and `mate-settings-daemon`, plus the line count of every
component log at the start and at the end.  The guest also reports each
staged binary's byte size so the host can reject a truncated TFTP upload
before the soak starts.  After the soak the test launches the GTK 3 client,
runs `marco-wm-probe` and captures `docs/screenshots/mate-soak.png`.

Verified run on `develop` at `b74c361f` (S4 sysroot, X11 server, GTK 3 chain
and the MATE components including the `0009-reunix-logout-option.patch`
session manager rebuilt from that head; note the guest clock runs slow under
parallel QEMU load, so the 11-minute soak took ~26 host minutes):

- 22 samples over 630 s; all six PIDs were identical in every sample and at
  the end: `dbus-dae 440`, `mate-ses 444`, `marco 447`, `mate-pan 448`,
  `caja 449`, `mate-set 446`.  No component died or restarted during the
  soak.
- Memory (kernel SZ in 4 KiB pages, from the guest `ps -el`):
  `dbus-dae` 210 flat; `mate-ses` 2348 flat; `marco` 3165 -> 3364
  (+199 pages at startup, then flat); `mate-pan` 3527 flat; `caja`
  4328 -> 5272 (+944 pages at startup, then flat); `mate-set` 2310 flat.
- Log lines over the 630 s: session 263 -> 263, dbus 0 -> 0, marco 2 -> 3,
  panel 4 -> 4, caja 14 -> 140, msd 7 -> 7, xorg 4 -> 4.  Caja keeps
  emitting GTK widget criticals at a low rate; none of the logs flooded.
- Final interaction probe (`gtk3app` + `marco-wm-probe`): the probe found
  the client window (`0x10800001`) and marco was still alive, but on this
  build the window was not reparented/mapped into a marco frame
  (`MARCO_PROBE_FAIL REPARENTED parent=0x81 root=0x81`,
  `MARCO_PROBE_FAIL VIEWABLE client_map=0 frame_map=2`), so the pixel,
  move, resize, iconify and restore checks failed even though the component
  liveness and the screenshot capture passed.  The earlier 150f2841 run of
  the same soak (old X11 server, 800x600) passed the full probe, so this is
  an open interaction regression to investigate with the X11 1280x800 and
  input changes.
- Two earlier runs of the soak on a heavily loaded host (load average
  90-110) lost one autostart child at startup to a transient exec failure
  (`<defunct>` pid, no component log created) while the other four stayed
  healthy for the whole soak; the binary-size check ruled out TFTP
  truncation in the later run.
### Hybrid U applications launched from the MATE session (2026-12-31)

- `tools/sysv/mate/apps/mate-apps.c`: the GTK 3 window sets its theme icon
  (`gtk_window_set_icon_name`), takes an optional first positional argument as
  the initial path/file field, and auto-runs the first original-tool operation
  after 500 ms so a desktop launch shows the `ed`/`df`/`bc`/`ls` output at once.
  It also prints `REUNIX_MATE_HYBRID_THEME`, `REUNIX_MATE_HYBRID_ICON_THEME` and
  `REUNIX_MATE_HYBRID_ICON=<name> FOUND|MISSING` for the guest acceptance test.
- `UTerminal` now opens a plain-C GTK terminal window in the MATE session: it
  forks the guest's `/bin/sh` with pipes for stdin/stdout/stderr, renders its
  output in a monospace `GtkTextView`, and maps PS/2 keycodes to US characters
  itself (the ReUnix X server does not answer XGetKeyboardMapping, so GDK
  delivers identity keyvals). The CLI `--cli open` fallback to
  mate-terminal/xterm keeps its historical behaviour.
- The icon theme names resolve in the session: `settings.ini` and the
  XSETTINGS bridge publish the installed lowercase `mate`/`menta` theme
  directories, so the desktop entries' `Icon=` names and the wrapper window
  icons are found instead of falling back to Adwaita.
- Guest acceptance: `sh tests/sysv/run-w3-svr4-mate-uapps-desktop.sh` boots the
  UnixWare 1.0 base image, runs the `reunix-settings-bridge` XSETTINGS manager,
  starts each app from its `/usr/share/applications/<Name>.desktop` Exec line,
  and checks `REUNIX_UAPP_DESKTOP_OK` (Menta theme, menta icon theme, icon
  FOUND, window painted), `REUNIX_UAPP_OUTPUT_OK` (original AT&T tool output in
  the window), screendumps, and `REUNIX_UTERMINAL_KEYBOARD_OK` after QEMU
  `sendkey` types `touch /tmp/k` into the running `/bin/sh`.

### Normal boot: bounded autostart, real MATE panel, dock frame fix (2027-01-01)

- Root cause of the stalled normal boot: the session autostart helper
  `/usr/local/mate/bin/reunix-session-components` waited for
  `org.mate.SettingsDaemon` / `org.mate.Panel` with a foreground `dbus-send |
  grep` that had no timeout, and each wait could last 25 s; two waits could
  exceed mate-session's 30 s phase timeout before `marco` started. The helper
  now runs each name probe in the background through a completion-marked temp
  file, caps it at 2 s, caps every component wait at 8 s, logs
  `REUNIX_AUTOSTART_TIMEOUT <name>` / `REUNIX_AUTOSTART_DIED <name>` and always
  continues so `marco` starts even when a name never appears. The desktop
  wrapper's session-bus readiness probe uses the same non-blocking pattern.
- Root cause of the X server's built-in bottom panel covering mate-panel on a
  normal boot: `os/user/x11_draw.c` rendered its own panel whenever no external
  WM was connected, so the panel was painted over mate-panel until marco
  started. The server now skips the built-in panel while a mapped client
  window declares `_NET_WM_WINDOW_TYPE_DOCK`, records whether it drew the
  panel, and `os/user/x11_wm.c` routes bottom-strip clicks to
  `x11_panel_click` only when that server panel is actually shown.
- Root cause of the decorated panel and its disappearance on click:
  mate-panel maps before marco starts and `os/user/x11_wm.c` framed every
  top-level window in the built-in WM at CreateWindow time, so the dock was
  reparented into a titled server frame with a close button (a click in that
  region destroyed the panel). `x11_wm_note_window_type` now drops the server
  frame when `_NET_WM_WINDOW_TYPE` names `_NET_WM_WINDOW_TYPE_DOCK` (or when
  the dock maps), leaving an undecorated root child for marco.
- `tools/sysv/mate/build-mate-image.sh` also synchronises the payload TFTP
  transfer on a post-tftp marker instead of an early shell prompt.
- The autostart helper also logs `REUNIX_AUTOSTART_EXIT <name> <status> <try>`
  and restarts a component up to three times so a transient component crash
  does not leave the desktop without a panel, window manager or file manager.
- Verification: `sh tests/sysv/run-w3-svr4-mate-normal-boot.sh` boots a private
  copy of the ReUnix MATE image headless, waits for
  `REUNIX_AUTOSTART_ORDER_END`, checks the session processes and captures a
  screendump. The headless run at 2027-01-01 09:33 printed
  `REUNIX_AUTOSTART_ORDER_END`, `REUNIX_ORDER_ENDED`,
  `REUNIX_ALIVE dbus-daemon`, `REUNIX_ALIVE mate-session`,
  `REUNIX_ALIVE mate-settings-daemon`, `REUNIX_ALIVE marco`,
  `REUNIX_ALIVE caja`, `REUNIX_SCREEN 1280x800`,
  `REUNIX_SERVER_PANEL_MAX_ROW 0` and `REUNIX_SERVER_PANEL_ABSENT`;
  `docs/screenshots/mate-normal-boot.png` is its screendump: the MATE
  Applications/Places/System panel with the three launchers at the bottom and
  the marco-decorated caja window above it, and no built-in server panel.
- Known break in that run: `mate-panel` exited after start (the order log
  recorded `REUNIX_AUTOSTART_EXIT` and the ps snapshot printed
  `REUNIX_DIED mate-panel`, `REUNIX_NORMAL_BOOT_FAIL`). Later runs died the
  other way round (`REUNIX_AUTOSTART_EXIT marco 133 1`, `REUNIX_DIED marco`,
  with panel, caja, msd and mate-session alive). The same kind of component
  exit (SIGSEGV/FATAL) also happens with the pre-change X server, so it is a
  separate stability defect in the GTK stack, not part of the panel/frame or
  autostart changes; the suite passes only when no component is down at the
  post-settle `ps` snapshot.

### Complete MATE look: Menta themes, icons, applets, control center (2027-01-01)

- Appearance set: `tools/sysv/mate/build-appearance.sh` now stages the full
  upstream Menta GTK 3 + marco theme (mate-themes 3.22.26, metacity-1 assets
  rasterized), the MATE icon theme pruned to 16/22/24/32/48/64 px with a
  regenerated `index.theme`, the real `Float-into-MATE.png` desktop
  background from mate-backgrounds, and `gtk-theme=Menta`, `icon-theme=menta`
  in the compiled schema overrides and the keyfile defaults, so Applications
  menu entries carry their icons.
- Panel layout: `tools/sysv/mate/keyfile/00-reunix-mate-appearance.keyfile` and
  `/usr/share/mate-panel/layouts/default.layout` ship the MATE default
  two-panel arrangement: top panel with the Applications/Places/System menu
  bar, three launchers, notification area, trash and system-monitor
  placeholder and the clock; bottom panel with show desktop, window list and
  workspace switcher.
- New plain C pieces: `tools/sysv/mate/reunix-notification-daemon.c` (a GDBus
  `org.freedesktop.Notifications` server, autostarted by the session) and
  `tools/sysv/mate/reunix-monitor-applet.c` (system monitor / battery
  placeholder).  Upstream notification-area, trash, wncklet and clock applets
  are linked statically into mate-panel
  (`patches/mate-panel/0005-add-builtin-notification-trash-monitor-applets.patch`).
- Control center: `build-mate.sh control-center` builds mate-control-center
  1.28.2 with the theme/appearance capplets (a meson build against the marco
  private library, `patches/mate-control-center/0001-optional-capplets-on-reunix.patch`
  makes the gtop/udisks2/polkit/Xcursor optional) and stages
  `mate-control-center`, `mate-appearance-properties` and
  `mate-keybinding-properties` plus their desktop entries, menu and schemas.
- Session start: the desktop wrapper launches `reunix-session-components`
  right after mate-session instead of relying on a mate-session
  Initialization autostart entry (the autostart entry exited with status 1 on
  some boots).
- Guest disk budget: the UnixWare 1.0 base disk is 486 MiB.  The payload is
  installed as two sequential TFTP tarballs (part A: `usr/local`, `usr/bin`;
  part B: `etc`, `usr/share`); a build that filled the disk truncated the
  wrapper script at 1024 bytes even though tar returned 0, so the installer
  now fails on `could only write`, and the legacy `reunix-desktop-shell`
  binary (12.8 MB) is no longer staged.  Final payload: 201,703,424 bytes
  uncompressed, 90,665,222 bytes gzipped (part A 83,349,237, part B 7,315,985),
  92 TFTP chunks.
- Verification: `sh tests/sysv/run-w3-svr4-mate-complete.sh` boots a private
  copy of the image headless and polls until both panel strips are painted
  (the MATE panel maps only after its initial applet load, which takes up to
  two minutes in the guest).  The run on 2027-01-01 printed
  `REUNIX_AUTOSTART_ORDER_END`, `REUNIX_ORDER_ENDED`, `REUNIX_ALIVE
  dbus-daemon`, `REUNIX_ALIVE mate-session`, `REUNIX_ALIVE
  mate-settings-daemon`, `REUNIX_ALIVE marco`, `REUNIX_ALIVE mate-panel`,
  `REUNIX_ALIVE caja`, `REUNIX_ALIVE notification-daemon`,
  `REUNIX_PANEL_READY 1`, `REUNIX_SCREEN 1280x800`,
  `REUNIX_WALLPAPER_BLUE_PCT 99`, `REUNIX_COMPLETE_WALLPAPER`,
  `REUNIX_PANEL_TOP_ROW 1134`, `REUNIX_PANEL_BOTTOM_ROW 1256`,
  `REUNIX_COMPLETE_TWO_PANELS`, `REUNIX_PANEL_TOP_ITEM_PIXELS 2857`,
  `REUNIX_PANEL_BOTTOM_ITEM_PIXELS 479`, `REUNIX_COMPLETE_APPLETS`,
  `REUNIX_COMPLETE_NOTIFICATION_DAEMON`; `docs/screenshots/mate-complete-desktop.png`
  is the screendump (1280x800): Menta theme and the real Float-into-MATE
  wallpaper, top panel with the Applications/Places/System menu bar, three
  launcher icons and the clock, bottom panel with the show desktop button and
  the workspace switcher.
- Not achieved in that run: the Applications menu did not open on a synthetic
  click from the QEMU monitor (`REUNIX_MENU_CHANGED_PIXELS 0`,
  `REUNIX_COMPLETE_MENU_CLOSED`), the `caja --no-desktop` window did not
  appear (`REUNIX_WINDOW_CHANGED_PIXELS 8`), the notification daemon did not
  answer `GetServerInformation` that boot (`REUNIX_COMPLETE_NOTIFY_NO_ANSWER`)
  and the notification area, trash and monitor applets load (their warnings
  appear in `/work/mate-panel.log`) but draw nothing visible in the guest:
  the notification area has no tray icons, the trash applet needs a gvfs
  `trash://` backend the GLib build does not have, and the monitor applet's
  right-stick slot is covered by the clock.  `mate-complete-menu.png` and
  `mate-complete-window.png` therefore hold the same desktop frame.

### GTK session components dying: S4 heap starvation on the payload disk (2027-01-01)

- Symptom: `mate-panel` died with SIGSEGV (139), `marco` with SIGTRAP (133) /
  SIGABRT (134) shortly after the session came up, and a GTK 3 client inside a
  live session failed with `GSlice: failed to allocate 248 bytes (alignment:
  256): Cannot allocate memory` even with `ulimit -v unlimited`.
- Root cause: the S4 heap (`os/user/v7_libc.c` `heap_grow` -> `v7_s4_heap_map`,
  64 KiB `/tmp/.reunix-anon.*` MAP_SHARED chunks) is served from the same
  453 MiB SVR4 root filesystem that carries the payload.  With the payload
  installed, the session had ~60 MiB of free space left: when the heap could
  not grow, `malloc()` returned NULL, GLib turned that into a fatal allocation
  error and the component aborted (or segfaulted on the NULL it got back).
- Reproduction in the guest (UnixWare 1.0, LEMU QEMU): filling the root
  filesystem down to ~60 MiB free with `/big` and booting the session records
  `REUNIX_AUTOSTART_EXIT marco 134 1`, restarts exit 1 and
  `REUNIX_AUTOSTART_GAVEUP marco`.  With ~160 MiB free the same image keeps
  `dbus-daemon`, `mate-session`, `mate-settings-daemon`, `mate-panel`, `caja`
  and `marco` alive past 60 s on consecutive normal boots with no
  `REUNIX_AUTOSTART_EXIT`/`REUNIX_AUTOSTART_DIED` marker.
- Fix (`tools/sysv/mate/build-mate-image.sh`): strip every staged payload
  binary with `llvm-strip` (193 MiB payload -> 156 MiB, `mate-panel` 11.5 MB
  -> 9.3 MB) and stage `/usr/share/icons/Adwaita` as a symlink to the MATE
  theme instead of copying 33 MiB on every boot.  The guest then boots the
  full payload with ~100 MiB free, which is the headroom the file-backed heap
  needs.
- Diagnostics kept from the hunt: `os/user/svr4/s4_crash.c` installs fatal
  signal handlers (SIGILL/SIGTRAP/SIGFPE/SIGBUS/SIGSEGV) via `v7_signal` that
  switch to a 16 KiB emergency stack and print `REUNIX_CRASH sig= esp= ebp=`
  plus a frame chain and stack dump to stderr; `heap_grow` prints
  `REUNIX_OOM heap_grow failed` when the heap cannot grow.

### MATE boot reliability: marco abort diagnostics and theme (2027-01-02)

- The SIGABRT crash frames that were missing in the normal-boot logs were a
  gap in `os/user/svr4/s4_crash.c`: it installed handlers for
  SIGILL/SIGTRAP/SIGFPE/SIGBUS/SIGSEGV but not SIGABRT (signal 6), which is
  what a GLib/GSlice abort raises.  Signal 6 is now reported too, and the
  session autostart keeps each attempt's log as `/work/<component>.try<N>.log`
  so a failed first attempt is not overwritten by its restart.
- The full upstream Menta `metacity-theme-1.xml` cannot be loaded by marco in
  the S4 guest: marco 1.28.2's GMarkup element stream receives only the first
  40 `draw_ops` elements (the parser position stops at line 282 of the file)
  and validation then fails with `No frame style set for window type
  "normal"`, so marco exits with status 1.  The payload stages the reviewed
  minimal theme (`tests/kernel/theme-1.xml`) as the Menta metacity-1 theme.
- Verified (UnixWare 1.0, headless LEMU QEMU): three consecutive normal boots
  keep dbus-daemon, mate-session, mate-settings-daemon, mate-panel, caja and
  marco alive past 60 s with no `REUNIX_AUTOSTART_EXIT`, `REUNIX_CRASH` or
  `REUNIX_OOM` markers.  A forced `kill -9` of marco gives
  `REUNIX_AUTOSTART_EXIT marco 137 1` and the restarted marco takes the
  WM_S0 selection and root SubstructureRedirect without the "already has a
  window manager" warning.

### Retina display: 2560x1600 MATE mode (2027-01-02)

The guest renders the owner's 2560x1600 Retina panel natively.  The image
ships `/etc/reunix/vbe.conf` = `2560x1600` and the session wrapper exports
`REUNIX_VBE_MODE=2560x1600`; the Bochs VBE presenter checks the VGA memory
size (index `0x0a`) and read-back after enabling, then falls back to
1920x1080 if the mode is rejected.

Launch the image with QEMU's std VGA and 64 MiB (or 128 MiB) of video
memory, `-device VGA,vgamem_mb=64` (`-vga std` with
`-global VGA.vgamem_mb=64` also works; note `-vga std,vgamem_mb=64` is not
valid QEMU syntax), so the 16 MiB 32bpp framebuffer fits and the banked VBE
window covers the full frame.  Example with `-device VGA,vgamem_mb=64`:

```sh
qemu-system-i386 -m 384 -device VGA,vgamem_mb=64 -display cocoa,full-screen=on \
  -drive file=reunix-sysv-mate-1.0.img,if=none,id=hd0,format=qcow2 \
  -device ide-hd,drive=hd0,bus=ide.0,unit=0,cyls=987,heads=16,secs=63,bios-chs-trans=none,cmd-during-drq=on \
  -boot order=c,menu=off
```

With too little VGA memory (tested with `vgamem_mb=8`) the presenter prints
`REUNIX_S4_VBE mode 2560x1600 rejected, falling back` and the guest stays at
1920x1080.

Verified headless in the UnixWare 1.0 guest with `-vga std,vgamem_mb=64`:
`REUNIX_S4_VBE ready 2560x1600`, `REUNIX_XORG_READY 2560x1600x32`, a
2560x1600 screendump with the wallpaper and bottom panel spanning the full
width, and `x11-input-probe --query` showing a 1:1 pointer delta after QEMU
monitor `mouse_move`.

### Default single bottom panel layout (2027-01-02)

- The shipped default panel profile is the known-good single bottom panel
  proven in #670/#674: the menu-bar applet (Applications / Places / System),
  the UFiles, UTerminal and UEditor launchers and the clock.  The
  notification-area, trash, monitor and window-list applets are left out of
  the default until the applet-load stall is fixed.
- Root cause of the layout being ignored: `mate-panel` reads its
  `toplevel-id-list` / `object-id-list` and the per-toplevel/object keys from
  the GSettings keyfile defaults (`/etc/glib-2.0/settings/defaults`), which
  still seeded the two-panel profile with all applets; the
  `/usr/share/mate-panel/layouts/default.layout` file is only used when that
  profile is empty.  The profile was split out of
  `tools/sysv/mate/keyfile/00-reunix-mate-appearance.keyfile` into
  `panel-single-profile.keyfile` and `panel-two-panel-profile.keyfile`.
  `build-mate-image.sh` stages both complete defaults files under
  `/etc/reunix/mate-panel-single.defaults` and
  `/etc/reunix/mate-panel-two-panel.defaults`, installs the selected one as
  `/etc/glib-2.0/settings/defaults`, and the session wrapper selects the
  profile from `/etc/reunix/panel-layout` before starting the components.
  Build-time default: `REUNIX_MATE_PANEL_LAYOUT=single`; write `two-panel` to
  `/etc/reunix/panel-layout` to get the top/bottom two-panel layout back.
- `tests/sysv/run-w3-svr4-mate-panel-single.sh` (suite
  `sysv-mate-panel-single`) boots the image headless, waits for the bottom
  panel widgets, captures `docs/screenshots/mate-single-desktop.png`, clicks
  the Applications entry with the in-guest X11 click probe
  (`tests/sysv/mate-panel-click-probe.c`) and captures
  `docs/screenshots/mate-single-menu.png`.
