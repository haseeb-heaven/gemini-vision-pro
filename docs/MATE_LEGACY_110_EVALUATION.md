# MATE 1.10 (1.8–1.10 era) on AT&T SVR4.2 — evaluation

Status: **evaluated, partial runtime success**. The legacy MATE 1.10 desktop
stack cross-builds cleanly against the ReUnix GTK 3 chain for AT&T SVR4.2
(UnixWare 1.0), and after the session-bus TLI fix from PR #635 the 1.10
session manager starts its autostart apps in the guest. The full session
(marco window manager and caja desktop) did not come up inside the guest test
window; the measurement is recorded below.

## Why an older MATE

The MATE 1.28 stack on the System V track stalls because its session, panel
and settings daemon talk to the session bus through GDBus
(`g_bus_get_sync`). The 1.8–1.10 series predates the GDBus migration:
mate-session-manager, mate-panel and mate-settings-daemon use dbus-glib
(libdbus-1) instead. The question was whether dropping to that era removes
the GDBus dependency and lets the desktop run in the UnixWare 1.0 guest.

Short answer: **the GDBus dependency is reduced but the same blocker applies.**
mate-panel 1.10 still calls `g_bus_get_sync` once (`panel-shell.c`,
`panel_shell_register`), and — the important part — libdbus (dbus-glib's
transport) hits exactly the same session-bus connect failure as GDBus,
because the failure is in the guest's AF_UNIX/TLI socket shim
(`os/user/svr4/s4_tli_sockets.c`), not in the D-Bus client library.

## What is built

`tools/sysv/mate/build-mate-legacy.sh` cross-builds the 1.10 series from
pinned upstream release-tag archives (`tools/sysv/mate/sources-legacy.sha256`)
into `build-x86/mate-legacy-s4` and stages the runnable binaries in
`build-x86/svr4/`:

| component | version | output |
| --- | --- | --- |
| mate-common | 1.10.0 | aclocal macros, mate-autogen shim |
| libxklavier | 5.4 | `libxklavier.a` |
| libunique | 3.0.2 | `libunique-3.0.a` (bacon backend, GDBus disabled) |
| libmateweather | 1.10.0 | `libmateweather.a` |
| libmatekbd | 1.10.1 | `libmatekbd.a`, `libmatekbdui.a` |
| mate-desktop | 1.10.2 | `libmate-desktop-2.a` |
| mate-menus | 1.10.1 | `libmate-menu.a` |
| marco | 1.10.3 | `build-x86/svr4/mate-legacy-marco`, `mate-legacy-theme.xml` |
| mate-session-manager | 1.10.3 | `build-x86/svr4/mate-legacy-session` |
| mate-panel | 1.10.1 | `build-x86/svr4/mate-legacy-panel` |
| mate-settings-daemon | 1.10.3 | `build-x86/svr4/mate-legacy-settings-daemon` |
| caja | 1.10.4 | `build-x86/svr4/mate-legacy-caja` |
| GSettings schemas | — | `build-x86/svr4/mate-legacy-gschemas.compiled` |

mate-control-center 1.10.2 is pinned and downloaded but not built.

Compile, link and install of every component succeed. The only build-time
interventions are the isolated patch series in
`tools/sysv/mate/patches-legacy/` plus two no-op compat shims
(`legacy-compat/`: libcanberra and librsvg) staged into the overlay prefix.

### Build patches (`tools/sysv/mate/patches-legacy`)

- `libunique`: `have_gdbus=no` so the build uses the bacon backend only, and
  the gtk-doc reference Makefile is buildable without gtk-doc.
- `libmatekbd`: rename a static `g_strv_equal` that collides with GLib 2.84.
- `mate-menus`: `_SC_SYMLOOP_MAX` fallback (`MAXSYMLINKS 40`) — the SVR4
  `unistd.h` has no `_SC_SYMLOOP_MAX`.
- `mate-desktop`, `libmateweather`, `caja`: gtk-doc `EXTRA_DIST` fixes;
  caja `configure.ac` makes its `AC_TRY_RUN` `strftime` probe cross-safe.
- `mate-panel`: drop `<sys/timeb.h>` from the clock applet, guard the XInput2
  paths in `panel-force-quit.c` (the ReUnix Xlib has no XI2), and let the
  panel keep running when the panel-shell D-Bus name cannot be acquired.
- `mate-session-manager`: `acquire_name()` logs and returns FALSE instead of
  `gsm_util_init_error()` when the session bus is unreachable.
- `mate-settings-daemon`: `main()` continues when `dbus_g_bus_get()` fails
  and only registers the session-over handler when a bus exists, plus a
  `MappingBusy` fallback for the XI header stub.

### Runtime patches (effect)

- `mate-session` `acquire_name()` was made non-fatal before PR #635 existed.
- `mate-panel` `main()` was made to continue without the shell D-Bus name.
- `mate-settings-daemon` `main()` was made to continue without a bus.

With those three, the pre-#635 guest run produced the panel once but the
session manager exited on its first NULL D-Bus connection.

## Guest results

Test: `tests/sysv/run-w3-svr4-mate-legacy.sh` boots a private UnixWare 1.0
QEMU guest, starts the ReUnix X server and the real `dbus-daemon`, launches
`mate-session` 1.10 with the four autostart entries (`marco`, `mate-panel`,
`caja`, `mate-settings-daemon`), polls for the four processes (up to 200 s)
and captures `docs/screenshots/mate-legacy.png`.

### Against `develop` at 174f915c (before PR #635 / #637)

- `PASS REUNIX_DBUS_STARTED`
- `PASS REUNIX_MATE_LEGACY_SESSION_STARTED`
- `FAIL REUNIX_LEGACY_SESSION_ALIVE` — mate-session 1.10 exits right after
  `acquire_name()` on the NULL session bus connection
- `FAIL` for all four components, `PASS SCREENDUMP` (empty root window)

Every bus client — GDBus in the 1.28 stack, libdbus in this 1.10 stack —
fails with `Failed to connect to socket /tmp/reunix-bus: Address already in
use`. That fault is the TLI socket inode/stat bug fixed by PR #635
(`feature/mate-dbus-tli-socket`), not a property of GDBus.

### With PR #635 (TLI socket) and PR #637 (sigprocmask) merged

After merging both branches locally, rebuilding the SVR4 sysroot
(`sh tools/w3/build-svr4-sysroot.sh`) and relinking the binaries:

- `PASS REUNIX_DBUS_STARTED`
- `PASS REUNIX_MATE_LEGACY_SESSION_STARTED`
- `PASS REUNIX_LEGACY_SESSION_ALIVE`
- `PASS REUNIX_AUTOSTART_OK_MSD` (mate-settings-daemon is started by
  mate-session's INITIALIZATION phase)
- `PASS SCREENDUMP-mate-legacy` — the screenshot shows the 1.10 mate-panel
  with its workspace switcher and clock on the X root window
- `FAIL REUNIX_ALIVE_PANEL`, `FAIL REUNIX_ALIVE_MARCO`, `FAIL REUNIX_ALIVE_CAJA`,
  `FAIL REUNIX_AUTOSTART_OK_MARCO`, `FAIL REUNIX_AUTOSTART_OK_PANEL`,
  `FAIL REUNIX_AUTOSTART_OK_CAJA` — the session stays in the INITIALIZATION
  phase far longer than the 30 s `GSM_MANAGER_PHASE_TIMEOUT`; the panel
  appears at the very end of the poll and marco/caja are not reached inside
  the 240 s guest test window.

Guest log observations: `mate-settings-daemon` starts, loads no plugins
(static build — the `g_module_symbol` assertion in the log), and blocks 26 s
in libnotify registration before continuing. `mate-session` logs no phase
advance past INITIALIZATION during the test window.

The `sysv-mate-legacy` suite is therefore **not** registered in
`tests/suites.manifest` yet; the test script is kept as the reproducible
measurement.

## Reproduce

```sh
sh tools/sysv/mate/build-mate-legacy.sh all
sh tests/sysv/run-w3-svr4-mate-legacy.sh
```

The script downloads the pinned tarballs into
`~/.capy/work/reunix-mate/sources-legacy` if absent, verifies every SHA-256
and applies the patches. It requires the MATE dependency overlay
(`tools/sysv/mate/build-mate-deps.sh`) and the GTK 3 chain
(`tools/sysv/mate/build-mate.sh overlay`) in `build-x86/mate-s4`.

## Conclusion

- MATE 1.10 builds against the ReUnix GTK 3 chain with a small, isolated
  patch series and two no-op shims.
- Dropping from 1.28 to 1.10 does **not** remove the session-bus blocker:
  libdbus fails in exactly the same TLI socket path as GDBus, and mate-panel
  1.10 keeps one `g_bus_get_sync` call anyway. PR #635 is the fix that
  matters.
- With #635 and #637 the 1.10 session manager starts msd and mate-panel, but
  the session phase advance is too slow / stalls in INITIALIZATION, so marco
  and caja do not come up in the guest test window.
