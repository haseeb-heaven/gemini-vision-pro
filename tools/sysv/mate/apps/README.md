# ReUnix MATE hybrid applications — ORIGINAL / MODERN / HYBRID labels

Plain-C MATE-session applications with provenance labels. Every launcher entry
and window states one of the three layers:

| Label | Meaning | Entries |
|---|---|---|
| **ORIGINAL** | An AT&T UNIX System V tool shipped with the UnixWare 1.0 guest. | `ORIGINAL-ed`, `ORIGINAL-vi`, `ORIGINAL-sh`, `ORIGINAL-dc` |
| **MODERN** | An upstream MATE desktop component (GTK 3 / C, third-party). | `MODERN-mate-terminal`, `MODERN-pluma`, `MODERN-caja`, `MODERN-mate-calc` |
| **HYBRID** | A ReUnix C front-end driving the original AT&T UNIX System V tool. | `UNote`, `UDrive`, `UCalculator`, `UTerminal`, `UFiles`, `UEditor` |

## Naming (owner, 2026-12-30)

U + CamelCase with the app name's first letter capitalised:
**UNote** (not Unote), **UDrive**, **UCalculator**, **UTerminal**, **UFiles**,
**UEditor**. The exact casing is used for the wrapper binaries, the `.desktop`
filenames, the menu labels and the acceptance-test markers.

## Hybrid wrappers

| Binary | Original AT&T System V tool driven | Notes |
|---|---|---|
| `UNote` | `/usr/bin/ed` | Appends/lists/clears notes through `ed` over a pipe |
| `UDrive` | `/usr/bin/df`, `/usr/bin/du` | Filesystem list and `du -s` usage |
| `UCalculator` | `/usr/bin/bc`, `/usr/bin/dc` | Expression evaluated by the original calculator |
| `UTerminal` | `/bin/sh` | GTK terminal window driving the guest's original `/bin/sh` (CLI `--cli open` still falls back to mate-terminal/xterm) |
| `UFiles` | `/usr/bin/ls`, `cp`, `mv`, `mkdir`, `rm`, `/usr/sbin/tar`, `compress` | Every operation runs the original binary |
| `UEditor` | `/usr/bin/ed` | Open (`1,$p`) and save (change/append + `w`) through `ed` |

All six are built from one plain-C source, `mate-apps.c`, compiled once per
application with `-DMATE_APP_<NAME>`. The GTK 3 window is optional
(`-DREUNIX_HAVE_GTK`); without it the binary still supports `--label`,
`--about`, `--tools` and the headless `--cli <op>` operations used by the
acceptance test.

The GTK window sets its theme icon (`gtk_window_set_icon_name`), accepts an
optional first positional argument as the initial path/file field, and
auto-runs its first original-tool operation on open so a desktop launch shows
the ed/df/bc/ls output immediately. `UTerminal` opens a plain-C GTK terminal
window (pipes to `/bin/sh`, US keycode mapping in the application) so the
guest's own AT&T shell takes keyboard input without relying on the external
`xterm` X transport.

### Build

```sh
sh tools/sysv/mate/build-mate-apps.sh
```

Outputs `build-x86/svr4/<Name>` and stages the labelled `.desktop` files under
`build-x86/svr4/applications/`. `tools/sysv/mate/build-mate-image.sh` copies
both into the MATE image payload and points the default panel layout at
`UFiles.desktop`, `UTerminal.desktop` and `UEditor.desktop`.

### Acceptance test

Host test (in CTest as `mate-apps-hybrid`):

```sh
sh tests/svr4/test_mate_apps.sh
```

It checks the exact casing of the binaries, `.desktop` entries, menu labels and
`REUNIX_MATE_APP_*` markers, and drives every `--cli` operation against stub
original tools under `REUNIX_TOOL_ROOT`.

Guest test (UnixWare 1.0, boots the base image and launches every app from its
`.desktop` Exec line under the MATE session XSETTINGS bridge):

```sh
sh tests/sysv/run-w3-svr4-mate-uapps-desktop.sh
```

It asserts the Menta GTK theme + menta icon theme, the window icon lookup,
screendumps of every app window, the original-tool output in each window, and
`REUNIX_UTERMINAL_KEYBOARD_OK` after QEMU sends keys to the `/bin/sh` running
inside UTerminal.
