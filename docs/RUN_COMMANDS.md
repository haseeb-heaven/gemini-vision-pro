# ReUnix — one-line run commands

Copy-paste one-liners to download and boot each live ReUnix release image. Every
command below was tested on macOS arm64 (2026-12-26): the System V launcher
boots the UnixWare 1.0 desktop image. All four live releases (`v0.2.1-v10`, `v0.1.2-sysv-desktop`,
`v0.1.1-kde112` and `v0.1.0-sysv-uw`) had their asset and release URLs
re-verified HTTP 200 on 2026-12-27. Run
the System V commands from the repository root.

| Release | Asset | `qemu-img info` format | QEMU needed |
|---|---|---|---|
| `v0.2.1-v10` (ReUnix Original) | `reunix-v10-0.2.1-x86.img` | `raw` | stock `qemu-system-i386` |
| `v0.1.2-sysv-desktop` (ReUnix Desktop 1.0 Preview) | `reunix-sysv-desktop-1.0.img` | `qcow2` (486 MiB virtual) | Tenox LEMU QEMU fork |
| `v0.1.1-kde112` | `reunix-sysv-kde112.img` | `qcow2` (486 MiB virtual) | Tenox LEMU QEMU fork |
| `v0.1.0-sysv-uw` (UnixWare 1.0 base) | `reunix-sysv-unixware10-base.img` | `qcow2` (486 MiB virtual) | Tenox LEMU QEMU fork |

Each `.iso` on these releases is an ISO-9660 **archive carrier** (same `.img`
plus a launcher, README and checksum), not a bootable El Torito disc — see
[Mounting an `.iso` carrier](#mounting-an-iso-carrier) below.

The standalone Research Unix V7 release `v0.1.0-v7` is no longer published on
GitHub; ReUnix Original `v0.2.1-v10` is the live image for the V7/V10 lineage,
and the V7 image can still be built locally with `docs/BUILDING.md`.

## 1. ReUnix Original — Research Unix V10 + UDE desktop — `v0.2.1-v10`

Runs under stock QEMU (`qemu-system-i386`). The release image is **raw**, so the
command declares `format=raw`. Download and boot in one line:

```sh
curl -L -o reunix-v10.img https://github.com/haseeb-heaven/ReUnix/releases/download/v0.2.1-v10/reunix-v10-0.2.1-x86.img && qemu-system-i386 -drive file=reunix-v10.img,format=raw,if=ide -m 64 -vga std -boot c
```

The release `/.profile` launches `/usr/bin/ude` on `/dev/console`, so the image
boots straight into the UDE desktop sign-in overlay; if UDE exits it falls back
to the V7 getty login. Assets: `reunix-v10-0.2.1-x86.img`,
`reunix-v10-0.2.1-x86.iso` and `SHA256SUMS`; verify with
`shasum -a 256 -c SHA256SUMS`. Close the QEMU window to stop the VM.

## 2. System V (UnixWare 1.0) images — Tenox LEMU QEMU fork

The three System V images need the Tenox LEMU QEMU fork (`wd8003` NIC and the
UnixWare 1.0 IDE `cmd-during-drq` fix); stock QEMU cannot boot them. The kit is
Tenox's portable UnixWare 1.0 bundle, linked from
<https://virtuallyfun.com/2026/12/03/unixware-1-0-on-qemu-w-apps/> and hosted at
`https://files.42718.net/mirror/tenox/os/unixware/virt/unixware10x86-lemu.tar.lz`
(74 MB, SHA-256
`8ea39ed5fea30f0d9e3669fd9da95947c952114cbddf95813330ff721f2d6aab`; LEMU source
<https://github.com/tenox7/lemu>). Provenance and hashes are also recorded in
[tools/sysv/README.md](../tools/sysv/README.md) and
[docs/SYSV_KDE_TRACK.md](SYSV_KDE_TRACK.md).

**Step 1 — fetch, verify and unpack the LEMU kit (one line, macOS/bsdtar):**

```sh
mkdir -p ~/.capy/work/sysv/unixware10 && curl -LsS -o /tmp/unixware10x86-lemu.tar.lz https://files.42718.net/mirror/tenox/os/unixware/virt/unixware10x86-lemu.tar.lz && echo "8ea39ed5fea30f0d9e3669fd9da95947c952114cbddf95813330ff721f2d6aab  /tmp/unixware10x86-lemu.tar.lz" | shasum -a 256 -c - && bsdtar -xf /tmp/unixware10x86-lemu.tar.lz -C ~/.capy/work/sysv/unixware10 && rm /tmp/unixware10x86-lemu.tar.lz
```

**Step 2 — place the release `.img` as `unixware10.qcow2` (pick one line):**

ReUnix Desktop 1.0 Preview (`v0.1.2-sysv-desktop`):

```sh
curl -L -o ~/.capy/work/sysv/unixware10/unixware10x86-lemu/unixware10.qcow2 https://github.com/haseeb-heaven/ReUnix/releases/download/v0.1.2-sysv-desktop/reunix-sysv-desktop-1.0.img
```

KDE 1.1.2 (`v0.1.1-kde112`):

```sh
curl -L -o ~/.capy/work/sysv/unixware10/unixware10x86-lemu/unixware10.qcow2 https://github.com/haseeb-heaven/ReUnix/releases/download/v0.1.1-kde112/reunix-sysv-kde112.img
```

UnixWare 1.0 base (`v0.1.0-sysv-uw`):

```sh
curl -L -o ~/.capy/work/sysv/unixware10/unixware10x86-lemu/unixware10.qcow2 https://github.com/haseeb-heaven/ReUnix/releases/download/v0.1.0-sysv-uw/reunix-sysv-unixware10-base.img
```

**Step 3 — boot with the repo launcher (one line, run from the repository root):**

```sh
REUNIX_UNIXWARE_DIR=$HOME/.capy/work/sysv/unixware10/unixware10x86-lemu UNIXWARE_RAM=128 UNIXWARE_MON_PORT=4465 UNIXWARE_TELNET_PORT=25333 tools/sysv/run-unixware10.sh -display cocoa,zoom-to-fit=on
```

`tools/sysv/run-unixware10.sh` picks the LEMU `qemu-system-i386` for the host
from `$REUNIX_UNIXWARE_DIR/bin/` (`bin/macos-arm64/` on Apple Silicon,
`bin/linux-x86_64/` and `bin/linux-aarch64/` elsewhere), boots
`$REUNIX_UNIXWARE_DIR/unixware10.qcow2`, and forwards guest telnet to
`127.0.0.1:25333`. Keep the unpacked LEMU kit directory and the release `.img`
together: the binary lives in the kit, the image is swapped in as
`unixware10.qcow2`. Useful overrides:
`UNIXWARE_RAM` (MB, default 32; use 128 for the desktop images),
`UNIXWARE_MON_PORT` (QEMU monitor, telnet; default 4445),
`UNIXWARE_TELNET_PORT` (guest login; default 25023), `LEMU_QEMU` (override
binary path), `REUNIX_SYSV_WORKDIR` (scratch root, default `~/.capy/work/sysv`).
Add `-display none` to run headless.

The guest text console is reachable with:

```sh
telnet 127.0.0.1 25333   # user/user, then su - with root/root
```

- **ReUnix Desktop 1.0 Preview** (`v0.1.2-sysv-desktop`) boots straight into
  the ReUnix Desktop 1.0 Preview session on X `:0`; no login dialog. The image
  adds the full C11 app suite (Terminal, Calculator, Clock & Calendar, System
  Monitor, Image Viewer, Archive Manager, Disk Usage, Settings, Package
  Manager, Menu Editor, Screenshot, Document Viewer), 4 workspaces, Alt+Tab
  cycling and a visible pointer cursor.
- **KDE 1.1.2** (`v0.1.1-kde112`) boots straight into the KDE 1.1.2 session
  (`kwm`, `kpanel`, `kfm`, `krootwm`, `kvt`, `kedit`, `kcalc`) with the
  ORIGINAL / MODERN / HYBRID launchers and the ORIGINAL Lock Screen (`xlock`)
  and Log Out (`xdm` login) entries.
- **UnixWare 1.0 base** (`v0.1.0-sysv-uw`) boots to the stock Univel graphical
  login (`root` / `root` or `user` / `user`); over telnet answer `n` to
  "Display Desktop", then `su -` with `root` / `root`.

Close the QEMU window (or `pkill -f qemu-system-i386`) to stop the VM.

## Mounting an `.iso` carrier

The `.iso` assets are ISO-9660 archive carriers, not bootable CDs. On macOS,
mount one and copy the image out in a single line (the mount label depends on
the release — `REUNIX_DESKTOP` for ReUnix Desktop 1.0, `REUNIX_SYSV_KDE112` for
KDE 1.1.2, `REUNIX_SYSV_BASE` for the UnixWare 1.0 base; check the path after
`hdiutil attach`):

```sh
hdiutil attach -nobrowse -readonly ~/Downloads/reunix-sysv-desktop-1.0.iso && ls /Volumes/REUNIX_DESKTOP && cp /Volumes/REUNIX_DESKTOP/reunix-sysv-desktop-1.0.img ~/.capy/work/sysv/unixware10/unixware10x86-lemu/unixware10.qcow2 && hdiutil detach /Volumes/REUNIX_DESKTOP
```

Then boot with Step 3 above. Each mounted carrier holds the `.img`, a
`run-<image>.sh` launcher, `README.TXT` and `SHA256SUMS`. To mount without
copying, just run `hdiutil attach -nobrowse ~/Downloads/<release>.iso` and open
the mounted volume in Finder.
