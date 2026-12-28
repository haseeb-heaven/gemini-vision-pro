# ReUnix automated QEMU end-to-end validation (Workstream 7)

One command boots each shipped ReUnix OS image headless in QEMU and asserts real
desktop behaviour:

```sh
tests/e2e/run-all.sh
```

The three runners are self-contained bash wrappers that build and execute a
small C11 host driver (`src/e2e_common.c` + one scenario per image). They never
touch another thread's QEMU instance: every run copies the release image into a
private work directory, uses private QEMU monitor unix sockets, and (for the
System V images) private telnet ports `25871` / `25872`.

## Images under test

By default the runners verify the SHA-256 of the shipped GitHub release assets
before boot. To validate images freshly built from the current branch instead,
pass their paths via the `REUNIX_E2E_*_IMAGE` overrides and set
`REUNIX_E2E_REQUIRE_RELEASE_SHA=0`; each runner then prints the actual image
SHA-256 it booted.

Image build commands for the current branch:

- ReUnix Original (Research Unix V10 + UDE):
  `REUNIX_MATERIALS=<kit> tools/build-reunix-image.sh` →
  `build-x86/reunix-v10-0.2.2-x86.img`.
- System V KDE 1.1.2 and ReUnix Desktop 1.0 Preview: apply
  `tools/sysv/stage8-kde-session.sh` / `tools/sysv/hybrid-guest-build.sh` and
  `tools/sysv/stage9-guest-build.sh` on top of the built UnixWare 1.0 toolchain
  guest, then copy the qcow2 into `REUNIX_E2E_KDE112_IMAGE` /
  `REUNIX_E2E_SVR4_DESKTOP_IMAGE`.

| Runner | Release | Image asset | SHA-256 |
| --- | --- | --- | --- |
| `run-e2e-v10.sh` | `v0.2.2-v10` (ReUnix Research Unix V10 + UDE) | `reunix-v10-0.2.2-x86.img` | `9198e5e7…a62b` |
| `run-e2e-sysv-desktop.sh` | `v0.1.3-sysv-desktop` (ReUnix Desktop 1.0 Preview) | `reunix-sysv-desktop-1.0.img` | `f9abf99c…3e72` |
| `run-e2e-kde.sh` | `v0.1.2-kde112` (KDE 1.1.2 on AT&T SVR4.2) | `reunix-sysv-kde112.img` | `dddb5ae1…eb1a` |

Defaults expect the images in `$REUNIX_E2E_IMAGE_DIR` (default
`~/.capy/work/reun57/images`). Override per image with
`REUNIX_E2E_V10_IMAGE`, `REUNIX_E2E_SVR4_DESKTOP_IMAGE`,
`REUNIX_E2E_KDE112_IMAGE`. The images are available from
`https://github.com/haseeb-heaven/ReUnix/releases`.

Requirements on the host:

- `qemu-system-i386` for the V10 image (stock QEMU).
- The Tenox LEMU QEMU fork for the two System V R4.2 images (`wd8003` NIC and
  IDE `cmd-during-drq` support). Default path:
  `$HOME/.capy/work/sysv/unixware10/unixware10x86-lemu/bin/macos-arm64/qemu-system-i386`;
  override with `REUNIX_E2E_LEMU_QEMU` or `REUNIX_UNIXWARE_KIT`.
- A C11 host compiler (`cc`) and `cmake` (to build the `v7fs_tool` used to
  patch a temporary copy of the V10 image so its console runs on the 8250
  serial port for scripted login).
- `python3` is **not** required.

## What is asserted

### ReUnix Research Unix V10 (`run-e2e-v10.sh`)

Boot → getty login → UDE desktop:

- kernel boot to `ReUnix login:`; root/root console login
- network connectivity (`ifconfig`, `ping 10.0.2.2`, ne2k NIC)
- package installation (`upkg install` + `upkg verify`)
- UDE framebuffer startup (`REUNIX_UDE_READY`), account sign-in
- mouse cursor visible and moving
- Applications panel/menu, window-manager minimize/restore
- app suite launch through dock/menu: Terminal, Files, Editor, Calculator,
  System Monitor
- Editor create + Ctrl+S save (`/tmp/notes.txt`), Terminal command execution
  (`/tmp/e2e-term.txt`), clipboard copy in Editor + paste in Terminal
  (`/tmp/e2e-clip.txt`)
- workspace switching 1 → 2 → 1
- lock screen: wrong password stays locked, correct password restores session
- settings change (Paper Light theme) and persistence across logout/login
- app crash recovery (killed terminal shell, new terminal works)
- sustained operation (repeated pointer/UI interaction, desktop responsive)
- logout returns to the V7-family console shell prompt

### ReUnix Desktop 1.0 Preview (`run-e2e-sysv-desktop.sh`)

AT&T System V R4.2 (UnixWare 1.0) with LEMU QEMU:

- boots straight to the ReUnix Desktop 1.0 session (no login)
- `uname` reports AT&T UNIX_SV 4.2; X :0 and `reunix-desktop` processes running
- Applications menu opens from the panel
- Files, Text Editor and System Info launch from the menu (framebuffer deltas +
  evidence screenshots)
- Editor save: typed text + Ctrl+S appears in `/work/reunix/notes.txt`
- processes and `uname` checked over the guest telnet console

### KDE 1.1.2 (`run-e2e-kde.sh`)

AT&T System V R4.2 (UnixWare 1.0) with LEMU QEMU:

- boots straight into the graphical KDE 1.1.2 session (kwm + kpanel + kfm)
- verifies kwm, kpanel, kfm, kvt, kedit, kcalc are running
- hybrid C11 `reunix-ed` and `reunix-fm` launch on `DISPLAY=:0` and change the
  KDE framebuffer
- ORIGINAL-labelled Lock Screen (`xlock`) and Log Out (`xdm`) desktop entries
  exist, with `/usr/X/bin/xlock` and `/usr/bin/reunix-logout.sh` hooks

## Output

`tests/e2e/run-all.sh` writes:

- `docs/evidence/e2e/report.md` — pass/fail matrix with every check
- `docs/evidence/e2e/report.json` — machine-readable results
- `docs/evidence/e2e/<os>.checks.tsv` — per-runner checks
- `docs/evidence/e2e/<os>-e2e.log` — console/boot log
- `docs/evidence/e2e/<os>-qemu.log` — QEMU stderr/stdout log
- `docs/evidence/e2e/<os>-*.png` — QEMU screendumps of each checked state

Exit codes from `run-all.sh`: `0` all three images PASS, `1` any FAIL,
`2` images BLOCKED (missing image/QEMU/tool).

`tests/e2e/run-all.sh --report-only` regenerates `report.md`/`report.json` from
the existing `*.checks.tsv` files without booting the VMs again.

## Latest run (2026-12-28)

The System V runners verified the SHA-256 of the published release images and
booted those exact downloaded files. The V10 runner booted a fresh image built
from `develop` `7a9f07b5` with `tools/build-reunix-image.sh` (the release V10
asset predates the authenticated greeter from #574).

| Image | Result | Checks |
| --- | --- | --- |
| ReUnix Research Unix V10 + UDE (fresh `develop` image) | PASS | 29/29 |
| ReUnix Desktop 1.0 Preview (release `reunix-sysv-desktop-1.0.img`) | PASS | 8/8 |
| KDE 1.1.2 (release `reunix-sysv-kde112.img`) | PASS | 15/15 |

See `docs/evidence/e2e/report.md` for the per-check record and
`docs/evidence/releases/2026-12-28.md` for the per-artifact evidence.

Individual runners can also be executed directly; exit codes are the same
(`2` = BLOCKED, missing out-of-tree media).

## Notes and known limitations

- The V10 image is run from a temporary copy with `/.profile` pointed at
  `/etc/getty console < /dev/sr0 > /dev/sr0 2>&1` (the same method used by
  `tests/boot` / `tests/auth` scripts) so the serial console can log in and
  later read back files. The shipped release image itself is untouched.
- The System V images are overlaid in a per-run copy; the base qcow2 is never
  modified.
- Checks that fail remain failures in the report and are tracked as defects,
  not skipped.
