# True Unix Inventory & MATE Hybrid Desktop Audit

> **Historical audit — superseded (issue #578, 2026-12-27).** Written for the
> `feat/mate-att-unix` branch era. Current capability status and per-claim
> evidence are in [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) and
> [CAPABILITY_EVIDENCE.md](CAPABILITY_EVIDENCE.md).

## 1. Existing Functionality

### Kernel & Runtime (IA-32 Research UNIX + ReUnix Drivers)
- **Kernel** (`os/kernel/`): Bell Labs Research UNIX V7/x86 base with C11 modernization, UID/GID & sticky `/tmp` security hardening, RTC clock, framebuffer device (`/dev/fb0` 1280x720x32 ioctls + real telemetry ioctls), PS/2 `/dev/mouse`, `/dev/kbd`.
- **SVR4 Clean-Room Primitives** (`src/svr4/`):
  - `svr4_elf.c`: ELF32 (`EM_386`, `ET_EXEC`/`ET_DYN`), `PT_LOAD`, `PT_INTERP`, `PT_DYNAMIC` validator (`svr4-elf` CTest passing).
  - `svr4_vm.c`: Multi-PDE `mmap()`/`munmap()`/`mprotect()` VMA manager across `0x00010000`–`0xBFFFFFFF` (`svr4-vm` CTest passing).
  - `svr4_ipc.c`: `AF_UNIX` stream socket transport (`socket`/`bind`/`listen`/`connect`/`accept`/`send`/`recv`/`close`) for X11 & D-Bus IPC paths (`svr4-ipc` CTest passing).
- **System Telemetry** (`system-monitor/`): CPU, Memory, Process, Storage, Network, and System Info core + backends (`umonitor-*` CTest suites passing).
- **Desktop Registry** (`src/desktop/app_registry.c`): Unified U-prefixed application registry (`desktop-registry` CTest passing) enforcing single-instance app IDs and rejecting competing MATE names.

### Verified Userland Commands
- **Image commands** (`os/user/`): `clear`, `uname`.
- **V10 & System V commands** (`user/commands/`): `compress`, `cpio`, `cut`, `dirname`, `expand`, `fmt`, `fold`, `groups`, `head`, `hoc`, `id`, `mk`, `paste`, `printenv`, `printf`, `ps`, `renice`, `seq`, `strings`, `tail`, `tput`, `unexpand`, `useradd`, `userdel`, `vmstat`, `xargs`.
- **Base image V7 root/usr commands** (installed in `hd0.img`): `sh`, `ed`, `ls`, `cp`, `mv`, `rm`, `mkdir`, `rmdir`, `cat`, `grep`, `sort`, `wc`, `diff`, `cmp`, `tar`, `df`, `du`, `kill`, `date`, `mount`, `umount`, `sync`, `chmod`, `chown`, `chown`, `passwd`, `su`, `ar`, `nm`, `ld`, `as`, `cc`, `make`, `yacc`, `lex`, `expr`.
- **Curses library** (`userland/v10/libtermlib/` + `v10_curses`): `termlib.c` + `curses` tests (`v10-curses` passing).

## 2. Missing Functionality

To compile and boot **real upstream MATE Desktop** (`caja`, `pluma`, `marco`, `mate-panel`, `mate-terminal`, etc.) natively on True Unix:
- Kernel dynamic ELF32 execution + `ld.so.1` runtime linker (`syscall` wiring from `svr4_elf.c`/`svr4_vm.c` into `os/kernel/`).
- Kernel `AF_UNIX` sockets wired to syscall table + POSIX threads (`libpthread`).
- Display & IPC stack: `X.Org` server (`libX11`, `libXext`, `libXrandr`), `D-Bus`, `dconf`.
- GTK 3 stack: `zlib`, `libffi`, `GLib`/`GObject`/`GIO`, `freetype`, `fontconfig`, `cairo`, `pango`, `harfbuzz`, `gdk-pixbuf`, `GTK 3`.
- Missing standalone native GUIs (until GTK 3 / MATE is ported): `UPaint` (MATE has no Paint app), `UPDF` (`Atril` + `poppler`), `UViewer` (`EOM`), `UFontViewer`, `UImageTools`.

## 3. Imported / Reused Source Provenance & Licensing

- **Research UNIX V7/x86 baseline** (`vendor/`, `os/kernel/`, `os/user/`): Original Bell Labs / V7x86 notices preserved verbatim.
- **Research UNIX V10 userland** (`https://github.com/Alhadis/Research-Unix-v10`, `user/commands/`, `userland/v10/`): Provenance tracked in `docs/V10_USERLAND_PROVENANCE.md`.
- **USL SVR4.2 reference** (`https://github.com/calmsacibis995/usl-svr42` @ `fe51183e3855ff974c1d0ecd38b8e9e00896ca36`): Audited in `docs/SVR4_MATE_AUDIT.md`.
- **Upstream MATE references** (`mate-desktop` @ `24d5b753`, `mate-panel` @ `7ee0959b`, `marco` @ `3e269260`, `caja` @ `205c9c78`, GPL/LGPL): Audited in `docs/SVR4_MATE_AUDIT.md`.
- **Historical & AT&T sources index**: All 10 repositories cataloged in `docs/UNIX_SOURCES.md`.

## 4. U-Prefixed Applications & Unix Backends

All 22 desktop applications registered in `src/desktop/app_registry.c` use strictly `U` + CamelCase names with the first letter of the app name capitalised (`UFiles`, `UEditor`, `UTerminal`, `UDrive`, `UNote`, `UMenuEditor`, `UArchive`, `UCalculator`, `UMonitor`, `UTaskManager`, `UDiskUsage`, `UCalendar`, `UClock`, `UViewer`, `UPDF`, `UPaint`, `UDocumentViewer`, `UScreenshot`, `USettings`, `UControlCenter`, `UFontViewer`, `UImageTools`); their staged binary paths use the same casing (`/usr/bin/UFiles`, ...). No duplicate non-`U` MATE names are exposed.

## 5. Compatibility Blockers

- Static `0407` a.out `exec()` and 1023-page per-process limit in the current `os/kernel/` bring-up image block loading `GLib`/`GTK 3`/`Xorg` dynamically linked ELF binaries until Phase 1–3 kernel syscalls (`execve` ELF32, `mmap`, `socket`/`AF_UNIX`, `clone`/threads) are wired.
- `automake` is not installed on the current host build environment (noted in tool check; `meson` + `ninja` + `autoconf` + `pkg-config` + `clang`/`ld.lld` are installed).

## 6. Build and Runtime Test Results

- Host CMake + CTest: `16/16` tests pass (`reunix-info-smoke`, `reunix-accounts`, `v10-userland-commands`, `vendor-v7-sources`, `tool-elf2aout`, `tool-v7fs`, `umonitor-{cpu,memory,process,storage,network}`, `v10-curses`, `svr4-elf`, `svr4-vm`, `svr4-ipc`, `desktop-registry`).
- QEMU Kernel Security: `PASS kernel-security-guard`.
- Archived Microwindows Desktop release (`reunix-0.0.3-mwm-alpha.iso`): was published at GitHub tag `v0.0.3-mwm-alpha`; that release was later withdrawn in the release consolidation (see [CHANGELOG.md](../CHANGELOG.md)).

## 7. Remaining Defects / Next Milestones

- Wire `svr4_elf`, `svr4_vm`, and `svr4_ipc` into `os/kernel/` IA-32 syscalls so real ELF32 dynamic binaries execute inside QEMU.
- Port `zlib` + `GLib` + `X.Org` + `GTK 3` -> build real MATE `UPanel`/`UWindowManager`/`UFiles`/`UEditor`/`UTerminal` binaries (all `available = false` in `app_registry.c` until runnable).
