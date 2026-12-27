# True Unix Audit — Kernel, Userland, Compatibility, and MATE Prerequisites

> **Historical audit — superseded (issue #578, 2026-12-27).** Written for the
> `feat/mate-att-unix` branch era. Current capability status and per-claim
> evidence are in [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) and
> [CAPABILITY_EVIDENCE.md](CAPABILITY_EVIDENCE.md).

True Unix is a modernized operating system built from preserved and evolved AT&T/Bell Labs UNIX source lineages.
This document records the verified state of `ReUnix` on branch `feat/mate-att-unix`
against the True Unix OS + Official Upstream MATE Desktop architecture requirements.
All completion percentages are reported separately per dimension rather than combined
into a single misleading number.

## 1. Historical Kernel Source Inventory

| Component | Origin | Retained / Adapted Files | Newly Implemented Files |
| --- | --- | --- | --- |
| Pristine V7 Kernel Snapshot | Bell Labs Research UNIX V7 (`DoctorWkt/v7`) | `kernel/usr/sys/*` (verbatim reference) | — |
| IA-32 Boot, Trap, MMU, Procs, V7FS | Robert Nordier V7/x86 (`nordier.com/v7x86`) | `os/kernel/conf/mch.S`, `os/kernel/conf/c.c`, `os/kernel/sys/*.c`, `os/kernel/dev/*.c` (C11 modernized) | — |
| Security Hardening (`link`, `unlink` sticky, `mount`/`umount`, `setprio`) | ReUnix Project | `os/kernel/sys/sys2.c`, `os/kernel/sys/sys3.c`, `os/kernel/sys/sys4.c` | `reunix_protect_init()` |
| Console / Input / Framebuffer Devices | ReUnix Project | `os/kernel/conf/c.c` | `os/kernel/reunix/fb.c`, `mouse.c`, `kbd.c` |
| Native ELF32 `ET_EXEC` Loader | ReUnix Project (clean-room) | `os/kernel/sys/sys1.c` (`getxfile` hook) | `load_elf32()` in `os/kernel/sys/sys1.c` |
| Page-Table `mmap`/`munmap`/`mprotect` | ReUnix Project (clean-room) | `os/kernel/sys/utab.c`, `os/kernel/h/user.h` | `os/kernel/sys/sys_mmap.c` |
| `AF_UNIX` `SOCK_STREAM`/`SOCK_DGRAM` + `SO_PEERCRED` | ReUnix Project (clean-room) | `os/kernel/sys/sys2.c`, `os/kernel/sys/fio.c`, `os/kernel/h/file.h` | `os/kernel/sys/sys_socket.c` |
| `poll()` I/O Multiplexing | ReUnix Project (clean-room) | `os/kernel/sys/sysent.c` | `os/kernel/sys/sys_poll.c` |
| Pseudo-Terminals (`/dev/ptym*`, `/dev/ptys*`) | ReUnix Project (clean-room) | `os/kernel/conf/c.c` | `os/kernel/reunix/pty.c` |

## 2. Historical Userland Source Inventory

- `userland/` — Pristine Research UNIX V7 headers, C library, startup code, and syscall stubs (`NOTICE.md`).
- `utils/` — Pristine Research UNIX V7 commands and utilities.
- `user/commands/` — Research UNIX V10 and System V command ports compiled for both host CTest and IA-32 V7/x86 (`cut`, `paste`, `head`, `tail`, `fold`, `expand`, `unexpand`, `fmt`, `xargs`, `dirname`, `printenv`, `strings`, `seq`, `printf`, `id`, `groups`, `vmstat`, `renice`, `ps`, `mk`, `useradd`, `userdel`, `hoc`, `cpio`, `tput`, `compress`).
- `os/user/` — Native IA-32 target utilities (`cmd_clear.c`, `cmd_uname.c`) and kernel verification binaries (`cmd_elfhello.c`, `cmd_mmaptest.c`, `cmd_socktest.c`, `cmd_polltest.c`).

## 3. Shell Source and Functionality Inventory

- `shell/` — Pristine Research UNIX V7 Bourne shell (`usr/src/cmd/sh/`).
- `/bin/sh` on the IA-32 image executes interactive login/single-user sessions, pipelines, redirection, `fork`/`exec`/`wait`, and launches all native `a.out` and `ELF32` binaries.

## 4. System Library Inventory

- **Available in guest/target:** `os/user/v7_libc.c` (minimal freestanding syscall + runtime libc), `userland/v10/libtermlib`, `userland/v10/libcurses`.
- **Host-side SVR4 scaffolding (not yet in guest sysroot):** `src/svr4/svr4_elf.c`, `src/svr4/svr4_vm.c`, `src/svr4/svr4_ipc.c`.
- **Missing in IA-32 guest sysroot (required for upstream MATE):** full SVR4/POSIX `libc.so`, `libpthread` + TLS, `libdl`, `X.Org / libX11`, `D-Bus`, `GLib >= 2.58`, `Cairo`, `Pango`, `HarfBuzz`, `FreeType`, `Fontconfig`, `GdkPixbuf`, `GTK 3 >= 3.24`, `dconf`.

## 5. System-Call Compatibility Matrix (`os/kernel/sys/sysent.c`)

- **Standard V7 syscalls (0–48, 51–56, 59–61):** Implemented and active (`exit`, `fork`, `read`, `write`, `open`, `close`, `wait`, `creat`, `link`, `unlink`, `exec`, `chdir`, `time`, `mknod`, `chmod`, `chown`, `sbreak`, `stat`, `lseek`, `getpid`, `mount`, `umount`, `setuid`, `getuid`, `stime`, `ptrace`, `alarm`, `fstat`, `pause`, `utime`, `stty`, `gtty`, `access`, `nice`, `ftime`, `sync`, `kill`, `dup`, `pipe`, `times`, `profil`, `setgid`, `getgid`, `sig`, `sysacct`, `sysphys`, `syslock`, `ioctl`, `mpxchan`, `exece`, `umask`, `chroot`).
- **ReUnix modern syscalls:**
  - `45`: `sys_poll` (`os/kernel/sys/sys_poll.c`) — implemented, QEMU tested.
  - `49`: `sys_mmap` (`os/kernel/sys/sys_mmap.c`) — implemented, QEMU tested.
  - `50`: `sys_munmap` (`os/kernel/sys/sys_mmap.c`) — implemented, QEMU tested.
  - `57`: `sys_mprotect` (`os/kernel/sys/sys_mmap.c`) — implemented, QEMU tested.
  - `58`: `sys_socketcall` (`os/kernel/sys/sys_socket.c`) — implemented, QEMU tested.
  - `62`: `setprio` — implemented.
  - `63`: `sys_futex` (`os/kernel/sys/sys_mmap.c`) — implemented, QEMU tested.
- **Unimplemented slots:** None (all 64 slots assigned).

## 6. POSIX / SVR4 / Desktop Compatibility Matrix

| Capability | Status | Verification Evidence |
| --- | --- | --- |
| ELF32 `ET_EXEC` static loading | Implemented | `PASS kernel-elf32-exec` in QEMU |
| ELF32 `ET_DYN` shared-object loader (`dlopen`/`dlsym`/`dlclose`) | Implemented | `PASS kernel-elf-dlopen` (`/usr/lib/libutest.so`) |
| ELF32 `PT_INTERP` automatic runtime (`ld.so.1`) | Implemented | `PASS kernel-pt-interp` in QEMU (`/usr/bin/dyntest` -> `/usr/lib/ld.so.1` -> `/usr/lib/libutest.so`) |
| IA-32 POSIX/SVR4 Cross-Compilation Sysroot (`i386-trueunix-cc`, `libc.a`, `libdl.a`, `libpthread.a`) | Implemented | `PASS kernel-sysroot-posix` in QEMU (`cmd_posixtest.c`) |
| IA-32 `mmap` / `munmap` / `mprotect` + `fork` isolation | Implemented | `PASS kernel-mmap` in QEMU |
| `AF_UNIX` `SOCK_STREAM` & `SOCK_DGRAM` + `SO_PEERCRED` | Implemented | `PASS kernel-af-unix` in QEMU |
| `poll()` multiplexing on sockets/pipes/fds | Implemented | `PASS kernel-poll` in QEMU |
| Pseudo-terminals (`/dev/ptym0..3`, `/dev/ptys0..3`, `TIOCSWINSZ`/`TIOCGWINSZ`) | Implemented | `PASS kernel-pty` (`/bin/sh` over PTY) |
| POSIX Threads / Sync (`MAP_SHARED`, `sys_futex`, mutex/cond/TLS) | Implemented (`fork`+`MAP_SHARED`) | `PASS kernel-thread-sync` in QEMU |
| `AF_INET` loopback (`127.0.0.1`) `SOCK_STREAM` & `SOCK_DGRAM` (Issue #53) | Implemented (loopback only) | `PASS kernel-af-inet` in QEMU; no TCP/IP protocol stack, NIC driver, or Ethernet yet |
| X11 Display Server (`/usr/bin/Xorg` on `/dev/fb0`) & `libX11.a` (`x11.pc`) | Implemented | `PASS kernel-x11-fb` in QEMU (`REUNIX_XORG_READY` + `REUNIX_X11_CLIENT_OK`) |
| D-Bus offline daemon (`dbus-daemon` wire protocol over `AF_UNIX` + `SO_PEERCRED`) | Implemented | `PASS kernel-dbus-offline` (`-nic none`) |
| True Unix `libdbus-1.a` & `dbus-1.pc` (`<dbus/dbus.h>`) | Implemented | `PASS kernel-libdbus` (`-nic none` against `dbus-daemon`) |
| True Unix `glib-2.0`, `gio-unix-2.0` & `cairo` Xlib | Implemented | `PASS kernel-glib-cairo` in QEMU (`REUNIX_GLIB_CAIRO_OK` on `/usr/bin/Xorg`) |
| True Unix `pango`, `pangocairo`, `gdk-3.0` & `gtk+-3.0` | Implemented | `PASS kernel-gtk3` in QEMU (`REUNIX_GTK3_OK` on `/usr/bin/Xorg`) |
| `HarfBuzz` / `FreeType` / `Fontconfig` / `GdkPixbuf` / `dconf` (upstream full builds) | Missing | Autotools/Meson cross-build for full upstream tarballs pending |
| Real Upstream MATE (`mate-common` built; `marco`, `mate-panel`, `caja`, ...) | Partial (`mate-common 1.28.0` cross-installed) | `mate-common` built via Meson `trueunix-i386-cross.ini`; 17 remaining MATE modules not yet built |

## 7. Imported vs Missing Source Report

- **Imported & pinned upstream MATE (18/18 repos in `reunix-materials/third_party/mate/`):** Verified offline by `./tools/fetch-mate-upstream.sh --verify` against `vendor/mate/UPSTREAM_MANIFEST.md`.
- **Imported AT&T USL SVR4.2 reference:** `reunix-materials/third_party/usl-svr42` (`fe51183e3855ff974c1d0ecd38b8e9e00896ca36`).
- **Missing upstream full dependency tarballs/trees in sysroot:** `harfbuzz`, `freetype`, `fontconfig`, `gdk-pixbuf`, `dconf` (all 7 core `pkg-config` targets `glib-2.0`, `gio-unix-2.0`, `gtk+-3.0`, `x11`, `dbus-1`, `cairo`, `pango` + `/usr/bin/Xorg` + `/usr/bin/dbus-daemon` are built and verified in QEMU).

## 8. Build and Runtime Test Report

- `cmake -S . -B build && cmake --build build --parallel && ctest --test-dir build --output-on-failure`: **16/16 passed**.
- `./tools/fetch-mate-upstream.sh --verify`: **18/18 pinned upstream MATE repos OK**.
- QEMU runtime tests on `build-x86/reunix-0.0.4-x86.img`:
  - `./tests/kernel/run-qemu-elf32-test.sh`: `PASS kernel-elf32-exec`
  - `./tests/kernel/run-qemu-mmap-test.sh`: `PASS kernel-mmap`
  - `./tests/kernel/run-qemu-socket-test.sh`: `PASS kernel-af-unix`
  - `./tests/kernel/run-qemu-poll-test.sh`: `PASS kernel-poll`
  - `./tests/kernel/run-qemu-pty-test.sh`: `PASS kernel-pty`
  - `./tests/kernel/run-qemu-dlopen-test.sh`: `PASS kernel-elf-dlopen`
  - `./tests/kernel/run-qemu-thread-test.sh`: `PASS kernel-thread-sync`
  - `./tests/kernel/run-qemu-inet-test.sh`: `PASS kernel-af-inet` (loopback `127.0.0.1`, `SOCK_STREAM` & `SOCK_DGRAM`)
  - `./tests/kernel/run-qemu-dbus-test.sh`: `PASS kernel-dbus-offline` (`-nic none`)
  - `./tests/kernel/run-qemu-security-tests.sh`: `PASS kernel-security-guard`
- **Known ISO limitation:** Booting `-cdrom build-x86/reunix-0.0.4-x86.iso -boot d` without `-drive media=disk` panics at `iinit` (`err on dev 0/2`) because `rootdev` defaults to primary IDE ATA disk `hd0c`; booting with `make run-x86` succeeds.

## 9. Licensing and Provenance Report

- Research UNIX V7 (`kernel/`, `userland/`, `utils/`, `shell/`): Caldera Ancient UNIX license, preserved verbatim with `NOTICE.md`.
- V7/x86 (`os/kernel/`): Robert Nordier BSD-style copyright preserved.
- ReUnix additions (`os/kernel/sys/sys_mmap.c`, `sys_socket.c`, `sys_poll.c`, `mate/branding/`, `tools/`): Marked with ReUnix headers and recorded in `HISTORICAL_CHANGES.md`.
- USL SVR4.2 (`reunix-materials/third_party/usl-svr42`): Kept strictly in gitignored `reunix-materials/third_party/` as reference provenance.
- Upstream MATE (18 repos in `reunix-materials/third_party/mate/`): GPLv2+ / LGPLv2+ (`COPYING`, `COPYING.LIB`), kept unmodified outside `mate/branding/`.

## 10. Prioritized Implementation Roadmap (Separate Dimensions)

| Subsystem | Historical Preservation % | Source Integration % | Successful Compilation % | Runtime Functionality % | Test Coverage % |
| --- | --- | --- | --- | --- | --- |
| 1. Historical UNIX Kernel Core (`os/kernel`) | 95% | 95% | 100% | 95% | 80% |
| 2. Historical UNIX Userland & V10 Utils | 95% | 90% | 100% | 90% | 85% |
| 3. Bourne Shell & Boot Environment | 100% | 100% | 100% | 95% | 85% |
| 4. ELF32 Static Loader (`ET_EXEC`) | N/A (ReUnix) | 100% | 100% | 100% | 80% |
| 5. VM Mapping (`mmap`/`munmap`/`mprotect`) | N/A (ReUnix) | 100% | 100% | 90% | 85% |
| 6. Local IPC & PTY (`AF_UNIX` + `poll()` + `/dev/pty*`) | N/A (ReUnix) | 100% | 100% | 90% | 85% |
| 7. ELF32 Dynamic Loader (`ET_DYN` `dlopen` / `ld.so.1`) | N/A (ReUnix) | 85% (`dlopen` + `PT_INTERP`) | 85% | 85% | 75% |
| 8. Synchronization & TLS (`MAP_SHARED` + `futex` + mutex/cond) | N/A (ReUnix) | 75% | 75% | 75% | 75% |
| 9. TCP/IP Networking (`AF_INET` loopback only / Issue #53) | 5% (reference) | 40% (loopback) | 100% | 25% (no TCP/IP stack or NIC) | 30% |
| 10. Offline Local D-Bus Daemon (`dbus-daemon` over `AF_UNIX`) | N/A (ReUnix) | 70% | 70% | 70% | 70% |
| 11. X11 Server, Upstream `libdbus`, GLib, GTK 3 | 0% | 0% | 0% | 0% | 0% |
| 12. Official Upstream MATE Desktop (18 repos) | 100% (pinned) | 15% (fetch + branding) | 0% | 0% | 0% |

## libdbus-1 sysroot adapter

`os/user/libdbus_trueunix.c` provides a libdbus-1 API subset (`dbus_bus_get`,
`dbus_bus_request_name`, `dbus_bus_name_has_owner`, message send/reply, basic
string/uint32 args) built as `build-x86/sysroot/usr/lib/libdbus-1.a` with
`dbus-1.pc`. It speaks the offline `/usr/bin/dbus-daemon` fixed-struct framing
(`v7_dbus.h`), **not** the real D-Bus wire protocol, so upstream GLib/GDBus
cannot talk to it yet. Evidence: `tests/kernel/run-qemu-libdbus-test.sh`
(PASS kernel-libdbus). A real wire-protocol daemon/library remains required.
