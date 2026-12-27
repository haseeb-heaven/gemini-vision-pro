# True Unix Compatibility & Architectural Assessment

> **Historical audit — superseded (issue #578, 2026-12-27).** Written for the
> `feat/mate-att-unix` branch era. Current capability status and per-claim
> evidence are in [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) and
> [CAPABILITY_EVIDENCE.md](CAPABILITY_EVIDENCE.md).

## Implemented & QEMU-Verified Kernel/Userland Interfaces

- **Executable Loading:** Native IA-32 `ELF32` `ET_EXEC` (`os/kernel/sys/sys1.c`) + user-space `ET_DYN` `v7_dlopen`/`v7_dlsym` (`os/user/v7_dl.c`).
- **Virtual Memory & Sync:** `mmap`/`munmap`/`mprotect` (`MAP_PRIVATE` + `MAP_SHARED` refcounting) + `sys_futex` (`os/kernel/sys/sys_mmap.c`, `os/user/v7_pthread.c`).
- **Local IPC & Multiplexing:** `AF_UNIX` `SOCK_STREAM` & `SOCK_DGRAM`, `socketpair`, `shutdown`, `SO_PEERCRED` (`os/kernel/sys/sys_socket.c`), `poll()` (`os/kernel/sys/sys_poll.c`), offline `dbus-daemon` (`os/user/cmd_dbus_daemon.c`).
- **Terminals & Security:** Pseudo-terminals `/dev/ptym0..3` & `/dev/ptys0..3` (`os/kernel/reunix/pty.c`), UID/GID/sticky-`/tmp`/link-ownership/root-`mount` hardening (`PASS kernel-security-guard`).

## Critical Remaining Architectural Gap for X.Org + GLib + GTK 3 + MATE

- **4 MiB -> 64 MiB User Address-Space Expansion (`os/kernel/sys/utab.c`):** Expanded `sureg()` from a single 4 MiB user page table (`upt[1024]`) to multi-page-table `pdir[0..15]` (64 MiB user VA, QEMU verified at `0x01000000`). Running full `X.Org`, `GLib`, `GTK 3`, `Caja`, `Marco`, and `MATE Panel` concurrently still requires `PT_INTERP` (`ld.so.1`), full POSIX `libc.so` + `libpthread.so`, TCP/IP networking (`Issue #53`), and cross-compiling the X11/GTK3/MATE sysroot stack.
