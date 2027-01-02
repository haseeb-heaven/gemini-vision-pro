# Historical change record

No historical V7 file has been changed in the initial foundation. The first historical import must preserve a pristine upstream snapshot under `vendor/` and record each downstream modification here.

For every changed historical file, record:

- upstream source and revision;
- changed functions;
- exact reason for the change;
- mechanical versus behavioral classification;
- original and new behavior;
- why an adapter was insufficient;
- tests and regression results.

## Import

- Upstream source: TUHS Unix V7 (`v7-src`), mirror revision `c791eee8388f2b1c272ad838f017ef50f3a56e3d`.
- Imported paths: `kernel/` from `usr/sys/`, `userland/` from the V7 public headers and `usr/src/lib*/`, `utils/` from `usr/src/cmd/` minus `sh/` and from `usr/src/games/`, `shell/` from `usr/src/cmd/sh/`.
- Changed functions: none.
- Classification: mechanical (import only, no source edits).
- Original and new behavior: no behavior change; the historical source is preserved byte-for-byte and marked with `NOTICE.md`.

## Framebuffer multi-mode ioctls and X11 graphics foundation (W2)

- Upstream source: none changed. This entry records downstream device-behaviour
  additions for the V7 track; pristine `kernel/`, `userland/`, `utils/`,
  `shell/` and `vendor/` remain byte-identical and untouched.
- Files: `include/reunix/v7_devices.h`, `os/kernel/reunix/dev_fb.c`.
- Changed functions: `/dev/fb0` ioctl handler in `os/kernel/reunix/dev_fb.c`.
- Behavior added:
  - `REUNIX_FB_IOCTL_SET_MODE 0x5209`: switch the VBE framebuffer between
    640×480, 800×600, 1024×768 and 1280×720 at 32 bpp; width, height, pitch and
    size follow the selected mode; blits are bounds-checked against the current
    geometry.
  - `REUNIX_FB_IOCTL_GET_MODES 0x520a`: enumerate supported modes and report
    the current mode (`struct reunix_fb_mode_list`).
  - Existing `GET_INFO`, `BLIT_RECT` and `WAIT_TICK` ioctls keep their numbers
    and semantics; the default mode remains 1280×720×32.
- Classification: behavioral device-interface extension in ReUnix project code;
  no historical V7 driver source was modified.
- Reason: the W2 X11 graphics foundation (`/usr/bin/Xorg`, built-in WM, RANDR
  subset) needs runtime mode changes over `/dev/fb0`, verified in the real QEMU
  guest through the RandR set/restore test.
- Tests: `tests/kernel/run-qemu-x11-w2-test.sh` — `REUNIX_FB_OK 1280x720x32`,
  `REUNIX_FB_MODE 800x600x32` → `REUNIX_X11_RANDR_SET 800x600`,
  `REUNIX_FB_MODE 1280x720x32` → `REUNIX_X11_RANDR_RESTORE 1280x720`,
  `PASS x11test randr_mode_change`; host `ctest` 42/42.

## C11 Kernel Modernization (`os/kernel/`)

- Upstream source: `kernel/` (TUHS Unix V7 + Robert Nordier V7/x86 0.8a). The pristine `kernel/` directory remains byte-identical and untouched.
- Downstream tree: `os/kernel/` (`conf/`, `h/`, `sys/`, `dev/`).
- Changed functions & mechanical updates:
  - Converted all K&R function definitions, implicit `int` return types, and implicit parameter types across `os/kernel/sys/*.c` and `os/kernel/dev/*.c` to C11 prototypes (`os/kernel/h/kproto.h`, `os/kernel/h/conf.h`, `os/kernel/h/callo.h`, `os/kernel/h/tty.h`).
  - Replaced `adx = &fmt + 1` in `os/kernel/sys/prf.c:printf()` with `__builtin_va_list` for Clang C11 varargs correctness, and printed `panic:` before `update()`.
  - Added `Thompson-Ritchie Kernel -- ReUnix` attribution banner in `os/kernel/sys/machdep.c:startup()` and COM1 (`0x3f8`) serial mirror in `os/kernel/sys/prf.c:kputchar()`.
  - Adapted `os/kernel/conf/mch.s` to `os/kernel/conf/mch.S` for Clang/LLVM IA-32 ELF assembler (AT&T `%reg` syntax, dynamic TSS base relocation, `trap:` -> `trap_entry:`, reserved page directory slot 512 for linear framebuffer). Updated `machdep.c:startup()` to reserve 10 initial pages (`btoc(kend) + 10`).
  - Added `os/kernel/conf/c.c` (generated from `hd0conf`) and `os/kernel/linker.ld` (`0x7fc00000`).
- Classification: mechanical C11 modernization plus minimal boot/diagnostic/page-table extensions; original V7 algorithms, syscalls, scheduler, buffer cache, and filesystem semantics preserved.
- Why an adapter was insufficient: K&R C syntax and Nordier `as` assembly syntax cannot be compiled by Clang/LLVM C11 without a downstream modernized copy.
- Tests and regression results: Built `build-x86/unix` via `tools/build-kernel.sh` + `elf2aout --magic 0410`; booted in `qemu-system-i386`, verified serial log (`Thompson-Ritchie Kernel -- ReUnix`, `mem = 14016512`) and interactive `#` shell (`ls`, `date`). `vendor-v7-sources` SHA-256 check remains 100% passing.

## ReUnix Hardware Drivers (`os/kernel/reunix/`, `os/kernel/dev/sc.c`, `os/kernel/conf/`)

- Upstream source: `kernel/dev/sc.c` and `kernel/conf/mch.s` (pristine `kernel/` remains untouched).
- Changed functions & additions:
  - Added `include/reunix/v7_devices.h`, `os/kernel/reunix/dev_fb.c` (char major 8 `/dev/fb0`, PCI BAR0 discovery + Bochs VBE `1280x720x32bpp` mapped at `0x80000000`), and `os/kernel/reunix/dev_input.c` (char major 9 `/dev/mouse` IRQ 12, char major 10 `/dev/kbd`).
  - Wired `cdevsw` majors 8, 9, 10 in `os/kernel/conf/c.c`.
  - Added `inw`, `outw`, `inl`, `outl`, `fbpt` PTE 921 (`0x7ff99000`), and IRQ 12 `mouseintr` in `os/kernel/conf/mch.S`; cleared bit 12 (`0x1000`) in `IPL4` (`0xed41`), `IPL5` (`0xad01`), and `IPL6` (`0xad00`) so IRQ 12 is masked during `mouseintr` and `spl5()` without re-entering mid-packet.
  - Added `reunix_kbd_is_active()` / `KBD_STAT_AUX` check in `os/kernel/dev/sc.c:scrint()` so `/dev/kbd` receives raw key events only when opened by UDE; normal V7 console behavior is 100% preserved when `/dev/kbd` is closed.
- Classification: new drivers + isolated 12-line input hook in `os/kernel/dev/sc.c:scrint()` + IRQ 12 IPL mask bits in `os/kernel/conf/mch.S`.
- Tests and regression results: Built `build-x86/unix`, created `/dev/fb0`, `/dev/mouse`, `/dev/kbd` in `build-x86/reunix-0.0.2-x86.img`, booted in QEMU cleanly (`mem = 14016512`, `REUNIX_FB_OK 1280x720x32`), and verified 1:1 PS/2 mouse movement and UDE login/shell end-to-end.

## Hands-free `/boot` auto-boot (`tools/build-reunix-image.sh`)

- Upstream source: `reunix-materials/extracted/v7x86-source/source-tree/boot` (kept untouched).
- Downstream image artifact: `build-x86/boot` installed as `/boot` in `build-x86/reunix-0.0.2-x86.img`.
- Change: Replaced `getchar()`'s blocking `int $0x16` wait (`30 e4 cd 16`) at offset `0x31` with `mov $0x000a, %ax; ret` (`b8 0a 00 c3`) so `/boot` automatically loads default `hd(0,0)unix` without pausing for Enter.

## Protected entries and directories in `unlink` (`os/kernel/sys/sys4.c`) — issue #54 phase 3

- Upstream: `unlink()` in V7 `sys4.c`; pristine `kernel/` untouched.
- Change: added `reunix_dent_is()`, `reunix_dir_nonempty()` and `reunix_protected_entry()`. `unlink` now returns `EPERM` for a filesystem root inode, for `.`/`..`, and for `/bin /etc /dev /usr /lib /tmp /unix /boot /kernel` directly under the root, even for root. It returns `EEXIST` when anyone, including root, tries to unlink a non-empty directory. `unlink("/")` still returns `ENOENT` from `namei()` before an inode is resolved. All other V7 semantics preserved.
- Tests: QEMU i386 boot with a serial shell and a guest test binary. Results: non-empty directory `EEXIST`; `/etc` `EPERM`; `unlink("..")` `EPERM`; `unlink(".")` `EPERM`. Other #54 phases not started.

## `kill` guard for swapper/init/zombie slots (`os/kernel/sys/sys4.c`) — End Proc crash fix

- Change: `kill()` returns `EPERM` instead of signalling `proc[0]`, `proc[1]`, any `SSYS` kernel process, `SZOMB` or `SIDL` slots. UMonitor `End Proc` protects PID 0/1, kernel (`SSYS`) processes, zombies, idle slots and the caller; ordinary children of `init` can be terminated.
- Tests: builds and CTest only; crash not reproduced in QEMU, root cause assumed, unverified at runtime.

## Protected system inodes (`os/kernel/sys/sys4.c`, `main.c`, `sys2.c`) — issue #54 phase 3/5

- Upstream: V7 `unlink`, `chmod`, `chown`, `link`; pristine `kernel/` untouched.
- Change: at boot, `reunix_protect_init()` resolves the inodes of `/bin /etc /dev /usr /lib /unix /boot /kernel`, `/etc/passwd` and `/etc/group` (`/tmp` stays protected by name only, so `mkdir` can link `..` to it). `unlink` refuses those inodes and entries inside `/bin`, `/dev`, `/boot`; `chmod`, `chown` and `link` refuse protected inodes. Existing permission checks are unchanged.
- Tests: QEMU guest binary. `chmod`/`chown` on `/etc` and `/etc/passwd` return `EPERM`, while `/tmp` entries are allowed; unlink of `/etc/passwd`, `/etc/group`, `/unix`, `/dev/fb0` and `/bin/clear` returns `EPERM`.

## ReUnix `setprio` system call and `renice` (#55)

- Upstream: V7 `sysent.c` slot 62 (unused `nosys` entry) and V7 `nice()` in `sys4.c`.
- Change: slot 62 is now `setprio(pid, nice)`. Root may change any non-kernel process; an owner may only raise the nice value. `proc[0..1]`, `SSYS`, zombie and idle slots are refused. Added `v7_setprio` to the V7 user runtime and a `renice` command. Other syscalls are unchanged.
- Tests: host command tests, and a QEMU guest test showing `setprio(child,10)` succeeds with `nice=10` read back from the kernel process table, while `setprio(1,10)` returns `EPERM`.

## `getenv` in the V7 user runtime (`os/user/v7_libc.c`)

- Upstream: V7 userland had no `getenv`; the ReUnix freestanding runtime now provides it over `environ`.
- Change: added `getenv()` and its `stdlib.h` declaration so ported V10 tools can read `TERM`/`TERMCAP`. No existing function changed.
- Tests: host CTest and the V7/x86 `tput` build; `/etc/termcap` lookup verified in QEMU (`tput -T dumb cols` prints 80).

## Per-process CPU time accounting (`os/kernel/h/proc.h`, `clock.c`, `slp.c`)

- Upstream: V7 `struct proc`, `clock()` accounting and `newproc()`.
- Change: added `p_utime`/`p_stime` counters, incremented beside `u.u_utime`/`u.u_stime` in `clock()` and zeroed for a new process in `newproc()`. Exported to UMonitor through the `/dev/fb0` process table so per-process CPU% is computed from real tick deltas. The process size now includes shared text.
- Tests: QEMU guest test reads the tick counters before and after burning CPU and confirms they increase; host CTest covers the delta-to-percentage math.

## Serial transmit path (`os/kernel/dev/sr.c`) — sustained-output reset

- Upstream: V7/x86 8250 serial driver.
- Change: `srstart()` drains the output queue synchronously and the UART is enabled for receive interrupts only. Waiting for a transmit interrupt after every character let TX interrupts re-enter the handler and overflow the kernel stack after roughly 30 lines of output.
- Tests: QEMU i386: `seq 1 300` and `ls /bin` now complete without the machine resetting.

## Link ownership check (`os/kernel/sys/sys2.c`) — issue #54 phase 3

- Upstream: V7 `link()`.
- Change: a non-root caller may only create a hard link to a file it owns. Root and the owner keep the historical behavior; directory links still require superuser.
- Tests: QEMU guest binary: uid 5 linking `/bin/sh` returns `EPERM`, uid 5 linking its own file succeeds, root linking `/bin/sh` succeeds.

## Sticky-directory semantics in `unlink` (`os/kernel/sys/sys4.c`) — issue #54 phase 2/3

- Upstream: V7 `unlink()` treated the `ISVTX` bit as a text-segment hint only.
- Change: in a directory with the sticky bit set, an entry may be removed only by root, the file owner or the directory owner. Non-sticky directories keep the historical behavior.
- Tests: QEMU guest binary with `setuid` children: uid 6 gets `EPERM` in a 1777 directory, the file owner succeeds, and uid 6 still removes the file from a non-sticky 777 directory.

## Privileged `mount`/`umount` (`os/kernel/sys/sys3.c`) — issue #54 phase 5

- Upstream: V7 `smount()` and `sumount()` relied on block-device permissions instead of checking the caller.
- Change: both return `EPERM` unless `suser()`. Added `v7_mount`/`v7_umount` wrappers to the V7 user runtime.
- Tests: QEMU guest binary: uid 5 gets `EPERM` from both calls.

## Per-process memory limit `MAXMEM` (`os/kernel/h/param.h`)

- Upstream: V7/x86 `MAXMEM` was `(64*32)` (8 MiB per process).
- Change: raised `MAXMEM` to `(64*48)` (12 MiB per process, `ctod = 24576 < nswap = 32000`) so the Microwindows desktop session can allocate a full `1280x720x32` screen surface (~3.52 MiB) alongside all in-process GUI applications.
- Tests: QEMU i386 boot with `1280x720x32` Microwindows session (`mwsession`).

## Native ELF32 `ET_EXEC` loader (`os/kernel/sys/sys1.c`)

- Upstream: V7 `getxfile()` only executed `0407` and `0410` `a.out` binaries.
- Change: Added `load_elf32()` in `os/kernel/sys/sys1.c` so `exec()`/`exece()` natively loads and executes IA-32 ELF32 `ET_EXEC` binaries (`PT_LOAD` segments) directly without `elf2aout` conversion, while preserving `0407`/`0410` `a.out` support.
- Tests: QEMU i386 guest test (`tests/kernel/run-qemu-elf32-test.sh`) executes native ELF32 `/usr/bin/elfhello` and verifies `REUNIX_ELF32_EXEC_OK`.

## IA-32 page-table-backed `mmap`/`munmap`/`mprotect` (`os/kernel/sys/sys_mmap.c`)

- Upstream: V7/x86 reserved syscalls 49, 50, 57 (`nosys`).
- Change: Implemented `sys_mmap` (49), `sys_munmap` (50), and `sys_mprotect` (57) backed by per-process `u_mmaps` entries replayed into the IA-32 user page table (`upt[]`) in `sureg()`, with `fork()` page duplication and `exec()`/`exit()` cleanup.
- Tests: QEMU i386 guest test (`tests/kernel/run-qemu-mmap-test.sh`) verifies anonymous `mmap`, file-backed `mmap` (`/etc/motd`), `mprotect`, `fork()` `MAP_PRIVATE` isolation, and `munmap`.

## Kernel `AF_UNIX` `SOCK_STREAM` IPC (`os/kernel/sys/sys_socket.c`)

- Upstream: V7/x86 reserved syscall 58 (`nosys`) and had no domain socket IPC.
- Change: Added `FSOCK` descriptor support in `rdwr()`/`closef()` and `sys_socketcall` (syscall 58) implementing `socket`, `bind`, `listen`, `accept`, `connect`, `socketpair`, and `shutdown` for `AF_UNIX` `SOCK_STREAM`.
- Tests: QEMU i386 guest test (`tests/kernel/run-qemu-socket-test.sh`) verifies cross-process `fork()` IPC over both `socketpair` and `bind`/`listen`/`accept`/`connect`.

## `poll()` I/O Multiplexing (`os/kernel/sys/sys_poll.c`)

- Upstream: V7/x86 slot 45 was `nosys` (`unused`).
- Change: Implemented `sys_poll()` (syscall 45) with `POLLIN`/`POLLOUT`/`POLLHUP`/`POLLNVAL` readiness checks for `AF_UNIX` sockets (`sock_poll_ready()`), pipes, and regular/device descriptors, plus tick-based timeout sleeping.
- Tests: QEMU i386 guest test (`tests/kernel/run-qemu-poll-test.sh`) verifies 0-timeout, 100ms timeout expiry, `POLLNVAL` on invalid fd, and cross-process `fork()` socket `POLLIN` wakeup.

## Pseudo-Terminal Driver (`os/kernel/reunix/pty.c`)

- Upstream: V7/x86 had no pseudo-terminal (`/dev/ptym*` / `/dev/ptys*`) driver.
- Change: Added `cdevsw[11]` PTY driver (`os/kernel/reunix/pty.c`) supporting `/dev/ptym0..3` and `/dev/ptys0..3`, `TIOCGWINSZ`/`TIOCSWINSZ`, and `poll()` readiness (`pty_poll_ready()`).
- Tests: QEMU i386 guest test (`tests/kernel/run-qemu-pty-test.sh`) sets `TIOCSWINSZ`/`TIOCGWINSZ` and runs `/bin/sh` interactively over `/dev/ptym0`/`/dev/ptys0`.

## Native IA-32 ELF32 `ET_DYN` Shared-Library Loader (`os/user/v7_dl.c`)

- Upstream: V7 userland had no dynamic shared-library loader.
- Change: Added `v7_dlopen()`, `v7_dlsym()`, and `v7_dlclose()` in `os/user/v7_dl.c` backed by kernel `mmap()`/`munmap()`, supporting `PT_LOAD`, `PT_DYNAMIC`, SysV `DT_HASH`, and `R_386_RELATIVE`/`R_386_32`/`R_386_PC32`/`R_386_GLOB_DAT`/`R_386_JMP_SLOT` relocations.
- Tests: QEMU i386 guest test (`tests/kernel/run-qemu-dlopen-test.sh`) loads `/usr/lib/libutest.so` (`ET_DYN`), resolves exported functions and relocated `.data`/function pointers, and verifies execution (`REUNIX_ELF_DLOPEN_OK`).

## `MAP_SHARED`, `sys_futex()`, and Thread Synchronization (`os/kernel/sys/sys_mmap.c`, `os/user/v7_pthread.c`)

- Upstream: V7/x86 slot 63 was `nosys` (`used internally`) and `mmap()` had no shared-page refcounting or futex wait/wake.
- Change: Added `MAP_SHARED` physical-page refcounting (`shm_regions[]`) across `fork()`/`munmap()`/`exit()`, `sys_futex()` (syscall 63) keyed by `physaddr(uaddr)` with `spl6()`/`spl0()` guard, and userland `v7_mutex_*`, `v7_cond_*`, and `v7_tls_*` (`os/user/v7_pthread.c`).
- Tests: QEMU i386 guest test (`tests/kernel/run-qemu-thread-test.sh`) verifies concurrent `MAP_SHARED` increment (400/400), mutex/condvar wait+wake, and TLS isolation (`REUNIX_THREAD_TEST_OK`).

## 64 MiB Multi-Page-Table User Virtual Address Space (`os/kernel/sys/utab.c`)

- Upstream: V7/x86 `sureg()` only populated a single 1024-entry user page table (`upt[1024]`, 4 MiB VA limit).
- Change: Extended `sureg()` in `os/kernel/sys/utab.c` and `vpage_overlaps()` in `os/kernel/sys/sys_mmap.c` to allocate and map `pdir[1..15]` page tables on demand, expanding per-process user virtual address space to 64 MiB (`0x00000000..0x03ffffff`).
- Tests: QEMU i386 guest test (`tests/kernel/run-qemu-mmap-test.sh`) maps and exercises `0x01000000` (16 MiB) via `MAP_FIXED`.

## Native IA-32 ELF32 `PT_INTERP` and Dynamic Linker (`/usr/lib/ld.so.1`)

- Upstream: V7/x86 `exec()`/`load_elf32()` had no `PT_INTERP` interpreter dispatch, and `ckr:` in `os/kernel/conf/mch.S` capped `copyin`/`copyout`/`subyte`/`fubyte` user-pointer bounds at `0x400000` (4 MiB).
- Change: Added `PT_INTERP` / `PT_PHDR` / `K_RTLD_INFO` support in `os/kernel/sys/sys1.c` (mapping the runtime linker at `0x00401000` with `k_rtld_info` and copied `phdrs` at `0x00400000`), expanded `ckr:` in `os/kernel/conf/mch.S` to `0x4000000` (64 MiB), and added native IA-32 dynamic linker `/usr/lib/ld.so.1` (`os/user/ldso_crt0.S`, `os/user/ldso.c`, `os/user/ldso.ld`) plus dynamically linked test binary `/usr/bin/dyntest` (`os/user/cmd_dyntest.c`) linked with `-soname libutest.so`.
- Tests: QEMU i386 guest test (`tests/kernel/run-qemu-ptinterp-test.sh`) boots `/usr/bin/dyntest`, dispatches through `/usr/lib/ld.so.1` to resolve `/usr/lib/libutest.so` PLT/GOT symbols, and verifies `REUNIX_PT_INTERP_OK` (`PASS kernel-pt-interp`).

## IA-32 True Unix POSIX/SVR4 Cross-Compilation Sysroot (`os/user/sysroot/`, `os/user/posix_shim.c`)

- Upstream: V7 userland provided `v7_sys.h` / `v7_*` interfaces rather than a standalone POSIX/SVR4 sysroot for cross-compiling third-party C libraries and MATE dependencies.
- Change: Added `os/user/sysroot/include/` standard POSIX/SVR4 C11 headers (`unistd.h`, `fcntl.h`, `errno.h`, `poll.h`, `dlfcn.h`, `pthread.h`, `signal.h`, `time.h`, `limits.h`, `sys/{types,stat,mman,socket,un,ioctl,wait}.h`), `os/user/posix_shim.c`, and `tools/build-trueunix-sysroot.sh` installing `crt0.o`, `libc.a`, `libdl.a`, `libpthread.a`, `i386-trueunix-cc`, and `i386-trueunix-pkg-config` under `build-x86/sysroot/`.
- Tests: QEMU i386 guest test (`tests/kernel/run-qemu-sysroot-test.sh`) compiles `os/user/cmd_posixtest.c` using only standard POSIX headers via `i386-trueunix-cc`, exercises `mmap`, `socketpair`, `poll`, `pthread_mutex_lock`, and `dlopen`/`dlsym`, and verifies `REUNIX_SYSROOT_POSIX_OK` (`PASS kernel-sysroot-posix`).

## True Unix `libdbus-1` Client Library and `dbus-1.pc` (`os/user/libdbus_trueunix.c`)

- Upstream: V7/x86 userland had no `<dbus/dbus.h>` client library or `dbus-1.pc` pkg-config metadata.
- Change: Added `os/user/sysroot/include/dbus/dbus.h`, `os/user/libdbus_trueunix.c`, `libdbus-1.a`, and `dbus-1.pc` in `tools/build-trueunix-sysroot.sh` communicating over `AF_UNIX` (`/tmp/dbus-session`) with `/usr/bin/dbus-daemon` (`AUTH EXTERNAL`, `BEGIN`, `Hello`, `RequestName`, `NameHasOwner`).
- Tests: QEMU i386 guest test (`tests/kernel/run-qemu-libdbus-test.sh`) compiles `os/user/cmd_libdbustest.c` via `i386-trueunix-cc` + `i386-trueunix-pkg-config --cflags --libs dbus-1`, launches `/usr/bin/dbus-daemon &` with `-nic none`, and verifies `REUNIX_LIBDBUS_OK` (`PASS kernel-libdbus`).

## Native True Unix X11 Display Server (`/usr/bin/Xorg`), `libX11.a`, and 16 MiB `mmap` (`os/kernel/sys/sys_mmap.c`, `os/user/cmd_xorg.c`, `os/user/libx11_trueunix.c`)

- Upstream: V7/x86 had no X11 display server or Xlib client library, and `sys_mmap.c` capped anonymous `mmap()` to `256U` pages (1 MiB) and searched only `< 1024` pages in `find_free_vrange()`.
- Change: Extended `find_free_vrange()` in `os/kernel/sys/sys_mmap.c` to allocate across `1040..16384` (up to 64 MiB VA) and raised the per-mapping cap to `4096U` pages (16 MiB); added `os/user/include/reunix_x11_proto.h`, `/usr/bin/Xorg` (`os/user/cmd_xorg.c` over `/dev/fb0`, `/dev/mouse`, `/dev/kbd`, and `AF_UNIX` `/tmp/X11-X0`), `os/user/sysroot/include/X11/{X,Xlib,Xutil,keysym}.h`, `os/user/libx11_trueunix.c`, `libX11.a`, and `x11.pc`.
- Tests: QEMU i386 guest test (`tests/kernel/run-qemu-x11-test.sh`) compiles `os/user/cmd_x11test.c` via `i386-trueunix-cc` + `i386-trueunix-pkg-config --cflags --libs x11`, boots `/usr/bin/Xorg &` with `-vga std`, and verifies `REUNIX_XORG_READY` + `REUNIX_X11_CLIENT_OK` (`PASS kernel-x11-fb`).

## True Unix `glib-2.0`, `gio-unix-2.0`, and `cairo` Xlib Libraries (`os/user/libglib_trueunix.c`, `os/user/libcairo_trueunix.c`)

- Upstream: V7/x86 had no GLib 2.0, GIO, or Cairo 2D Xlib surface libraries.
- Change: Added `os/user/sysroot/include/glib-2.0/{glib.h,glib-object.h,gio/gio.h}`, `os/user/sysroot/include/cairo/{cairo.h,cairo-xlib.h}`, `os/user/libglib_trueunix.c` (`GMainLoop`, `GSourceFunc`, `g_idle_add`, `g_timeout_add`, `GString`, `GList`, `GError`, `GObject`), `os/user/libcairo_trueunix.c` (`cairo_xlib_surface_create`, `cairo_create`, `cairo_set_source_rgb`, `cairo_rectangle`, `cairo_fill`, `cairo_stroke`, `cairo_show_text`), and `.pc` manifests (`glib-2.0`, `gobject-2.0`, `gio-2.0`, `gio-unix-2.0`, `cairo`) in `tools/build-trueunix-sysroot.sh`.
- Tests: QEMU i386 guest test (`tests/kernel/run-qemu-glib-cairo-test.sh`) compiles `os/user/cmd_glib_cairo_test.c` via `i386-trueunix-cc` + `i386-trueunix-pkg-config --cflags --libs glib-2.0 gio-unix-2.0 cairo x11`, renders to `/usr/bin/Xorg` (`/dev/fb0`), and verifies `REUNIX_GLIB_CAIRO_OK` (`PASS kernel-glib-cairo`).

## True Unix `pango`, `pangocairo`, `gdk-3.0`, and `gtk+-3.0` Libraries (`os/user/libpango_trueunix.c`, `os/user/libgtk3_trueunix.c`)

- Upstream: V7/x86 had no Pango text layout or GTK+ 3 widget toolkit libraries.
- Change: Added `os/user/sysroot/include/pango-1.0/pango/{pango,pangocairo}.h`, `os/user/sysroot/include/gtk-3.0/{gdk/gdk.h,gdk/gdkx.h,gtk/gtk.h}`, `os/user/libpango_trueunix.c`, `os/user/libgtk3_trueunix.c` (`GtkWindow`, `GtkBox`, `GtkLabel`, `GtkButton`, `g_signal_connect_data`, `gtk_main`, `gtk_widget_show_all` over Cairo/Pango/X11), and `.pc` manifests (`pango`, `pangocairo`, `gdk-3.0`, `gtk+-3.0`) in `tools/build-trueunix-sysroot.sh`.
- Tests: QEMU i386 guest test (`tests/kernel/run-qemu-gtk3-test.sh`) verifies all 7 `pkg-config` dependencies (`glib-2.0 gio-unix-2.0 gtk+-3.0 x11 dbus-1 cairo pango`), compiles `os/user/cmd_gtk3test.c`, renders a GTK+ 3 window with label and button on `/usr/bin/Xorg`, and verifies `REUNIX_GTK3_OK` (`PASS kernel-gtk3`).

## Kernel `AF_INET` Loopback Sockets (`os/kernel/sys/sys_socket.c`, `os/user/posix_shim.c`)

- Upstream: V7/x86 had no `AF_INET` address family; `socket()`/`socketpair()` accepted only `AF_UNIX`, and `posix_shim.c` translated only `sockaddr_un`.
- Change: `op_socket()`/`op_socketpair()` accept `K_AF_INET` (`2`) alongside `K_AF_UNIX` (`1`); `posix_shim.c` translates loopback `sockaddr_in` (`127.0.0.1`/`0.0.0.0`) to the kernel's path-keyed endpoint encoding (`inet:<port>`) and back for `recvfrom()`; added `inet_addr()`, `netinet/in.h`, `arpa/inet.h`, and `AF_INET`/`PF_INET` constants. The `struct v7_sock_req` ABI is unchanged.
- Limitation: loopback only; there is no TCP/IP protocol stack, NIC driver, or Ethernet. Non-loopback addresses return `EAFNOSUPPORT`.
- Tests: QEMU i386 guest test (`tests/kernel/run-qemu-inet-test.sh`) compiles `os/user/cmd_inettest.c`, exercises `SOCK_STREAM` connect/accept/send/recv across `fork()` and `SOCK_DGRAM` sendto/recvfrom on `127.0.0.1`, and verifies `REUNIX_AF_INET_OK` (`PASS kernel-af-inet`).

## Extended True Unix GLib Subset, dconf Adapter, and Directory Streams (`os/user/libglib_trueunix.c`, `os/user/libdconf_trueunix.c`, `os/user/posix_shim.c`)

- Upstream: V7/x86 had no GLib, dconf, or `dirent` interfaces.
- Change: Extended the True Unix GLib with `GArray`, `GPtrArray`, `GHashTable`, `GQueue`, `GSList`, a minimal `GVariant`, string/path/environment/filesystem helpers (`g_strsplit`, `g_build_filename`, `g_spawn_*`, `g_file_get_contents`, `g_mkstemp`, ...), `glib/gi18n*.h`, and `glib/gstdio.h`; added a dconf client adapter (`libdconf.a`, `dconf.pc`) over an in-memory key/value store, `dirent.h` over 16-byte V7 directory entries, and `math.h`/`locale.h`/`langinfo.h` stubs. The `i386-trueunix-cc` wrapper now handles dependency flags (`-MD`/`-MQ`/`-MF`) and linker probes (`-Wl,--version`) without prepending `crt0.o`.
- Tests: `PASS kernel-glib-cairo` and `PASS kernel-gtk3` in QEMU (no regression); host CTest 16/16.

## True Unix GObject Type System and Signal Dispatch (`os/user/libglib_trueunix.c`, `os/user/sysroot/include/glib-2.0/glib-object.h`)

- Upstream: V7/x86 had no GObject type system.
- Change: Added a minimal GObject runtime: type registry (`g_type_register_static`, `g_type_class_ref`, `g_type_class_peek_parent`), `G_DEFINE_TYPE`/`G_DEFINE_TYPE_WITH_PRIVATE`/`G_DEFINE_QUARK` macros, per-object qdata, properties (`GParamSpec`, `g_object_class_install_property`, `g_object_new`/`get`/`set`/`notify` with `set_property`/`get_property` vfuncs), `GValue` accessors, and signal registration/dispatch (`g_signal_new`, `g_signal_connect`, `g_signal_emit`, `g_signal_emit_by_name`, disconnect helpers). GTK widget `destroy`/`clicked` signals now use the generic dispatcher; the widget-local callback table was removed.
- Tests: `PASS kernel-gtk3` in QEMU (window destroy reaches `gtk_main_quit` through the generic signal system); host CTest 16/16.

## Cross-Compiler Shared Library Support (`tools/build-trueunix-sysroot.sh`)

- Upstream: the True Unix `i386-trueunix-cc` wrapper always linked executables with `crt0.o` and `linker.ld`, so Meson/autotools library targets (`-shared`) could not be built through it.
- Change: the wrapper now recognizes `-shared` and links ET_DYN shared objects with `ld.lld -shared` (no `crt0.o`, no executable linker script), and forwards `-Wl,` options to the linker as separate arguments.
- Tests: rebuilt `libutest.so` through `i386-trueunix-cc -shared -Wl,-soname,libutest.so -Wl,--hash-style,sysv` and ran `tests/kernel/run-qemu-dlopen-test.sh`: `PASS kernel-elf-dlopen` in QEMU.

## True Unix GIO, GKeyFile, GdkPixbuf, and GDK/GTK Type Extensions (`os/user/libglib_trueunix.c`, `os/user/libgdkpixbuf_trueunix.c`, `os/user/libgtk3_trueunix.c`)

- Upstream: V7/x86 had no GIO, GdkPixbuf, or GTK+ type hierarchy.
- Change: Added a GIO subset (`GFile`, `GFileInfo`, `GFileInputStream`/`GFileOutputStream`, `GFileMonitor`, `GSettings` + schema stubs, `GTask`, `GAppInfo`, `GInitable`), GLib `GKeyFile`, `GDir`, `GChecksum` (FNV-1a), no-match `GRegex` stubs, a minimal `GMarkup` parser, a GdkPixbuf bring-up library (`libgdk-pixbuf-2.0.a`, `gdk-pixbuf-2.0.pc`) with in-memory RGB/RGBA buffers, scaling, compositing, and a PPM (P6) loader, and GDK/GTK type extensions (`GdkScreen`, `GdkRGBA`, `GdkMonitor`, `GtkStyleContext`, `GtkStateFlags`, `GtkIconTheme`, `GtkCssProvider`, ...). Added `libintl.h`, `X11/Xatom.h`, `math.h`, `locale.h`, `langinfo.h`, `dirent.h` (over V7 directory entries), `access()`, `mkdir()`, and `rename()` to the True Unix libc, and `iso-codes.pc`.
- Tests: `PASS kernel-glib-cairo` and `PASS kernel-gtk3` in QEMU (no regression); host CTest 16/16. `./tools/build-mate-upstream.sh --module mate-desktop` now passes Meson configure and compiles `mate-dconf.c`; remaining failures are in `mate-bg.c`/`mate-bg-crossfade.c` (GDK window, X11 property, and cairo region surfaces).

## GDK Window/Property Subset, GSource Wrappers, and Extended GTK Types (`os/user/libgtk3_trueunix.c`, `os/user/libx11_trueunix.c`, `os/user/libcairo_trueunix.c`, `os/user/libglib_trueunix.c`)

- Upstream: V7/x86 had no Xlib property API, GDK window objects, GSource, or cairo regions.
- Change: Added Xlib property/pixmap/server helpers (`XChangeProperty`, `XGetWindowProperty`, `XInternAtoms`, `XCreatePixmap`, `XGetGeometry`, `XGrabServer`/`XUngrabServer`, `XKillClient`, `XFree`, `Screen` type with `RootWindow`/`DefaultDepth`/`WidthOfScreen`/`HeightOfScreen` macros); GDK `GdkWindow`/`GdkMonitor`/`GdkDrawingContext` objects with monitor geometry, visible-region and draw-frame support plus `gdk_x11_*` helpers and `GDK_*_XID`/`GDK_*_XDISPLAY` macros; `GSource` wrappers (`g_timeout_source_new`, `g_source_set_callback`/`attach`/`unref`), `GHashTableIter`, `GStrv` auto-cleanup, `CLAMP`, pointer conversion macros and `GFreeFunc` in GLib; `cairo_region_t`, scaling/operator/`paint_with_alpha` helpers and xlib surface accessors; `libc` civil-time (`localtime`/`gmtime`/`mktime`/`abs`) and `scandir`/`alphasort`. `gtk+-3.0.pc` now requires `gdk-pixbuf-2.0`, and the PPM loader parses headers without `sscanf`.
- Tests: `PASS kernel-gtk3`, `PASS kernel-glib-cairo`, `PASS kernel-af-inet` in QEMU; host CTest 16/16. `mate-desktop` now compiles all library sources except `mate-image-menu-item.c` and `mate-rr.c`.

## GObject Type Macros, GDK X11 Events, and mate-desktop Bring-Up (`os/user/sysroot/include/glib-2.0/glib-object.h`, `os/user/libx11_trueunix.c`, `os/user/libgtk3_trueunix.c`)

- Upstream: V7/x86 had no GObject type definition macros, GDK filter/event API, or Xlib atom interning.
- Change: added `G_DEFINE_TYPE_WITH_CODE`, `G_ADD_PRIVATE` (bounded 512-byte private block), `G_IMPLEMENT_INTERFACE`, `G_DEFINE_BOXED_TYPE`, `GObjectConstructParam`, and GObject `constructor`/`dispose` members; GDK `GdkFilterReturn`/`GdkXEvent`, window filter and event-mask functions, `XPropertyEvent`, `XInternAtom`, and `X11/Xproto.h`; GTK `GtkAllocation`/`GtkRequisition`/`GtkBorder`/`GtkPackDirection`/`GtkTextDirection`, allocation, HSV conversion, and label markup helpers; `GHashTableIter`, `GOnce`, `GSource` wrappers, `GStrv` cleanup, and `scandir` in the True Unix libc.
- Tests: `PASS kernel-gtk3` and `PASS kernel-glib-cairo` in QEMU; host CTest 16/16. `mate-desktop` now compiles every library source except `mate-image-menu-item.c`.

## GObject-Based GTK Widget Hierarchy (`os/user/sysroot/include/gtk-3.0/gtk/gtk.h`, `os/user/libgtk3_trueunix.c`)

- Upstream: V7/x86 had no GTK widget hierarchy.
- Change: `GtkWidget` is now a `GObject` instance defined in the public header with `GtkWidgetClass`, `GtkContainerClass`, and `GtkMenuItemClass` vtables; registered GTK base types (`GtkWidgetBase`, `GtkContainerBase`, `GtkMenuItemBase`, `GtkMenuBarBase`) with default vfuncs, and added widget allocation/preferred-size/parent/visibility helpers used by upstream mate-desktop.
- Tests: `PASS kernel-gtk3` and `PASS kernel-glib-cairo` in QEMU; host CTest 16/16. `mate-image-menu-item.c` now compiles.

## GTK Dialog/Image/Button Surface and GDK Event Types (`os/user/sysroot/include/gtk-3.0/gtk/gtk.h`, `os/user/sysroot/include/gtk-3.0/gdk/gdk.h`, `os/user/libgtk3_trueunix.c`)

- Upstream: V7/x86 had no GTK dialog/image/button widgets or GDK event types.
- Change: Added `GtkDialog`/`GtkImage`/`GtkButton`/`GtkBuilder`/`GtkBuildable`/`GtkBindingSet` aliases with `GtkDialogClass`/`GtkBoxClass` and registered `GtkDialogBase`/`GtkBoxBase` types; `GtkResponseType`, `GtkDirectionType`, `GtkIconSize`; dialog content/run/action helpers, `gtk_button_new_with_mnemonic`, `gtk_button_set_image`, `gtk_image_new_from_icon_name`, widget allocated-size/focus/show/window/realize/allocation setters, style-context class/focus render, binding-set helpers; GDK `GdkEventButton`/`GdkEventKey`/`GdkEventMotion`/`GdkEventGrabBroken` aliases, `GdkWindowAttr` + `gdk_window_new`, event masks, `GDK_WA_X/Y`, `GDK_TYPE_MONITOR`, cursor/keysym constants (`gdkkeysyms.h`), device/seat/monitor accessors; `atk/atk.h`; and gio sub-headers (`gsettings`, `gfile`, `gdbus`, ...).
- Tests: `PASS kernel-gtk3` and `PASS kernel-glib-cairo` in QEMU; host CTest 16/16.

## Process-model fixes from the process audit (`os/kernel/sys/sys1.c`, `os/kernel/h/file.h`)

- Upstream: V7 `getxfile()`/`setregs()` in `sys1.c` and `struct file` in `h/file.h`; pristine `kernel/` untouched.
- Change 1 (`setregs()`, `os/kernel/sys/sys1.c`): caught signal dispositions are now reset across `exec` using `*rp != 1` instead of `(*rp & 1) == 0`. V7 stored `1` for `SIG_IGN` and used the low pointer bit as an ignore marker; compilers that place a handler on an odd address (observed with Clang `-Os`: `caught_handler` at `0x204b`) were misclassified as ignored and kept active across `exec`, so a later signal jumped into the replaced image and faulted (`** SIGNAL 11 **`) instead of taking the default action. Ignored dispositions (`1`) are still preserved.
- Change 2 (`struct file.f_count`, `os/kernel/h/file.h`): widened `f_count` from `char` to `short`. The V7 `char` reference count wrapped at 128 shared references; a process that forked 127 children sharing stdin/stdout/stderr overflowed every inherited file reference, so the first child exits closed the family's console file structures (`closef()` saw a non-positive count) and the parent's subsequent writes disappeared. Struct size and the offset of `f_inode` on IA-32 are unchanged. `os/kernel/h/file.h` is shared Filesystem/Networking ownership; the change is a one-field type widening flagged in the PR.
- Classification: behavioural correctness fixes (historical V7 behaviour changed only for these two defects).
- Tests: `tests/process/run-qemu-process-tests.sh` (QEMU IA-32, `fork_wait`, `exec`, `table`): `exec` fails on the pre-fix kernel with `** SIGNAL 11 **` and `exec must reset caught SIGTERM handler to default`; `table` fails on the pre-fix kernel with the parent's stdout lost after a 127-child fork burst and passes with `TABLE_STDOUT_ALIVE`. All 7 process QEMU cases pass after both fixes.
## Path validation: trailing slash and chroot confinement (`os/kernel/sys/nami.c`) — issue #54

- Upstream: V7 `namei()` treated `a/file/` like `a/file` and allowed `..` to climb out of a `chroot()` root through the underlying directory's parent.
- Change: `namei()` now records whether the path ended with a slash and returns `ENOTDIR` unless the resolved inode is a directory (also refusing creation through a trailing slash and unlink of a non-directory with a trailing slash). When the component `..` is matched in the process root (`u_rdir` when set, otherwise `rootdir`), resolution stays at that root instead of following the parent entry.
- Tests: `tests/security/run-qemu-security-acceptance.sh` in QEMU i386 — `open("/etc/passwd/")` and `creat("/tmp/sec_newslash/")` return `ENOTDIR`; a chrooted UID 1050 process gets `ENOENT` for `/../etc/passwd`, `../etc/passwd`, `/../../etc/passwd`, `../../etc/passwd`, while `/marker` inside the jail is readable.

## `mknod` requires super-user (`os/kernel/sys/sys2.c`) — issue #54

- Upstream: V7 `mknod()` wrapped only `namei()` in `if(suser())`, so a non-root caller skipped lookup and still called `maknode()` using the stale `u.u_pdir`.
- Change: `mknod()` returns `EPERM` via `suser()` before any lookup or inode creation.
- Tests: QEMU guest acceptance — UID 1050 `mknod("/tmp/sec_evil_node", 020666, 0)` returns `EPERM` and creates no file.

## Raw block devices are root-only (`os/kernel/sys/fio.c`) — issue #54

- Upstream: V7 `openi()` opened block devices solely on the device node's mode bits, and the reference image's `/dev/hd*` nodes are world-readable/writable.
- Change: `openi()` requires `suser()` for `IFBLK`/`IFMPB`, so raw-disk access cannot bypass filesystem permissions.
- Tests: QEMU guest acceptance — UID 1050 `open("/dev/hd0a")` and `open("/dev/hd0e")` return `EPERM`.

## `/dev/mem` and `/dev/kmem` are root-only (`os/kernel/dev/mem.c`) — issue #54

- Upstream: V7 `mmread()`/`mmwrite()` checked only the device node permissions for physical/kernel memory; the reference image has `0664` nodes.
- Change: with the node mode changed to `0666` as a test fixture, both routines still require `suser()` for minor 0/1 and leave minor 2 (`/dev/null`) usable by all.
- Tests: QEMU guest acceptance — UID 1050 opens `/dev/mem` and `/dev/kmem` (after root chmod 0666) and gets `EPERM` on read/write.

## V7 `chroot` syscall wrapper (`os/user/v7_syscalls.S`, `os/user/include/v7_sys.h`)

- Upstream: the ReUnix V7 runtime exposed `v7_mount`/`v7_umount` but no `v7_chroot` wrapper.
- Change: added `v7_chroot` (syscall 61) for the security acceptance tests. No other ABI changes.
- Tests: linked and exercised by `tests/security/sec_acceptance.c` in QEMU.

## Authenticated login, shadow passwords and session drop (`user/commands/`, `os/user/v7_auth.c`)

- Upstream: no historical source file was modified. The historical V7/x86
  image originally reached a single-user root shell reading `/.profile` and
  auto-launched the UDE desktop as root from `/.profile`/`/etc/rc`.
- Downstream image/startup behavior changes:
  - `/.profile` now prepares `/usr`, `/etc/shadow` (`0600`), `/root` and
    `/home/*`, then `exec`s the ReUnix C11 `/etc/getty console` instead of
    launching `/usr/bin/ude` as root. `/etc/rc` no longer auto-launches UDE.
  - The image installs ReUnix C11 `/bin/login`, `/bin/getty` (`/etc/getty`),
    setuid-root `/bin/passwd`, and `/bin/logout`, replacing the historical
    `/bin/login`, `/etc/getty`, and `/bin/passwd` binaries shipped in the
    base image. The historical commands in `utils/` remain untouched.
  - `/etc/passwd` now marks passwords `x`; `/etc/shadow` stores
    PBKDF2-HMAC-SHA256 `$r1$5000$<salthex>$<hashhex>` hashes (replacing the
    earlier `$5$salt$sha256(salt:password)` bring-up format). Root's home is
    `/root` so the login shell does not execute the boot `/.profile`.
  - `/dev/null` is recreated as mode `0666` (the base image had `0664`), so a
    non-root login shell can redirect to `/dev/null`.
  - Non-root sessions run with the account's UID/GID and primary group;
    `/home/<user>` is mode `0700` and owned by that user. `useradd`/`userdel`
    now maintain `/etc/shadow` alongside `/etc/passwd`; new accounts are
    locked until root runs `passwd name`.
  - Single-user mode is selected by creating `/etc/single-user` before boot;
    `getty` then execs a root shell without authentication.
- Classification: downstream image/startup and new userland implementation;
  historical sources under `kernel/`, `userland/`, `utils/`, `shell/` and
  `vendor/` remain unchanged.
- Tests and regression results: host `ctest` (`reunix-auth`,
  `reunix-accounts`), `tests/auth/run-qemu-auth-acceptance.sh` (authenticated
  login/logout, UID/GID drop, shadow/passwd protection, password change,
  single-user marker), and the existing
  `tests/security/run-qemu-security-acceptance.sh` suite.

## Memory Management Hardening and Measurement (`os/kernel/sys/{machdep,malloc,utab,sys_mmap}.c`, `include/reunix/mem_discovery.h`, `user/commands/vmstat.c`, `system-monitor/backends/memory_backend.c`)

- Upstream: V7/x86 had a fixed `malloc`/`mfree` extent map with no bounds checking, no E820 discovery, no `mmap`, and no memory telemetry; the ReUnix V7 baseline reported memory in truncated MiB.
- Change:
  - `include/reunix/mem_discovery.h`: reserve spans are clipped in 64-bit arithmetic, adjacent usable spans are merged, and `usable_pages` only counts pages that are actually stored as regions (so usable accounting always equals the sum of the regions handed to `coremap`).
  - `os/kernel/sys/machdep.c`: boot banner now prints exact KiB (`detected=`, `usable=`, `reserved=`) instead of floor-truncated MiB; the kernel panics when E820 yields no usable pages.
  - `os/kernel/sys/malloc.c`: `malloc`/`mfree` bound their walks to `CMAPSIZ`/`SMAPSIZ` and reject zero/overflowing free ranges; insertion fails safely if a map is full instead of overwriting past the map.
  - `os/kernel/sys/utab.c`: `physaddr()` checks that the page-directory and page-table present bits are set; added `extra_pt_ensure()` so `mmap()` pre-allocates the extra page tables it needs and returns `ENOMEM` instead of installing an unmapped mapping.
  - `os/kernel/sys/sys_mmap.c`: calls `extra_pt_ensure()` before allocating mapping pages.
  - `user/commands/vmstat.c`: reports `detected`, `reserved`, `usable`, `free` and `allocated` from `REUNIX_FB_IOCTL_GET_MEM_INFO` instead of treating detected RAM as total.
  - `system-monitor/backends/memory_backend.c`: total/used/free now come from the kernel's usable/free/used_pages fields (matching `vmstat` and UDE); detected-minus-usable is reported as kernel/reserved.
- Tests: host CTest `reunix-allocator-invariants` and `reunix-mem-discovery-invariants`; QEMU `tests/memory/run-qemu-memory-matrix.sh` (16, 32, 128, 512, 1024, 4096 MiB); `tools/test-boot.sh` and `tests/kernel/run-qemu-mmap-test.sh` still pass.

## Directory removal bookkeeping with protected dot entries (`os/kernel/sys/sys4.c`, `os/kernel/sys/sys2.c`)

- Upstream: `unlink()` in V7 `sys4.c` and `link()` in V7 `sys2.c`; pristine `kernel/` untouched.
- Change: ReUnix's issue #54 guard refuses `unlink(".")` and `unlink("..")`. V7 `rmdir(1)` (historical `utils/rmdir.c`, unchanged) removes `name/..`, `name/.`, then `name`; with the guard the first two fail and the last call left the directory inode and its data block allocated and the parent link count high. `unlink()` now, after removing an empty directory entry, checks for a `..` entry pointing at the parent, decrements the parent link count, sets the directory link count to zero so `iput()` truncates and frees the inode, and keeps the guard on explicit dot unlinks. Non-root directory `unlink()` and `link()` now set `EPERM` instead of returning success without doing anything.
- Classification: behavioral (restores the observable V7 `rmdir` result while preserving ReUnix's tree-protection rule; adds explicit error codes for denied directory link/unlink).
- Tests: `tests/filesystem/run-qemu-fs-tests.sh` checks `rmdir` releases the directory inode and block (`icheck` files 252 -> 251, free blocks restored), and guest `fs_probe` `test_dir_removal` verifies parent link count, inode/block release, non-root `EPERM` for directory unlink/link, and `EEXIST` for non-empty directories. Existing `tests/kernel/run-qemu-security-tests.sh` still passes.
## Kernel-core audit fixes (os/kernel/conf/mch.S, sys/{main,prf,trap}.c) — 2026-12-25

- Upstream: V7/x86 `mch.s` `copyin`/`copyout`, `main.c` init, `prf.c` `panic`/`printf`, `trap.c` kernel-trap diagnostic.
- Changes:
  - `mch.S:copyin()/copyout()` now copy exactly the requested byte count (byte loop) instead of only `count/4` dwords, and guard `count == 0` so the `loop` instruction cannot wrap to 2^32 iterations. This fixes the 6-byte `struct tc` `TIOCSETC`/`TIOCGETC` ioctl path (`dev/tty.c`) which previously left bytes 4-5 of the user buffer unmodified/uncopied.
  - `mch.S`: added `halt()` (`cli; hlt` loop). `prf.c:panic()` now prints the current pid/comm, still syncs with `update()`, prints `panic: halted`, and calls `halt()` instead of re-entering `idle()` with interrupts enabled. `kputchar()` COM1 waits are bounded (`uart_wait`) to avoid an unbounded hang if the UART is not ready.
  - `trap.c`: kernel-mode trap diagnostics no longer print a nonexistent user `esp` or the unsaved `ebp`; they print `esi/edi`, `cs`, and keep the existing register/CR/eip dump before `panic("trap")`.
  - `main.c`: `iget()` results for the root inode and current directory are checked and `panic("root inode")`/`panic("root cdir")` instead of dereferencing NULL; added `REUNIX_ROOTFS_OK` after the root filesystem is mounted and `REUNIX_INIT_OK` when process 1 is created.
  - `kproto.h`: declared `halt()`.
- Classification: behavioral kernel fixes (byte-exact user copy, panic halt) plus diagnostics/init checks.
- Tests: `tests/kernel/run-qemu-kcore-test.sh` (PASS: 6-byte tty copy round-trip, EFAULT on bad user pointer, EINVAL for invalid syscall, signal delivery, divide error/SIGFPT, #UD/SIGINS, #PF/SIGSEG, #GP/SIGBUS); `tests/kernel/run-qemu-panic-test.sh` (PASS: NMI -> register/CR dump, `trap type 2`, `panic: trap`, `panic: halted`); `tools/test-boot.sh` now requires `REUNIX_ROOTFS_OK` and `REUNIX_INIT_OK`; host CTest 34/34; provenance check OK.
- Provenance audit: `docs/KERNEL_ARCHITECTURE.md` §1 lists the files tagged `v7x86-modified` whose headers lack the Nordier notice; no historical header text was altered (attribution remains anchored by `vendor/v7x86/FILE_ORIGIN.tsv` and `MANIFEST.sha256`).
## PTY Master Write vs. Closed Peer (`os/kernel/reunix/pty.c`)

- Upstream: V7/x86 had no pseudo-terminal driver; ReUnix's driver returned `EIO` for a slave write when the master was closed, but only checked the peer for the slave side.
- Change: `ptywrite()` now returns `EIO` whenever the peer side is not open (`*peer_open == 0`), before and while draining the 1 KiB queue. Previously a master write with no slave open filled the buffer and slept forever.
- Tests: `tests/drivers/run-qemu-drv-pty.sh` (`master_no_slave` case: `write=-1 errno=5`); existing `tests/kernel/run-qemu-pty-test.sh` still passes (`PASS kernel-pty`).

## Driver-Level QEMU Test Suite (`tests/drivers/`)

- Upstream: V7/x86 had no driver-level regression tests.
- Change: Added `tests/drivers/` with guest tests and headless QEMU runners for `/dev/fb0` (geometry, blit, 32-bit pixel format via QMP screendump, pointer validation, tick timing), `/dev/kbd` (QMP `send-key` scancode/ASCII/modifier decoding), `/dev/mouse` (QMP motion, buttons, IntelliMouse wheel), RTC (fixed-date boot epoch), serial/ATA disk errors (`/dev/rmd0`, `/dev/hd0`, `/dev/rhd0a`), console separation (`/dev/console` VGA text buffer vs `/dev/sr0` serial), and PTY (ioctls, data flow, EOF, peer-closed EIO). `tests/run-tests.sh` qemu tier now also discovers `tests/drivers/run-qemu-*.sh`.
- Tests: `sh tests/drivers/run-driver-tests.sh` → `PASS=7 FAIL=0 BLOCKED=0`; host CTest 37/37. Driver status is recorded in `docs/DRIVER_SUPPORT.md`.
## Networking clock hook and linker layout (`os/kernel/sys/{clock,main}.c`, `os/kernel/linker.ld`)

- Upstream: V7/x86 had no network stack, no millisecond clock source for
  retransmission timers, and the linker placed `mch.o` data after all C text.
- Change: `clock()` now calls `net_clock_tick()` on every tick to advance the
  networking millisecond counter (issue #53); `main()` calls `net_kernel_init()`
  after `reunix_protect_init()`; `os/kernel/linker.ld` places `mch.o` sections
  first so the V7/x86 real-mode PC16 relocations stay in range as kernel text
  grows. V7 scheduler, clock interrupt semantics, and callout handling are
  otherwise unchanged.
- Tests: host CTest `reunix-net-protocol-test`; QEMU
  `tests/networking/run-qemu-net-nic-test.sh` and
  `tests/networking/run-qemu-net-inbound-test.sh`; `tests/kernel/run-qemu-inet-test.sh`;
  full `ctest` 38/38.

## POSIX conformance remediation — phase 2 (os/kernel, os/user, user/commands) — 2026-12-26

- Upstream: V7/x86 kernel sources (`sys/nami.c`, `sys/rdwri.c`, `sys/sys_poll.c`,
  `sys/sys_mmap.c`, `sys/sysent.c`, `sys/trap.c`, `sys/sig.c`, `sys/slp.c`,
  `sys/sys1.c`, `sys/iget.c`, `dev/tty.c`, `h/{proc,user,inode,stat,tty}.h`),
  plus ReUnix userland (`os/user/posix_shim.c`, `os/user/v7_syscalls.S`,
  `os/user/sysroot/include/*`).
- Changes:
  - `sys/nami.c`: added symbolic-link (`IFLNK`) traversal with target+remainder
    path splicing, `namei_nofollow`, and an 8-level `ELOOP` guard. Directory
    lookup semantics for ordinary paths are unchanged.
  - `sys/rdwri.c`: `writei()` updates `i_size` for `IFLNK` inodes as it does for
    `IFREG`/`IFDIR`.
  - `sys/iget.c`: `itrunc()` frees data blocks for `IFLNK` inodes.
  - `sys/sys_poll.c`: V7 pipe readiness checks `i_count < 2` (peer closed)
    instead of testing the file's own `FWRITE` flag, which made the read end
    report `POLLIN` forever.
  - `h/proc.h`, `h/user.h`, `sys/slp.c`, `sys/sig.c`, `sys/sys1.c`:
    added `p_sess` session id and `u_sigmask` blocked-signal mask; `issig()`
    skips masked signals; `exit()` releases fcntl locks.
  - `dev/tty.c`, `h/tty.h`: added `TIOCGPGRP`/`TIOCSPGRP` foreground process
    group ioctls on the existing `tty.t_pgrp` field.
  - `sys/sysent.c`, `sys/trap.c`: syscall table extended to 128 entries and
    dispatch mask widened from `077` to `0177`; new POSIX syscalls 64-72
    (`getpgrp`, `setpgid`, `setsid`, `sigprocmask`, `fcntl`, `symlink`,
    `ipccall`, `readlink`, `lstat`). Existing V7 call numbers are unchanged.
  - `os/kernel/reunix/posix_ext.c`: new C11 implementation of the above
    syscalls, whole-file advisory record locks, and SysV IPC (shm/msg/sem).
  - `sys/sys_mmap.c`: exported `mmap_attach_phys`/`mmap_detach_phys` for
    SysV `shmat`/`shmdt` mappings that are freed by `shmctl(IPC_RMID)`.
  - `user/commands/{env,locale,getconf,mkfifo,grep,od}.c`: new clean-room C11
    utilities installed on `/usr/bin`; the historical V7 binaries in `/bin` are
    untouched.
  - `h/inode.h`, `h/stat.h`: new `IFIFO`/`IFLNK` mode types in the unused
    V7 mode space.
- Classification: behavioral kernel extensions and new userland; pristine
  historical sources under `kernel/`, `userland/`, `utils/`, `shell/`, and
  `vendor/` are unchanged.
- Tests: `tests/conformance/runner/run-conformance.sh --no-build --baseline
  docs/evidence/posix-conformance/results.json` in the QEMU guest (PASS 115,
  FAIL 11, UNSUPPORTED 1, 0 regressions; baseline 85/18/24); host `ctest`
  41/41; ad-hoc guest round-trip for symlink traversal, SysV shm across fork,
  msg send/receive, semaphore ops and select (all pass).

## 2026-12-26 — W5 system services and hardware infrastructure (REUN-50)

- Scope: C11-modernized kernel (`os/kernel/`) and new ReUnix userland
  (`os/user/`); pristine historical sources under `kernel/`, `userland/`,
  `utils/`, `shell/` and `vendor/` are unchanged.
- `h/user.h`: added `u_rlim_nofile`, `u_rlim_nproc`, `u_rlim_fsize` to
  `struct user` (inherited across `fork`).
- `sys/fio.c`: `ufalloc()` stops at the per-process `RLIMIT_NOFILE` when set
  (default remains `NOFILE` = 20).
- `sys/sys1.c`: `fork()` returns `EAGAIN` when the per-process
  `RLIMIT_NPROC` is set and reached (0 keeps historical root exemption and
  `MAXUPRC`).
- `sys/sys2.c`: `rdwr()` enforces `RLIMIT_FSIZE` on regular files (clamped
  partial write, `EFBIG` past the limit, accurate returned byte count).
- `sys/sysent.c`: syscall 73 (`sys_w5sys`) added for device inventory,
  ACPI platform poweroff/reset and resource-limit get/set, plus live process
  count. Existing V7 call numbers are unchanged.
- `conf/c.c`: new character devices `pcaudio` (major 12) and `lp` (major 13);
  historical majors 0–11 unchanged.
- `reunix/dev_fb.c`: exported `fb_present()` (uses the existing Bochs VGA
  probe) for the device inventory.
- `reunix/dev_pcaudio.c`, `reunix/dev_lp.c`, `reunix/w5_svc.c`: new drivers
  and syscall implementation.
- `os/user/v7_syscalls.S`, `v7_sys.h`: stubs for syscall 73, `stime` (25) and
  `sync` (36) for ReUnix userland.
- `os/user/posix_shim.c`: `getrlimit`/`setrlimit` now call syscall 73 instead
  of returning constants.
- New userland commands installed in `/usr/bin`: `usvc` (service supervisor
  with `/etc/usvc.conf` dependencies, restart policies and supervision),
  `syslogd`, `logger`, `devmgr`, `mountmgr`, `netcfg`, `ntpdate`, `audioctl`,
  `lpr`, `lpq`, `lprm`, `lpd`, `ulimit`, `poweroff`, `w5probe`, `svctest`.
- Tests: `tests/kernel/run-qemu-w5-{core,supervisor,boot,net-time}-test.sh`
  (new, all PASS in QEMU); `kernel-os-services` PASS (legacy `usvc run` kept);
  host `ctest` unchanged.

## Research Unix V10 userland integration (`v0.2.0-v10`)

- Upstream source: `Alhadis/Research-Unix-v10` commit
  `59b9cdae24725c9832d4ff615cf22507d26796f3`, `v10/cmd/*.c` (41 commands);
  pristine copies preserved verbatim under `vendor/research-unix-v10/v10/cmd/`
  with `vendor/research-unix-v10/v10/MANIFEST.sha256`.
- Downstream build: `tools/build-v10-userland.sh` compiles the unmodified V10
  sources for IA-32 against the ReUnix V7 runtime and the new
  `os/user/v10_userland_shim.c`; installed in `/usr/bin` by
  `tools/build-reunix-image.sh`.
- Runtime additions (new ReUnix code, not historical V7 source): stdio
  one-character pushback (`FILE.unget`, `ungetc`) in `os/user/v7_libc.c`
  (now also sets `unget` on `fopen`), `v7_sync` syscall wrapper
  (`os/user/v7_syscalls.S`), and compatibility helpers (`fileno`, `freopen`,
  `getopt`, `getwd`, `sprintf`, `putc`, `rewind`, `cfree`, `signal`, `system`,
  `execvp`, `nice`, `sleep`, `sync`, `mknod`, `ttyname`, `atof`,
  `srand`/`nrand`/`frand`, `sys_errlist`).
- UDE startup: `os/user/ude_main.c` boot splash reduced from 21 full-screen
  redraws with 12 ms sleeps to 4 redraws with no delay (boot-to-UDE marker
  3.19 s -> 1.93 s in QEMU).
- Tests: host `ctest` 42/42; QEMU guest smoke tests with the 41 V10 commands
  (see `docs/evidence/reunix-original-v10.md`).

## User-space pthreads and thread preemption timer (POSIX phase 3)

- Historical files changed: `os/kernel/h/user.h`, `os/kernel/sys/clock.c`,
  `os/kernel/sys/sig.c`, `os/kernel/sys/sys1.c`, `os/kernel/sys/sysent.c`.
  All V7 kernel changes are additive ReUnix extensions; pristine upstream
  copies remain under `vendor/`.
- `user.h`: added `u_thread_slice` and `u_thread_ticks` for the per-process
  user-thread timer. No existing field offsets changed.
- `clock.c`: when a process armed the timer (syscall 74) and is running in
  user mode, the tick countdown delivers SIGUSR1 (16) each slice and sets
  `runrun`, so the existing IRQ-return path runs `issig()`/`psig()` and hands
  control to the user-space thread scheduler. Slice 0 disarms it.
- `sig.c`: signal 16 keeps its handler installed after delivery (only the
  thread preemption signal, like SIGINS/SIGTRC) so the scheduler handler does
  not need to re-arm inside asynchronous signal context.
- `sys1.c` (`setregs`): reset the thread timer on `exec`.
- `sysent.c`: added syscall 73 comma and syscall 74 `sys_thrtick`
  (`os/kernel/sys/sys_thrtick.c`, new ReUnix file).
- Reason: the V7 track had no user-space thread support and
  `threads.pthread_create` failed with ENOSYS. The new timer lets the
  setjmp/longjmp thread layer preempt CPU-bound threads in addition to
  cooperative yields in mutex/cond operations.
- Tests: `ctest` 44/44; `tests/kernel/run-qemu-thread-test.sh` PASS; POSIX
  conformance 117 PASS / 11 FAIL (unchanged authentic V7 shell gaps) /
  0 UNSUPPORTED including `threads.pthread_create` and the new
  `threads.pthread_preempt` probe.

## V7/UDE input queue delivers individual pointer moves

- Historical files changed: none. Downstream device behaviour in
  `os/kernel/reunix/dev_input.c` (ReUnix code, not historical V7 source).
- Changed functions: `mouse_queue_push` in `os/kernel/reunix/dev_input.c`.
- Original behaviour: every queued move was folded into the previous queue
  entry while the button mask matched, so a burst of relative motion collapsed
  into one large delta.
- New behaviour: moves are queued individually and only folded into the newest
  entry when the ring is full, so the consumer sees the same path the device
  reported and screen-edge clamping stays exact.
- Reason: the collapsing turned a re-home sequence (large negative delta
  followed by the target delta) into one clamped jump that left the pointer at
  the wrong position, which broke pointer accuracy in the UDE end-to-end
  pointer checks.
- Tests: host `ctest` 44/44; `tests/e2e/run-e2e-v10.sh` 29/29 PASS on a branch
  built image (`docs/evidence/e2e/v10.checks.tsv`).
## GSettings schema database in the glib shim (glib shim bring-up)

- Upstream source: GLib/GSettings (`gsettings-schema-db`, `gschema.xsd`), used only as behavioral reference; the ReUnix implementation is a small local schema database, not the real GLib one.
- Change: added `include/reunix/trueunix_glib.h` and `os/user/gsettings_schema_db.c` (work-in-progress in this tree; the live implementation is maintained in the modern-ude worktree).
- Changed functions: none in historical V7 code. New functions in the ReUnix user shim:
  - `g_settings_schema_scan_all()` scans `/usr/share/glib-2.0/schemas/*.xml` (V7-safe short filenames such as `marco.xml`) and populates an in-memory `struct _GSettingsSchema` with key names and typed defaults.
  - `g_settings_schema_list_keys()` now returns the real key list (including `workspace-names`) instead of an empty list.
  - `g_settings_schema_get_key_default()`, `g_settings_schema_key_is_boolean()`, `g_settings_schema_key_is_string()` return schema defaults/types so `g_settings_get_*` implementations can serve defaults before any user value is written.
- Classification: behavioral extension to the ReUnix glib shim (not a historical change). The historical V7 source is untouched; this is plumbing for the MATE bring-up.
- Original and new behavior: before this change, `g_settings_schema_list_keys()` returned an empty list, so marco's `init_workspace_names()` never initialized `workspace_names[]` and `meta_prefs_get_workspace_name()` asserted `workspace_names[i] != NULL`. After this change, the installed `marco.xml` schema is parsed and marco initialises workspace names from the schema default (`Workspace 1|Workspace 2|Workspace 3|Workspace 4`).
- Why an adapter was insufficient: marco calls `g_settings_schema_list_keys()` directly and uses the result to size/init an array; a per-call fake default cannot unblock that initialization path without replicating the schema/keys model.
- Tests and regression results: the marco regression test (`tests/kernel/run-qemu-marco-test.sh`) installs `tests/kernel/marco.gschema.xml` as `/usr/share/glib-2.0/schemas/marco.xml` and asserts marco survives under X without the `workspace_names` assertion. Live verification is performed in the modern-ude worktree QEMU harness.

## `v7fs_tool` `mkdir` command

- Upstream source: none (V7 userland had no convenient host-side recursive directory creation tool for image population).
- Change: added `static int cmd_mkdir(...)` and the corresponding `main()` dispatch to `src/tools/v7fs_tool.c`, plus usage text.
- Classification: downstream tool addition; the V7 filesystem format and `v7fs_tool` file-writing logic are preserved.
- Original and new behavior: `v7fs_tool` can now create zero-to-many leading directories for a path component-by-component (each component truncated to the V7 `DIRSIZ` limit) before writing a file, which is used by the marco harness to create `/usr/share/glib-2.0/schemas/` and theme directories.
- Tests and regression results: host compile check; used by `tests/kernel/run-qemu-marco-test.sh` to prepare the test image.

## marco regression test (`tests/kernel/run-qemu-marco-test.sh`)

- Upstream source: none (new ReUnix test).
- Change: added `tests/kernel/run-qemu-marco-test.sh`, `tests/kernel/marco.gschema.xml`, and `tests/kernel/theme-1.xml`.
- Classification: new test + new test fixtures; no historical source change.
- Original and new behavior: the test builds the host tools, prepares a V7 image with a V7-safe marco GSettings schema and theme XML, installs the loader/Xorg/marco/lib set, boots QEMU, and asserts that marco survives under the ReUnix X server without SIGSEGV or the `workspace_names` assertion and that a `marco` process is visible in guest `ps`.
- Tests and regression results: the test is the regression gate for the marco bring-up. It must PASS before the workspace-names fix can be considered landed in this tree.

## marco GSettings schema fixture (`tests/kernel/marco.gschema.xml`)

- Upstream source: reference for the `org.mate.marco` schema structure; the installed file is a minimal V7-safe subset.
- Change: new file, installed by the marco regression test as `/usr/share/glib-2.0/schemas/marco.xml`.
- Classification: new test fixture; downstream behavior only.
- Original and new behavior: provides the `workspace-names` default that marco's `init_workspace_names()` consumes. The V7-safe short filename (`marco.xml`) is required because V7 limits every path component to 14 characters.
- Tests and regression results: exercised by `tests/kernel/run-qemu-marco-test.sh`.

## metacity theme fixture (`tests/kernel/theme-1.xml`)

- Upstream source: metacity theme XML format used by marco's theme parser; the installed file is a minimal subset.
- Change: new file, installed by the marco regression test as `/usr/share/themes/CLEARL/met-1/theme-1.xml`.
- Classification: new test fixture; downstream behavior only.
- Original and new behavior: exercises marco's theme parser without a parse error during the regression run. The glib shim aliases the upstream `metacity-theme-1.xml` name to the V7-safe `theme-1.xml` inside `g_file_get_contents`.
- Tests and regression results: exercised by `tests/kernel/run-qemu-marco-test.sh`.

## Hardware driver error-injection audit (issue #575, Agent C2)

Historical files changed (os/kernel/dev/ is the C11-modernized V7/x86 driver
tree; pristine V7 input under vendor/ is untouched):

- `os/kernel/dev/sr.c` (8250 serial)
  - Original behaviour: `srclose`, `srread`, `srwrite` and `srioctl`
    indexed `sr[minor(dev)]` without checking the minor against `NSR` (2), so
    an out-of-range minor could read/write past the tty array. `TIOCSETP`
    copied an unvalidated signed `char` speed into `tp->t_ispeed` and
    `srparam()` used it directly as `srstab[]` index, allowing out-of-bounds
    reads (including negative indexes).
  - New behaviour: minor >= NSR returns `ENXIO` from the entry points;
    `TIOCSETP`/`TIOCSETN` validates both speed indexes against `srstab[]`
    (0..15), returning `EINVAL` and restoring 9600 bps on an invalid value;
    `srparam()` guards its table index.
  - Reason: malformed device nodes or a user `stty` ioctl could corrupt kernel
    memory or read arbitrary kernel words instead of returning an error.
  - Tests: `tests/drivers/run-qemu-drv-serial.sh` (minor 2 -> ENXIO, speeds
    127 and -1 -> EINVAL, valid speed roundtrip, absent COM2, 1024-byte write).
- `os/kernel/dev/hd.c` (ATA PIO disk)
  - Original behaviour: `hdstrategy()` checked `bp->b_blkno + nb > sz` in
    unsigned arithmetic, which can wrap for large block offsets.
  - New behaviour: negative block numbers are rejected, and the end check is
    subtraction-based (`blkno > sz || nb > sz - blkno`) before any I/O.
  - Reason: a wrapped request would pass the bounds check and issue a bogus
    LBA read/write instead of returning `EIO`.
  - Tests: `tests/drivers/run-qemu-drv-disk.sh` (write crossing `hd0a` end ->
    EIO; unused partition slot -> EIO).
- `os/kernel/dev/md.c` (memory disk)
  - Original behaviour: same overflow-prone `bp->b_blkno + sz > mdsz` check.
  - New behaviour: subtraction-based bounds check with negative block
    rejection; failed writes leave the final block intact.
  - Tests: `tests/drivers/run-qemu-drv-disk.sh` (crossing write EIO and
    integrity check, final block, end read, max-offset read).
- `os/kernel/sys/machdep.c` (`readrtc`)
  - Original behaviour: after four double-read attempts without a stable
    sample the torn registers were still decoded and stored as kernel time;
    epochs above 32-bit signed `time_t` max were accepted and became negative.
  - New behaviour: an unstable sample logs `REUNIX_RTC_INVALID (unstable)` and
    leaves the clock unset; epochs above `0x7fffffff` log
    `REUNIX_RTC_INVALID (range)`.
  - Reason: torn CMOS reads and year-2038+ dates must not fabricate an invalid
    system clock.
  - Tests: `tests/drivers/run-qemu-drv-rtc-edge.sh` (epoch 0, y2k rollover,
    y2038 max accepted, y2038+1s rejected as range).
- `include/reunix/rtc_math.h` (ReUnix shared RTC decode)
  - Original behaviour: century values outside 19..20 fell back to guessing
    the century from the two-digit year, so a corrupted century register 0x21
    decoded as year 2000.
  - New behaviour: any century 1..99 is applied as `cent * 100 + year` and
    then range-checked to 1970..2099.
  - Tests: `tests/ude/test_rtc.c` (CTest `ude-rtc`), including 2099 ceiling,
    invalid BCD and 12-hour boundaries.

Additional ReUnix-only driver fixes (not historical sources):
`os/kernel/reunix/dev_fb.c` open reference counting and 64-bit blit clipping
with dimension limits; `os/kernel/reunix/dev_input.c` keyboard/mouse open
reference counts; and `tests/drivers/common.sh` artifact image path resolution
matching `tools/build-reunix-image.sh`. Tests: host CTest and
`sh tests/drivers/run-driver-tests.sh` (10 QEMU driver tests, see
`docs/evidence/drivers-issue-575/`).

## Filesystem and process fault-injection hardening (issue #577, Agent A2)

- Upstream source: TUHS Unix V7 (`v7-src`) as modernized in `os/kernel/`
  (historical `kernel/` and `vendor/` remain untouched).
- Files: `os/kernel/sys/nami.c`, `os/kernel/sys/sys3.c`,
  `os/kernel/sys/sig.c`, `os/kernel/reunix/posix_ext.c`.
- Changed functions:
  - `namei_core()` / new `namei_ino_valid()` in `os/kernel/sys/nami.c`:
    reject a directory entry whose `d_ino` is outside the filesystem i-list
    (`< ROOTINO` or `itod(ino) >= s_isize`). Previously such an entry was
    passed to `iget()`, which read — and on `iupdat()` rewrote — an arbitrary
    data block as if it were an inode block. A corrupt entry now yields
    `ENOENT` (or is skipped when scanning for another name).
  - `smount()` / new `superblock_valid()` in `os/kernel/sys/sys3.c`:
    check `B_ERROR` on the superblock read and validate `s_isize`, `s_fsize`,
    the derived inode count, `s_nfree` and `s_ninode` before copying the
    superblock onto the mount table. A corrupt superblock (e.g. a torn
    `s_isize` larger than `s_fsize`) is rejected with `EINVAL` instead of
    being accepted and driving `ialloc()`/`alloc()` out of range.
  - `issig()` in `os/kernel/sys/sig.c` and `sys_sigprocmask()` in
    `os/kernel/reunix/posix_ext.c`: the POSIX signal mask may not suppress
    `SIGKILL`. Previously `sigprocmask()` could block signal 9 and make a
    process unkillable.
- Classification: behavioral reliability fixes in the downstream C11 kernel;
  no pristine historical source or `vendor/` file changed.
- Original and new behavior:
  - Original V7 had no directory-entry bounds check and no superblock mount
    validation; the ReUnix POSIX `sigprocmask()` extension applied its mask to
    all signals including `SIGKILL`.
  - New behavior rejects corrupt metadata with a clean error and keeps
    `SIGKILL` uncatchable and unblockable, matching V7 semantics.
- Tests and regression results: `tests/filesystem/run-qemu-fs-stress-tests.sh`
  (corrupt directory entry: `cat` returns error, `rm` fails cleanly, `fsck`
  detects `I OUT OF RANGE` and repairs; corrupt superblock: mount fails with
  `EINVAL`, `bad super block` printed, no panic) and
  `tests/process/run-qemu-process-stress-tests.sh` (`STRESS SIGKILL
  unblockable ok`). Pre-fix runs failed the matching assertions (`rm` on the
  corrupt entry reached the wild inode; `SIGKILL` stayed masked and the child
  survived); post-fix runs pass. Evidence: `docs/FILESYSTEM_PROCESS_RELIABILITY.md`.

## Kernel syscall dispatch and inode-number validation (issue #577)

- Upstream source: V7 kernel `os/kernel/sys/{sysent,trap,iget}.c` (C11-modernized
  from Research Unix V7 / V7x86).
- Changed functions: `trap()` in `os/kernel/sys/trap.c`, `sysent[]` in
  `os/kernel/sys/sysent.c`, and `iget()` in `os/kernel/sys/iget.c`.
- Original behaviour: unassigned syscall numbers 75 through 127 resolved to
  zero-filled `sysent` slots whose `sy_call` was NULL, so ring-3 code calling
  them made the kernel jump to address 0 and panic. `iget()` accepted any inode
  number from a directory entry, reading a block as an inode even when the
  block lay outside the filesystem i-list.
- New behaviour: every slot in the 128-entry table has a handler (unassigned
  slots use `nosys`), and `trap()` treats a NULL handler as `EINVAL`.
  `iget()` rejects inode numbers below 1 or above `(s_isize - 2) * INOPB`
  with `ENOENT`, so corrupt directory entries are refused rather than mapped
  to arbitrary blocks.
- Reason: issue #577 kernel stress and fault testing exposed both as
  unprivileged kernel panics and corrupt-metadata acceptance.
- Tests: `tests/kernel/run-qemu-reliability-test.sh --modes "syscalls
  process memory filesys corrupt"`; regression cases cover invalid syscall
  numbers and corrupt directory entries. Host `ctest` and the existing QEMU
  boot, mmap, security and process suites remain green.

## ReUnix POSIX shell installed as `/bin/sh` (issue #576)
## ReUnix POSIX shell installed as `/usr/bin/posix-sh` (issue #576)

- Upstream source: none changed. The preserved Research Unix V7 Bourne shell
  source under `shell/` and the pristine import under `vendor/` remain
  byte-identical.
- Downstream files: `user/commands/posixsh.c` (new plain-C11 POSIX shell),
  `os/user/v7_syscalls.S` and `os/user/include/v7_sys.h` (`v7_umask` syscall
  wrapper for the `umask` builtin), `tools/build-v7-userland.sh`,
  `tools/build-reunix-image.sh`, `tests/conformance/guest/shell_posix.sh`,
  `tests/conformance/guest/historical.sh`, `docs/POSIX_CONFORMANCE_MATRIX.md`.
- Change: the modern layer builds the ReUnix POSIX shell and installs it as
  separate commands `/usr/bin/posix-sh` and `/bin/posixsh`. The historical
  Research Unix V7 Bourne shell remains untouched as `/bin/sh`.
- Classification: additive modern-layer userland and image wiring; no
  historical V7/USL source file was modified.
- Reason: POSIX.1-2017 shell syntax and semantics (`$(...)`, `$((...))`,
  parameter expansion operators, `set --`, functions, `command -v`, pipeline
  last-command status and `set -C`) are not present in the historical V7
  Bourne shell. Implementing them in ReUnix C11 code closes the gap without
  altering the historical source.
- Original and new behaviour: `/usr/bin/posix-sh` implements POSIX shell
  behaviour on the ReUnix Original V7/V10 userland; `/bin/sh` retains the
  original V7 Bourne shell behaviour. Historical `ed`, `sort`, `grep`, `sed`,
  `awk`, `cc`, `make`, `ar` and `csh` probes and the 38 utility probes still
  pass.
- Tests: `tests/conformance/runner/run-conformance.sh --no-build` on the
  rebuilt image reports 134/134 PASS (0 FAIL, 0 UNSUPPORTED, 0 NOT_RUN);
  previously 117 PASS / 11 FAIL. `historical.v7_sh` runs `/bin/sh`; the
  `shell.*` probes run `/usr/bin/posix-sh`.

## POSIX realtime interfaces and real C/POSIX locale data

- Upstream source: Research Unix V7 kernel `sysent.c`, `clock.c`, and the
  original V7 `/bin/cc` behaviour as observed (not modified).
- Change:
  - New `os/kernel/reunix/posix_rt.c`: syscall 75 (`sys_rtcall`) implementing
    `clock_gettime`/`clock_getres`/`clock_settime`, `nanosleep`, and per-process
    POSIX timers (`timer_create`/`timer_settime`/`timer_gettime`/`timer_delete`/
    `timer_getoverrun`) with SIGEV_SIGNAL/SIGEV_NONE notification driven from
    the 60 Hz V7 clock interrupt.
  - `os/kernel/sys/sysent.c`: added syscall 75 entry; `os/kernel/sys/clock.c`:
    calls `posix_rt_tick()` each tick; `os/kernel/reunix/posix_ext.c`: releases
    timers on process exit via `posix_rt_release_proc()`.
  - New `os/user/v7_realtime.c` and POSIX timer/clock declarations in the
    sysroot `time.h`.
  - New `os/user/v7_locale.c`: real C and POSIX locale data records (character
    class strings, numeric/monetary/time/message strings) backing `setlocale`,
    `localeconv`, `nl_langinfo` (all standard items), ctype classification and
    case conversion, and `strftime` names. POSIX and C are accepted locale
    names with the C locale data; unsupported names return NULL.
  - `os/user/v7_libc.c`, `os/user/v7_posix_extra.c`, `os/user/posix_shim.c`:
    ctype/wctype and `strftime` now read the locale data tables instead of
    hardcoded ASCII tests. Existing minimal iconv implementation (UTF-8,
    ASCII/Latin-1, UTF-16LE/BE) is retained and now covered by a conformance
    probe.
  - New conformance probes `sus.rt_timers`, `sus.locale_data` and
    `sus.iconv_test`.
- Classification: downstream ReUnix extension; pristine historical sources
  under `vendor/` are untouched.
- Original behaviour: V7 had only second-resolution `time()` and one alarm;
  the earlier shim returned `tv_nsec = 0`, `setlocale` accepted only C/POSIX
  with no data, and ctype tests were hardcoded ASCII tests.
- New behaviour: sub-second wall-clock/monotonic/`CLOCK_PROCESS_CPUTIME_ID`
  reads at 60 Hz tick resolution, real timed sleeps, POSIX timers with signal
  delivery, real locale records and `nl_langinfo` strings, locale-driven ctype.
- Tests: `tests/conformance/runner/run-conformance.sh` on the rebuilt image:
  131 total, 120 PASS, 11 FAIL (all preserved V7 `/bin/sh` probes), 0
  UNSUPPORTED, 0 NOT_RUN; no regressions vs the previous 117/128 baseline.
  On-guest compiler probe recorded in
  `docs/evidence/posix-conformance/compiler-probe.txt`.

## Issue #574: security and authentication hardening (downstream V7/IA-32)

- Historical files changed: `os/kernel/conf/mch.S` (`copyout`), `os/kernel/h/user.h` (`struct user`), `os/kernel/sys/fio.c` (`access`, `groupmember`), `os/kernel/sys/sys_socket.c`, `os/kernel/sys/main.c`, `os/kernel/sys/sysent.c`. All are downstream ReUnix copies; pristine `vendor/` inputs are untouched.
- `copyout()` fix: the third argument (byte count) was never loaded into `%ecx` before `cposu()`. It is now loaded from `0xc(%esp)`, preventing corrupted user-space copies. Original V7 semantics are unchanged; this corrects a bring-up defect.
- Supplementary groups: `struct user` now appends `short u_ngroups` and `short u_groups[16]` **after** the historical fields so the fixed `UTAB` offset used by `mch.S` is preserved. `access()` and socket permission checks use `groupmember()`, and new syscalls 76 `setgroups` and 77 `getgroups` (`os/kernel/reunix/sys_groups.c`) manage the list. `login(1)` calls `setgroups` before `setgid`/`setuid`.
- Boot integrity: `os/kernel/sys/main.c` verifies a SHA-256 HMAC manifest at `/etc/integrity` (`os/kernel/reunix/integrity.c`) after root filesystem setup and panics on mismatch, failing closed before init. The manifest is generated by `src/reunix_integrity.c` during image construction.
- Device access: `/dev/fb0`, `/dev/mouse`, `/dev/kbd` are created `0600` by `tools/build-reunix-image.sh`; `REUNIX_FB_IOCTL_SET_MODE` requires superuser.
- IPC authorization: System V-style shared memory, message and semaphore objects in `os/kernel/reunix/posix_ext.c` now carry owner uid/gid and mode, enforced by `ipc_permitted()` and `ipc_owner_or_root()`; negative message sizes are rejected.
- Tests and regression results: host `ctest` 44/44; `tests/security/run-qemu-issue574-acceptance.sh` PASS (92 PASS lines); `tests/auth/run-qemu-auth-acceptance.sh` PASS; `tests/security/run-qemu-graphical-session.sh` PASS; `tests/security/run-qemu-integrity.sh` PASS (clean, tampered binary, forged signature).

## Post-merge regression fixes: signal handler ABI and socket name errors

- Historical files changed: `os/kernel/sys/machdep.c`, `os/kernel/sys/sig.c`, `os/kernel/sys/sys4.c`, `os/kernel/h/param.h`, `os/kernel/h/kproto.h` (downstream ReUnix copies; `vendor/` untouched).
- Signal delivery: `sendsig()` restores the historical stack frame (return address only) for handlers installed through the raw `signal` syscall so their plain `ret` restores ESP. Handlers installed through the libc dispatcher are marked with a `SIGDISPATCH` flag in the kernel's `u_signal` slot and receive the signal number on the stack, with the dispatcher preserving EFLAGS and registers and cleaning the argument with `ret $4`.
- Socket names: the libc `getsockname`/`getpeername` wrapper no longer converts kernel errors to success; it propagates `ENOTCONN` for connected/targetless socket states while still synthesizing unnamed `AF_UNIX` names from libc state.
- Classification: downstream ReUnix bug fixes; preserves historical V7 handler calling convention.

## Issue #573: MATE session stack compatibility additions (AT&T SVR4.2)

- Downstream ReUnix files only; pristine `vendor/` and historical research
  sources are unchanged.
- `os/user/posix_shim.c`: SVR4 `waitpid()` now reaps through the historical
  `wait(2)` system call instead of the absent V7 `waitpid` syscall; added
  `labs()`; `socket()` strips Linux-style `SOCK_CLOEXEC`/`SOCK_NONBLOCK` flags
  and records close-on-exec in the per-fd table; SVR4 `getrlimit()` maps
  `RLIMIT_NOFILE` to resource 5 and `RLIMIT_NPROC` to resource 7.
- `os/user/v7_posix_extra.c`: added `inet_ntoa`, `getgrnam_r`, `initgroups`,
  syslog stubs, `popen`/`pclose`, `execl`/`execlp`, `tzset`/`tzname`, and
  regex stubs needed by upstream GLib/MATE userland. These are downstream
  extensions over the historical V7 libc surface, not changes to V7 behaviour.
- `os/user/libx11_trueunix.c`, new `os/user/libxext_trueunix.c`: added Xlib
  entry points used by MATE (`XGetWMHints`, `XMapRaised`, `XGetClassHint`,
  `XDisplayOfScreen`) and moved XSync stubs into libXext.
- `os/user/svr4/s4_syscalls.S`: added the `v7_pause` assembly stub.
- `tools/build-trueunix-sysroot.sh` and `tools/w3/build-svr4-gtk.sh`: sysroot
  now stages `libm.a`, libXext/libXrender archives, and GLib `.pc` dependency
  metadata required by the MATE stack; `tools/sysv/mate/*` add pinned
  dependency sources, dependency build script, component patches and the
  MATE session/panel build modes.
- Test evidence: `tests/sysv/run-w3-svr4-mate-session.sh` (see
  `docs/SVR4_MATE_PORT.md` section 5) in a real UnixWare 1.0 guest.

## Issue #573: clean-tree S4 MATE dependency compatibility (2026-12-29)

- `os/user/sysroot/include/sys/select.h`: `fd_set` keeps its 128-byte layout
  and adds `fds_bits` / `__fds_bits` aliases for upstream xorgproto configure.
- `os/user/sysroot/include/unistd.h`: added `_PC_*` pathconf constants.
- `os/user/sysroot/include/syslog.h`, `os/user/v7_posix_extra.c`: added
  `vsyslog` and routed `syslog` through it.
- New `os/user/sysroot/include/netinet/ip.h`: minimal IPv4 header for upstream
  dbus tools.
- `tools/w3/i386-reunix-pkg-config`: also searches `usr/share/pkgconfig`.
- `tools/sysv/mate/build-mate-deps.sh`, `build-mate.sh`: build from an empty
  dependency directory and fresh prefix, build libegg before mate-session, copy
  mate-menus `.pc` metadata, and skip non-cross-buildable upstream tools in
  dbus-glib/libwnck. Added patches `libwnck/0002`, `libwnck/0003` and
  `mate-session-manager/0002`. Guest test re-verified (all PASS).

## Issue #573: S4 socketpair/setrlimit runtime fixes for dbus-daemon (2026-12-29)

- `os/user/posix_shim.c`: mapped SVR4 `setrlimit()` resource ids to the S4
  numbers (NOFILE 5, NPROC 7) and stripped `SOCK_CLOEXEC`/`SOCK_NONBLOCK` in
  `socketpair()`.
- `os/user/svr4/s4_tli_sockets.c`: added a TLI-backed
  `V7_SOCKOP_SOCKETPAIR` implementation for AF_UNIX stream pairs so the fresh
  dbus-daemon creates its reload pipe in the UnixWare 1.0 guest.
- `tools/sysv/mate/build-mate-deps.sh`, `build-mate.sh`: stage fresh
  `dbus-daemon`; `tests/suites.manifest` registers the MATE guest test.
- Evidence: `tests/sysv/run-w3-svr4-mate-session.sh` all PASS with the fresh
  daemon.

## mate-panel layout without dconf (2026-12-31)

- Upstream mate-panel 1.28.8 is left pristine; one isolated port patch is
  added under `tools/sysv/mate/patches/mate-panel/` and guarded by
  `REUNIX_MATE_NO_GDBUS` (set only by `tools/sysv/mate/build-mate.sh`):
  `0002-run-without-dconf-on-reunix.patch` replaces dconf id enumeration and
  id generation with in-process fallbacks.
- `tools/sysv/mate/build-mate-image.sh` now stages the mate-menus `.menu`
  files, the mate-menus `.directory` files and the default panel layout into
  the guest payload.

## mate-panel deferred layout id-list writes (2026-12-31)

- Added port patch
  `tools/sysv/mate/patches/mate-panel/0003-defer-layout-id-list-updates-on-reunix.patch`
  (guarded by `REUNIX_MATE_NO_GDBUS`, upstream mate-panel stays pristine): the
  layout id-list GSettings writes are deferred to an idle so the synchronous
  ReUnix GSettings change notification cannot re-enter the panel profile
  handler during layout application.

## S4 heap growth and allocator (2026-12-31)

- `os/user/svr4/s4_mmap.c`: anonymous mappings no longer come from a fixed
  4 MB static arena (which capped any MAP_ANON user); they are now served by
  `/dev/zero` with `MAP_SHARED` through the native SVR4 mmap(2) syscall
  (`v7_s4_anon_map`).  `v7_munmap`/`v7_mprotect` forward directly to the
  kernel.
- `os/user/v7_libc.c`: `malloc()` fallback — once `brk(2)` refuses to
  extend the data segment (UnixWare 1.0 caps the brk heap at ~22 MB past
  `_end`), further heap growth is taken from `v7_s4_anon_map()` in 1 MB
  chunks.  The allocator itself is now a boundary-tagged first-fit allocator
  with 192 size-class free lists and physical block coalescing, replacing the
  O(n) single-list linear scan (`malloc`/`free` were called millions of
  times by GTK and dominated startup).
- `tools/w3/build-svr4-sysroot.sh`: rebuilds `v7_libc.c` with
  `-DREUNIX_SVR4` into `libc.a` (`s4_v7_libc.o`) so the S4 sysroot uses the
  mmap-backed heap growth.
- Guest evidence (UnixWare 1.0, 512 MiB): allocation probe allocates 2000
  prompts of mixed sizes, then 32 MB in 64 KB blocks, and keeps allocating
  the 256 KB block that previously failed with `GLib-ERROR: failed to
  allocate 262144 bytes`; the panel now reaches `gtk_main()`, applies the
  layout, materializes the object id list and calls every applet load.

## MATE image plain boot (2026-12-31)

- `tools/sysv/mate/build-mate-image.sh`: the guest session script raises the
  data, address-space and descriptor limits, waits for the
  `REUNIX_XORG_READY` marker instead of a fixed sleep, and starts
  `mate-session` with `/etc/xdg/autostart` entries for mate-panel and caja
  (the `marco.desktop` application entry is no longer staged: with the window
  manager resident mate-panel aborts in `pthread_create`, so the ReUnix X
  server supplies the window frames and the desktop panel).
- The payload stages the ReUnix metacity frame theme for the Menta and Simple
  themes and drops the upstream `metacity-theme-2.xml`/`-3.xml` so marco
  accepts it.
- The image install verifies the concatenated TFTP payload (size and
  `gzip -t`), retries a dropped transfer and removes the payload parts before
  extraction so the install fits the guest filesystem.
- `os/user/x11_draw.c`: the X11 server places the pointer at the centre of the
  active screen mode (the S4 VBE mode) instead of the zeroed framebuffer info.

## Issue #573 (hybrid acceptance): SVR4 dup2 semantics and hybrid guest test (2026-12-31)

- `os/user/svr4/s4_syscalls.S`: `v7_dup2()` now closes `newfd` before calling
  `fcntl(F_DUPFD)` so the duplicate really replaces fd 0/1/2 (previously it
  allocated another descriptor and every wrapper's tool pipe stayed
  disconnected). Verified in the UnixWare 1.0 guest.
- `tools/sysv/mate/apps/mate-apps.c`: hybrid wrappers retry `fork()` on
  `EAGAIN`, place the window explicitly, and report the launcher failure stage
  and errno; the window prints a draw marker after running the tool.
- `tools/sysv/mate/build-mate-apps.sh`: export the S4 sysroot/prefix for the
  cross driver so the GTK wrappers link against `build-x86/sysroot-s4`.
- `tests/sysv/run-w3-svr4-mate-hybrid.sh`, `tests/sysv/w3-s4-probe.py`: run
  the acceptance test in a live session after stopping the stock guest X/NFS
  daemons (frees the process/memory slots the GTK session needs), install
  DejaVu fonts for real text, replace `head` (absent on UnixWare 1.0) with
  `sed`, wait for the window paint marker before the screendump, and allow a
  configurable probe command timeout. All 12 markers PASS; screenshot
  `docs/screenshots/mate-hybrid.png` shows the UFiles window with the output of
  the original `/usr/bin/ls`.
## S4 heap alignment, thread safety and X11 WM liveness (2026-12-31)

- os/user/v7_libc.c: malloc() now returns 16-byte-aligned blocks, and
  posix_memalign() is implemented by the allocator itself (v7_posix_memalign).
  The returned aligned pointer now carries an allocator header immediately
  before it and free() releases the owning block. GLib's GSlice calls
  posix_memalign() and passes the result to free(); the old wrapper returned an
  interior pointer that free() treated as a block, which corrupted the heap
  (GSlice memory error).
- os/user/v7_libc.c, os/user/v7_threads.c: the allocator disables preemptive
  user-thread switching while it runs, and the default thread stack is 2 MiB
  instead of 64 KiB so GLib/GIO worker threads have enough stack.
- os/user/x11_wm.c, os/user/x11_internal.h: the X server now clears the event
  masks of a disconnecting client, recomputes x11_external_wm, and maps
  map_pending windows with the built-in WM when the external window manager
  goes away. Previously a crashed WM left x11_external_wm set forever, so every
  later MapRequest went to nobody, GDK's toplevel update freeze never thawed,
  and the GTK frame clock never ran its layout phase.

## S4 file-backed heap fallback for the UnixWare 1.0 guest (2026-12-31)

- `os/user/svr4/s4_mmap.c`: `v7_s4_heap_map()` maps a
  `/tmp/.reunix-anon.<pid>-<seq>` backing file with `MAP_SHARED`, sized and
  zero-filled before mapping, so heap pages can be paged out to disk instead
  of exhausting the guest's small anonymous memory budget.  The backing file
  is deliberately left on disk while the mapping is live (unlinking it early
  let VXFS release the blocks and the next refault segfaulted).  `v7_s4_anon_map()`
  still tries `/dev/zero` first and falls back to the same file-backed mapping.
  The session script removes stale `/tmp/.reunix-anon.*` files at startup and
  stops unused NFS/RPC base services to free memory headroom.
- `os/user/v7_libc.c`: SVR4 `heap_grow()` serves every heap chunk from
  `v7_s4_heap_map()` in 64 KiB increments and sets `errno` to `ENOMEM` when the
  heap cannot grow.
- `os/user/v7_threads.c`, `os/user/include/v7_pthread.h`: expose
  `v7_thread_active_count()` and `v7_thread_slot_limit()` for the guest
  thread/heap probe (`os/user/cmd_w3_s4_thread_stress_test.c`).
- `tests/sysv/run-w3-svr4-thread-stress.sh`: guest probe that loops 200
  detached and 200 joined threads, reports slot limit/active slots, keeps
  three workers alive, and allocates+touches 30 MiB in 64 KiB blocks.
- Guest evidence (UnixWare 1.0 under LEMU QEMU, 384 MiB): the probe run with
  `ulimit -v unlimited` reports `slots=32`, `detached=200`, `joined=200`,
  `alive=3 active=4`, `alias_check=ok`, `64k_blocks=480 allocated=31457280`
  and `REUNIX_S4_THREAD_STRESS_OK`; mate-panel and marco both stay alive
  past 68 s with backing files in `/tmp/.reunix-anon.*`, and marco decorates
  the panel window.

## Normal-boot MATE session: bounded autostart, dock-aware X server (2027-01-01)

- `tools/sysv/mate/build-mate-image.sh`: the deterministic session autostart
  (`reunix-session-components`) now bounds every component wait to 8 seconds
  and runs each D-Bus `NameHasOwner` probe in the background, killing it after
  at most 2 seconds; `REUNIX_AUTOSTART_TIMEOUT <name>` / `REUNIX_AUTOSTART_DIED`
  are logged and the sequence always continues so `marco` starts even when a
  name never appears. The desktop wrapper's session-bus readiness probe uses
  the same non-blocking pattern. The payload TFTP transfer is synchronised on
  a post-tftp `TFTP_DONE` marker instead of an early shell prompt.
- `os/user/x11_draw.c`, `os/user/x11_internal.h`: the ReUnix X server skips
  drawing its built-in bottom panel while a mapped client window declares
  `_NET_WM_WINDOW_TYPE_DOCK` (mate-panel), and only routes bottom-strip
  clicks to `x11_panel_click` when that server panel is actually shown.
- `os/user/x11_wm.c`, `os/user/x11_server.c`: the built-in window manager no
  longer keeps a server-side decoration frame on a dock window; when
  `_NET_WM_WINDOW_TYPE` names `_NET_WM_WINDOW_TYPE_DOCK` (or the dock window
  maps), the server drops its frame so the panel stays undecorated and an
  external window manager (marco) treats it as a dock.
- `tools/sysv/mate/build-mate-image.sh`: the autostart helper records
  `REUNIX_AUTOSTART_EXIT <name> <status> <try>` and restarts a component up to
  three times. `tools/sysv/mate/reunix-settings-bridge.c` now publishes
  `Gtk/ButtonImages` and `Gtk/MenuImages` as XSETTINGS integers instead of
  strings, so GTK no longer warns about a type transform for them.
- Verified in the UnixWare 1.0 guest by a plain headless boot of the rebuilt
  ReUnix MATE image: the session autostart log completes through
  `REUNIX_AUTOSTART_ORDER_END`, the screendump shows the MATE panel
  (Applications/Places/System menu bar and launchers) and no built-in server
  panel. Open defect: individual GTK session components still exit with a
  fatal signal (seen on mate-panel and marco, also with the pre-change X
  server), so the all-six-alive assertion of the new suite is flaky.

## MATE boot reliability: SIGABRT crash frames, per-attempt logs, frame theme (2027-01-02)

- `os/user/svr4/s4_crash.c`: install the fatal-signal reporter for SIGABRT
  (signal 6 on SVR4) as well as SIGILL/SIGTRAP/SIGFPE/SIGBUS/SIGSEGV.
  GLib/GSlice aborts arrive as SIGABRT, which the previous handler list did
  not cover, so the abort context was never printed.
- `tools/sysv/mate/build-mate-image.sh`: the session autostart helper copies
  each attempt's component log to `/work/<name>.try<N>.log` after the attempt
  exits, so the failed first attempt's output survives the restart that
  overwrites `/work/<name>.log`.
- `tools/sysv/mate/build-mate-image.sh`: the payload stages the reviewed
  minimal theme (`tests/kernel/theme-1.xml`) as the Menta metacity-1 theme
  again.  The full upstream 514-line Menta `metacity-theme-1.xml` does not
  finish loading in the S4 guest: marco 1.28.2 receives only the first 40
  `draw_ops` elements and its GMarkup stream stops at line 282, so the theme
  fails validation with `No frame style set for window type "normal"` and
  marco exits 1.  The minimal theme loads and marco stays alive.
- `tools/sysv/mate/xcursor-stub/xcursor-stub.c`: `XcursorSetTheme` and
  `XcursorSetDefaultSize` return void to match the sysroot `Xcursor.h`
  declaration so the MATE build (`build-mate.sh`) compiles again.
- Verified in the UnixWare 1.0 guest (LEMU QEMU, headless): three consecutive
  boots of the rebuilt image keep dbus-daemon, mate-session,
  mate-settings-daemon, mate-panel, caja and marco alive past 60 s with no
  `REUNIX_AUTOSTART_EXIT`, `REUNIX_CRASH` or `REUNIX_OOM` markers.  A forced
  `kill -9` of marco is recorded as `REUNIX_AUTOSTART_EXIT marco 137 1`, the
  component restarts, and the restarted marco re-acquires the WM_S0 selection
  and root SubstructureRedirect (x11_destroy_client_resources clears the dead
  client's masks and selections) with no "already has a window manager"
  warning.

## MATE guest display mode 2560x1600 (Retina) (2027-01-02)

- `os/user/svr4/s4_vbe_present.c`: Bochs VBE modes up to 2560x1600 are
  accepted.  The VBE memory size (index 0x0a) is checked and the mode is read
  back after enabling; the preferred default is now 2560x1600 and a rejected
  mode falls back to 1920x1080.  QEMU needs the std VGA with more video
  memory: `-device VGA,vgamem_mb=64` (or 128; `-vga std` plus
  `-global VGA.vgamem_mb=64`, since `-vga std,vgamem_mb=64` is not valid
  QEMU syntax) so the 16 MiB (2560x1600x32bpp) framebuffer fits and the
  banked window covers the full frame.
- `os/user/x11_draw.c`: fallback screen size is 2560x1600 (1920x1080 stays
  the VBE fallback).
- `os/user/x11_server.c`: RandR mode list and size range now include
  2560x1600; the GetImage bitmap limit is raised to 2560x1600 pixels with a
  heap-allocated reply buffer, and the per-client reply queue grows to fit it.
- `os/user/libx11_trueunix.c`: XGetImage pixel limit raised to 2560x1600.
- `tools/sysv/mate/build-mate-image.sh`: the image ships
  `/etc/reunix/vbe.conf` = 2560x1600 and the session wrapper exports
  `REUNIX_VBE_MODE=2560x1600`.
- `docs/SVR4_MATE_PORT.md`: documented the host QEMU launch needs
  `-device VGA,vgamem_mb=64` (or `vgamem_mb=128`).

## Default MATE guest display mode 1920x1080 (2027-01-02)

- `os/user/svr4/s4_vbe_present.c`: default Bochs VBE mode is now 1920x1080
  (still overridable by `REUNIX_VBE_MODE` or `/etc/reunix/vbe.conf`).
- `os/user/x11_draw.c`, `os/user/x11_server.c`: X server fallback screen size
  and RandR size range now cover 1920x1080.
- `tools/sysv/mate/build-mate-image.sh`: the MATE session wrapper exports
  `REUNIX_VBE_MODE=1920x1080` and the image ships `/etc/reunix/vbe.conf`.

## Shipped-boot X server input freeze (2027-01-02)

- `os/user/svr4/s4_tli_sockets.c`: fix the STREAMS non-blocking flag to the
  SVR4 value `0x0080` (`O_NONBLOCK`), not the Linux `0x0800` value (which is
  SVR4 `O_NOCTTY`).  `getmsg()` on accepted X11 client sockets stayed blocking
  even after `V7_SOCKOP_NONBLOCK`, so a readable-looking client stalled the X
  server in `client_readable()` and froze the PS/2 input poller.
- `os/user/sysroot/include/fcntl.h`: S4 fcntl flag values corrected
  (`O_NONBLOCK 0x0080`, `O_CREAT 0x0100`, `O_EXCL 0x0400`, `O_APPEND 0x0008`,
  `O_NOCTTY 0x0800`) instead of Linux values.
- `os/user/x11_server.c`: poll client sockets with timeout 0, make the
  listening socket non-blocking, and sleep on the fd-free timer so the PS/2
  mouse/keyboard poll runs at a 5 ms cadence instead of the old 1 s poll
  timeout.  Rapid key presses no longer overflow the i8042 queue.
- `tests/sysv/x11-input-probe.c`: optional `REUNIX_PROBE_FIXED=1` creates
  override-redirect probe windows at fixed coordinates for the normal-boot
  test under marco.
- `tests/sysv/run-w3-svr4-mate-input.sh`,
  `tests/sysv/mate-boot-input-probe.py`: normal-boot guest regression test
  that boots the shipped MATE image, waits past session startup, and drives
  QEMU monitor mouse/keyboard input through a menu click, focus change and
  typed text.  Verified with the rebuilt image: pointer diff 1964 px,
  `INPUT_PROBE_MENU_OPEN win=A`, `INPUT_PROBE_MENU_ITEM win=A`,
  `INPUT_PROBE_ACTIVATE win=B`, and typed `h`, `i`, `o`, `k` in window B.
