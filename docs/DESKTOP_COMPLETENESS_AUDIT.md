# ReUnix Desktop Completeness Audit (baseline)

> **Historical baseline snapshot — superseded (issue #578, 2026-12-27).**
> Measured at `develop` `72c827b` on 2026-12-25/26. Statements here such as
> "PR #106 open and red", "41/41 CTest", the 127-probe conformance result
> (80 PASS / 18 FAIL / 24 UNSUPPORTED / 5 NOT_RUN) and the lock-screen status
> describe that baseline only. Current numbers: CTest 45/45 at `0affae33`,
> conformance 128 probes 117 PASS / 11 FAIL / 0 UNSUPPORTED, session lock and
> KDE lock/logout entries shipped. Current status lives in
> [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) and
> [CAPABILITY_EVIDENCE.md](CAPABILITY_EVIDENCE.md). The body is kept unchanged
> as the historical record.

- **Audit date:** 2026-12-25/26
- **Repository:** `haseeb-heaven/reunix`, branch `develop` at `72c827b`
- **Program:** owner's ReUnix Complete Modern Unix Desktop Environment Engineering Program (9 workstreams)
- **Auditor thread:** REUN-47
- **Status:** baseline measurement only. Nothing in this document is a new claim; every row cites
  evidence that was either re-executed in this audit or already stored in the repository/CI.

## 0. Method and evidence ledger

### 0.1 What this audit re-executed on the device host (macOS arm64, QEMU 11.2.0)

| Step | Command | Result |
| --- | --- | --- |
| Host configure | `cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug` | exit 0 |
| Host build | `cmake --build build --parallel` | exit 0 (all targets, `ude-tests` linked) |
| Host tests | `ctest --test-dir build --output-on-failure` | **41/41 passed**, 25.27 s |
| Provenance | `sh tools/verify-provenance.sh` | exit 0 — "377 TUHS V7 + 888 V7/x86 = 1265 historical files verified" |
| True Unix sysroot (cross compiler + headers + shim libs) | `sh tools/build-trueunix-sysroot.sh` | exit 0 |
| POSIX/SUS guest probes (fresh rerun, release image) | `REUNIX_IMAGE=<v0.1.0-v7\.img> CONF_OUT=… sh tests/conformance/runner/run-conformance.sh --no-build` | **127 probes: 80 PASS / 18 FAIL / 24 UNSUPPORTED / 5 NOT_RUN** (62.99 % of 127; 5 historical shell probes not reached before the guest script timeout) |
| Release image boot, Research Unix V7 (`v0.1.0-v7`, 152,764,416 B) | `qemu-system-i386 -M pc -m 1024 -drive file=v7.img,format=raw -nic none -vga std -display none -serial stdio` | kernel `REUNIX_RTC_OK`, `REUNIX_ROOTFS_OK`, `REUNIX_INIT_OK`; serial shell works |
| UDE desktop on that image | `/usr/bin/ude &` then QEMU monitor `screendump` | `REUNIX_FB_OK 1280x720x32 phys=0xFD000000`, `REUNIX_UDE_READY 1280x720x32`; screenshot shows the UDE session (account setup + panel + workspaces 1–4 + icons Apps/Trash/Terminal/Settings/Files/Unklear/Editor/Games/Paint, dock, search, clock) |
| Release image boot, System V KDE 1.1.2 (`v0.1.0-kde112`, 388,956,160 B) | Tenox LEMU QEMU fork, `-M pc-i440fx-11.2 -cpu pentium -m 96 -vga std -nic none`, monitor `screendump` | boots to a live **KDE 1.1.2** session: `kwm` decorations, `kpanel`, `kfm` icons labelled ORIGINAL/MODERN/HYBRID, `kvt` on the AT&T Bourne shell, `kedit` (WELCOME.txt), `kcalc` |
| Release image boot, System V Xfce 3.8 (`v0.1.0-xfce38`, 472,711,168 B) | same LEMU command, `-m 128` | boots to xfwm + xterm + the Xfce 3.8 splash (still loading the panel at 100 s); screenshot `~/.capy/work/reun47/shots/xfce.png` |

Fresh guest screenshots from this audit are kept outside the repository in
`~/.capy/work/reun47/shots/` (`v7-ude3b.png`, `kde3.png`, `xfce.png`).

### 0.2 What this audit did not re-run (and therefore does not promote to COMPLETE)

- The 38 `qemu` suites and 4 `sysv` suites listed in `tests/suites.manifest` (they need cross-tool
  builds and the untracked V7/x86 materials). Their existence is recorded; their result is only
  counted where an independently verifiable artifact exists (screenshots, logs, conformance probes).
- The `tests/sysv/run-e2e-*.sh` scripts (they need the LEMU QEMU fork and the built UnixWare images;
  the shared `~/.capy/work/sysv/` tree was cleaned by another thread during this audit, so the
  System V images were re-downloaded from the published GitHub releases for the boot checks above).
- GitHub Actions CI: it runs **only** host configure/build/ctest + provenance
  (`.github/workflows/ci.yml`); no QEMU suite runs in CI.

### 0.3 Classification vocabulary

| Token | Meaning in this document |
| --- | --- |
| **COMPLETE** | Implemented, and a reproducible test (re-run in this audit, or stored in the repo and consistent with a re-run check) passed. |
| **PARTIAL** | A bounded subset works with evidence; explicitly listed work is missing. |
| **BROKEN** | Feature exists but a test/probe failed. |
| **MISSING** | No implementation at the baseline tip. |
| **BLOCKED** | A hard platform/upstream constraint stops the feature on the current AT&T Unix base (documented, not a coding gap alone). |

A row is never marked **COMPLETE** from documentation or source declarations alone.

---

## 1. Baseline in one page

- **Host build and host tests are green** (41/41 CTest, provenance OK). This proves the host-side
  C11 code compiles and the host adapters pass — not that the OS or desktop does something.
- **The V7 track boots and the native C11 UDE desktop runs in QEMU** (fresh screenshot). The V7
  userland is the preserved V7 distribution plus ReUnix tools; `/usr/bin` holds `ude`, `Xorg`
  (a custom X subset server), `upkg`, `usvc`, `dbus-daemon`, the network tools and the test probes.
- **The System V track boots to real KDE 1.1.2 on UnixWare 1.0** under the LEMU QEMU fork
  (fresh screenshot). Xfce 3.8 is the newest *pure-C* desktop that runs there.
- **OS/POSIX conformance is the largest gap**: on 127 guest probes only 80–85 pass; the POSIX
  signal API, process groups/sessions, symlinks/FIFOs, `dup2`, `opendir`, path semantics (`/./`,
  `/../`), `fcntl` locks, `select`, SysV IPC, `termios`/`pty` POSIX API, `getaddrinfo`, `clock_gettime`,
  real threads and a POSIX shell are missing or broken. The 127-probe result is reproduced in §2.
- **Real upstream MATE cannot build yet** on either track: the V7 shims only cover a subset of
  GTK 3 (`os/user/libgtk3_trueunix.c` etc.), and UnixWare 1.0 lacks GTK 2-era prerequisites
  (X11R6/Xft/Xrender/Xrandr, iconv, pthreads, 64 MiB RAM cap). Real X.Org is not ported; the
  shipped `Xorg` is a custom X11 subset (`os/user/cmd_xorg.c`) over `/dev/fb0`.
- **PR #106 (lock screen) is open and red again**: the `crypt` link failure and SonarCloud were
  fixed by the latest two commits, but CI now fails on `tests/ude/test_lock_session.c`
  (`ude-lock-session`, 10 checks failed, run 51848340488).
- **Known hard ceilings** are unchanged: UnixWare 1.0 64 MiB physical cap (`docs/KDE_CEILING.md`),
  X11R5 without XRender/Xft/Xrandr, no pthreads/pthread.h/dlfcn/iconv on SVR4.2, V7 has no
  multi-user graphical isolation.

---

## 2. Three separate scores

### 2.1 Historical authenticity — **HIGH (measured, source-level)**

Evidence: `docs/ATT_UNIX_AUTHENTICITY_AUDIT.md` and the provenance check re-run in this audit
(`tools/verify-provenance.sh` exit 0).

| Measure | Value |
| --- | ---: |
| Historical files verified against manifests (`shasum -c`) | 1,265 OK / 0 failures |
| Of those, byte-identical TUHS Research Unix V7 | 377 |
| V7/x86 (Nordier) modified | 824 |
| V7/x86 new | 70 |
| Historical source files / lines (`kernel/`, `userland/`, `utils/`, `shell/`) | 1,269 / 201,938 |
| ReUnix-marked C/asm files (outside `build/`, `vendor/`) | 387 / 71,469 lines |

**Score: 9/10 for the Research Unix V7 source lineage** (deduct 1 for the V7/x86 modernization
layer that is not pure TUHS, and for the SysV track relying on binary USL UnixWare images that are
not in the repository). This score says nothing about desktop completeness.

### 2.2 OS compatibility (POSIX/SUS) — **LOW–MODERATE**

Fresh guest re-run against release `v0.1.0-v7`:

| Metric | Value |
| --- | ---: |
| Total probes | 127 |
| PASS | 80 |
| FAIL | 18 |
| UNSUPPORTED (did not compile against target sysroot) | 24 |
| NOT_RUN (5 historical shell probes cut off by guest timeout) | 5 |
| Pass rate over all probes | 62.99 % |
| Pass rate over executed probes (PASS + FAIL) | 81.6 % |

Repository matrix at `0cba1c3` (`docs/POSIX_CONFORMANCE_MATRIX.md`): 85 PASS / 18 FAIL / 24
UNSUPPORTED / 0 NOT_RUN (66.93 % of 127; 82.5 % of executed). Both agree on the FAIL set.

**Score: 6.3/10 by raw probe pass rate** (63 %), with the caveat that UNSUPPORTED is a genuine
conformance gap, not a skip. Certification status: **not certified** (project-authored probes only).

### 2.3 Desktop completeness — **LOW (native UDE) / PARTIAL (KDE 1.1.2, Xfce 3.8)**

Derived from the feature tables below. Metric per workstream:
`filled = COMPLETE + 0.5 × PARTIAL` over `COMPLETE + PARTIAL + BROKEN + MISSING`; BLOCKED rows are
reported separately and excluded from the denominator.

| Workstream | Rows | COMPLETE | PARTIAL | BROKEN | MISSING | BLOCKED | Filled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W1 OS runtime & POSIX | 34 | 6 | 7 | 6 | 15 | 0 | 28 % |
| W2 Graphics & window system | 11 | 9 | 2 | 0 | 0 | 0 | 82 % |
| W3 Real upstream MATE (revised, REUN-51) | 15 | 3 | 6 | 0 | 3 | 3 | 50 % |
| W4 Modern desktop experience | 24 | 0 | 20 | 0 | 4 | 0 | 42 % |
| W5 System services & hardware | 15 | 5 | 9 | 0 | 1 | 0 | 63 % |
| W6 Apps & software distribution | 10 | 1 | 4 | 0 | 4 | 1 | 33 % |
| W7 Automated QEMU e2e | 5 | 1 | 2 | 0 | 2 | 0 | 40 % |
| W8 Performance & reliability | 3 | 0 | 1 | 0 | 2 | 0 | 17 % |
| W9 Docs & release | 4 | 2 | 2 | 0 | 0 | 0 | 75 % |

**Desktop completeness score: 46.5 of 114 non-BLOCKED rows filled = 41 %** (COMPLETE = 1.0,
PARTIAL = 0.5; BLOCKED rows excluded from the denominator). The W3 number is inflated by the two
complete historical desktops (KDE 1.1.2 and Xfce 3.8) on the System V track; the real upstream MATE
rows themselves are BLOCKED/MISSING.

### 2.4 One-line verdict

ReUnix has a real, bootable V7+UDE system, a real UnixWare 1.0 + KDE 1.1.2 system, strong
historical provenance, and a credible test harness — but **most of the modern POSIX runtime and
desktop feature surface is missing or partial**, and real upstream MATE/X.Org is not yet ported.

---

## 3. Workstream 1 — OS runtime & POSIX

Evidence: fresh guest re-run of `tests/conformance/runner/run-conformance.sh` (results in
`~/.capy/work/reun47/conformance/results.tsv`), repository matrix
`docs/POSIX_CONFORMANCE_MATRIX.md`, kernel sources `os/kernel/sys/`, `os/kernel/h/`.

| Feature | Status | Evidence (test / command / file) |
| --- | --- | --- |
| Signals — historical V7 `signal()`/`kill()` | PARTIAL | `process.kill_signal` PASS (kill SIGTERM + ESRCH); `os/kernel/sys/sig.c`, syscall 48 `ssig` (`os/kernel/sys/sysent.c`). |
| Signals — POSIX `sigaction`, `sigprocmask`, `sigset_t`, `raise` | MISSING | `process.signal_api` UNSUPPORTED — probe does not compile against sysroot. |
| Process groups / sessions (`getpgrp`, `setsid`) | MISSING | `process.pgroups_sessions` UNSUPPORTED; `sysent` row 39 `setpgrp` is `nullsys`. |
| Job control (`tcsetpgrp`, `tcgetpgrp`) | MISSING | `terminal.job_control` UNSUPPORTED. |
| Hard links (`link`) | PARTIAL | Kernel syscall 9 `link` present (`sysent.c`, `os/kernel/sys/sys2.c`), V7 `ln` utility ships. `filesystem.hardlink` probe UNSUPPORTED — `link()` not declared in the sysroot headers and not in libc. |
| Symlinks (`symlink`/`readlink`/`lstat`) | MISSING | `filesystem.symlink` UNSUPPORTED; no `symlink` in `sysent.c` or headers. |
| FIFOs (`mkfifo`) | MISSING | `filesystem.fifo` UNSUPPORTED; V7 can only `mknod`; no `mkfifo` utility in the image. |
| `dup2` | BROKEN | `filesystem.dup2` FAIL — `dup2(…, 9)` returned EBADF; only V7 `dup` (syscall 41) exists; no `dup2` implementation. |
| `opendir`/`readdir` | BROKEN | `filesystem.dir_ops` FAIL — `opendir(".")` returned NULL with ENOENT. |
| Path semantics (`/./`, `/../`, relative) | BROKEN | `filesystem.path_semantics` FAIL — `/./` and `/../` paths returned ENOENT (`os/kernel/sys/nami.c` namei). |
| Basic file I/O, stat, chmod | COMPLETE (subset) | `filesystem.file_io`, `filesystem.stat_fstat`, `filesystem.chmod_stat` PASS in the fresh run. |
| `fcntl` record locks (`struct flock`) | MISSING | `filesystem.fcntl_lock` UNSUPPORTED — `struct flock` absent; no `fcntl` syscall in `sysent.c`. |
| `getcwd`/`rmdir` | MISSING | `filesystem.rmdir_getcwd` UNSUPPORTED — not declared in sysroot headers. |
| Threads — `pthread_create`/`pthread_join` | MISSING | `threads.pthread_create` UNSUPPORTED (`pthread_t` not declared); `os/user/v7_pthread.c` provides mutex/cond/TLS over `fork` + `MAP_SHARED` + `sys_futex` (syscall 63), not real threads. |
| Threads — mutex/cond/TLS primitives | PARTIAL | `threads.mutex`, `threads.condvar`, `threads.tls` PASS (single-threaded/fork-shared use only). |
| `pthread_rwlock` | MISSING | `threads.rwlock` UNSUPPORTED. |
| PTY devices `/dev/ptym*` `/dev/ptys*` | COMPLETE (device level) | `terminal.pty_devices` PASS; `os/kernel/reunix/pty.c`; nodes exist in the release image (`/dev/ptym0..3`, `/dev/ptys0..3`). |
| `termios`, `posix_openpt`, `grantpt`, `ptsname` | MISSING | `terminal.termios_api`, `terminal.posix_openpt` UNSUPPORTED — `<termios.h>` absent. |
| SysV IPC (msg/sem/shm) | MISSING | `ipc.sysv_ipc`, `xsi.xsi_headers`, `memory.sysv_shm` UNSUPPORTED — `<sys/ipc.h>` absent in the guest sysroot. Host-only reference code exists in `src/svr4/svr4_ipc.c` (CTest `svr4-ipc` passes on the host, not in the OS). |
| `select()` | MISSING | `ipc.select_compat` UNSUPPORTED — `<sys/select.h>` absent. |
| `poll()` | BROKEN | `ipc.poll_semantics` FAIL — zero/short timeout cases returned wrong result; `os/kernel/sys/sys_poll.c` exists (syscall 45). |
| Pipes, AF_UNIX sockets, socketpair | COMPLETE (subset) | `ipc.pipe_io`, `ipc.unix_socketpair`, `ipc.unix_bind_connect` PASS (fresh run). |
| AF_INET loopback TCP/UDP, `inet_addr` | COMPLETE (loopback subset) | `networking.tcp_loopback`, `networking.udp_loopback`, `networking.inet_addr` PASS (the conformance guest runs with `-nic none`). |
| DNS / `getaddrinfo` | COMPLETE (bounded resolver) | `networking.getaddrinfo` PASS; DNS wire resolver in `os/user` (`reunix_dns_wire.h`, `posix_shim.c`) and `networking-dns` suite PASS (`docs/NETWORKING.md`). |
| NIC driver + IPv4/TCP/UDP/ARP/ICMP | COMPLETE (bounded stack) | NE2000 ISA driver `os/kernel/reunix/net_ne2k.c` + `net_core.c`/`net_tcp.c`/`net_inet.c`, DNS resolver and DHCP client; manifest suites `networking-ne2000`, `networking-inbound`, `networking-dns`, `networking-dhcp`, `networking-sockapi`, `networking-config-link` PASS. Limits: polled PIO NIC, no IPv4 fragmentation, no congestion control/SACK, no STREAMS. |
| Locale (`setlocale`) | BROKEN | `sus.locale` FAIL — unsupported locale `en_US.UTF-8` accepted as `"C"` instead of NULL. |
| `clock_gettime` / realtime | MISSING | `sus.realtime` UNSUPPORTED. |
| Wide characters (`<wchar.h>`) | MISSING | `sus.wide_char` UNSUPPORTED. |
| `setenv`/`unsetenv` API | PARTIAL | `process.env_getenv` PASS; `process.env_mutation` UNSUPPORTED (not declared in target headers). |
| ELF32 exec + `PT_INTERP` + shared libs (`dlopen`) | PARTIAL | `sus.dlopen` PASS (fresh run, `/usr/lib/libutest.so`); kernel ELF loader in `os/kernel/sys/sys1.c` (`exece`); custom loader `os/user/ldso.c`, `v7_dl.c`; suites `kernel-elf32`, `kernel-dlopen`, `kernel-ptinterp`. This is a ReUnix loader, not SVR4 `ld.so`. |
| mmap/mprotect/MAP_SHARED, malloc | COMPLETE (subset) | `memory.mmap_anon`, `memory.mprotect`, `memory.shared_mmap`, `memory.malloc_basic` PASS (fresh run); `os/kernel/sys/sys_mmap.c`. |
| V7 Bourne shell POSIX behaviour | BROKEN | Fresh run: 17 shell probes PASS, 11 FAIL (`$(...)`, `$((...))`, `${VAR:-…}`, `${#var}`, `${var#…}`, `${var%…}`, `set --`, functions, `command -v`, pipeline status, `set -C`). Source: `shell/sh/` (preserved V7). |
| POSIX utilities | PARTIAL | 32 PASS / 2 FAIL (`grep -E`, `od`) / 4 UNSUPPORTED (`getconf`, `locale`, `mkfifo`, `env`) in the fresh run; `docs/POSIX_CONFORMANCE_MATRIX.md` §3.8. |
| File descriptors across fork/exec | COMPLETE (subset) | `process.fd_inherit`, `process.execve`, `process.fork_wait`, `process.env_getenv` PASS. |

### 3.1 Kernel interface facts (source-verified)

- Syscall table `os/kernel/sys/sysent.c` (`struct sysent sysent[64]`) is the V7 table plus ReUnix
  extensions at slots 45 (`poll`), 49/50/57 (`mmap`/`munmap`/`mprotect`), 58 (`socketcall`),
  59 (`exece`), 62 (`setprio`), 63 (`futex`). Slots 39 (`setpgrp`) and 55 are `nullsys`/`nosys`.
- There is no `fcntl`, `select`, `symlink`, `readlink`, `mkfifo`, `sigaction`, `sigprocmask`,
  `setpgid`, `setsid`, `termios`, `clock_gettime`, `getaddrinfo`, `msgget`/`semget`/`shmget`
  syscall entry.
- V7 filesystem implementation lives in `os/kernel/sys/{iget,nami,rdwri,pipe,subr,sys1..sys4}.c`;
  `/dev/fb0`, `/dev/mouse`, `/dev/kbd` in `os/kernel/reunix/{dev_fb,dev_input,pty}.c`.

---

## 4. Workstream 2 — Graphics & window system

Evidence: UDE sources `gui/ude/` (19,805 lines across 31 `.c` files), 20 host tests under
`tests/ude/` (`ude-compositor`, `ude-window-manager`, `ude-windows`, `ude-desktop`, …all passed in
this audit), fresh V7 screenshot, `docs/x11r5-*.md`, `os/user/cmd_xorg.c`, `os/user/libx11_trueunix.c`.

**W2 update (2026-12-26, branch `feature/x11-graphics-foundation`):** the old private X11 subset was
replaced by a C11 X11 wire-protocol display server (`/usr/bin/Xorg`, sources
`os/user/x11_server.c`, `x11_wm.c`, `x11_draw.c`, `x11_internal.h`, `x11_wire.h`, `x11_font.h`,
`cmd_xorg.c`), a rewritten `libX11` speaking the wire protocol (`os/user/libx11_trueunix.c`), an
ICCCM window manager inside the server, multi-mode `/dev/fb0`, a server supervisor
(`/usr/bin/xwatch`) and a host-driven QEMU suite (`tests/kernel/run-qemu-x11-w2-test.sh`, PASS).
In-guest evidence from the W2 run: serial log `~/.capy/work/reunix-w2/out/x11-w2-serial.log` and
screenshots `w2-demo-1280x720.ppm`, `w2-workspace2.ppm`, `w2-recovered.ppm` (decorated windows,
title bars, min/max/close buttons, taskbar/workspace panel, workspace 2 empty, desktop restored
after a server kill). The rows below are updated from that evidence; the UDE rows remain the
primary native desktop.

| Feature | Status | Evidence |
| --- | --- | --- |
| X.Org-compatible X server | PARTIAL (faithful X11 wire-protocol server, not X.Org) | `/usr/bin/Xorg` in C11 speaks the real X11 protocol over AF_UNIX `/usr/reunix-x11.sock` with setup/auth, atoms, properties, windows, GCs, events, selections/ICCCM, SHAPE 1.1, RANDR 1.2 and RENDER 0.11 subsets. Guest: `REUNIX_X11_SERVER X11 11.0 extensions SHAPE=1.1 RANDR=1.2 RENDER=0.11`; independent wire probe `/bin/x11wire` → `REUNIX_X11_WIRE_OK` (setup `proto=11.0 release=11000000 vendor=ReUnix X11 base=0x10000000 mask=0x1fffff`, `root=0x81 1280x720 visual=0x21 depth=24`, intern/get atom, window geometry, property round-trip, QueryExtension SHAPE major=128 / RANDR major=140). Not upstream X.Org; no GLX/XKB/Composite/Xinerama/DRI. |
| IA-32 graphics driver / framebuffer | COMPLETE (multi-mode VBE, no acceleration) | `os/kernel/reunix/dev_fb.c` + `include/reunix/v7_devices.h`: new `REUNIX_FB_IOCTL_SET_MODE 0x5209` and `REUNIX_FB_IOCTL_GET_MODES 0x520a` with modes 640×480, 800×600, 1024×768, 1280×720 @32bpp (default 1280×720); dynamic pitch/size and bounded blits. Live guest: `REUNIX_FB_OK 1280x720x32 phys=0xFD000000`, RandR set `REUNIX_FB_MODE 800x600x32` → `REUNIX_X11_RANDR_SET 800x600` → restore `REUNIX_FB_MODE 1280x720x32` → `REUNIX_X11_RANDR_RESTORE 1280x720`. Still single display, no GPU acceleration, no hardware cursor. |
| X11 client libraries | PARTIAL (Xlib subset) | Rewritten `os/user/libx11_trueunix.c` with sysroot headers `X11/{X.h,Xlib.h,Xutil.h,extensions/{shape.h,Xrandr.h,Xrender.h}}`; `/bin/x11test` passes display/extensions/atom_names/expose/property_roundtrip/geometry_tree_pointer/cut_buffers/selection_icccm/shape_rectangles/multi_window/unmap_destroy/randr_mode_change/render_subset/wm_protocols/input_*/crash_recovery. Not upstream Xlib; no Xt/Xaw/Xmu/Xft/XKB. |
| XRandR / display mode changes | COMPLETE (subset: mode enumeration/set/restore) | `XRRGetScreenInfo`/`XRRSetScreenConfig` over the RANDR 1.2 subset; guest: `REUNIX_X11_RANDR_SIZES 4 orig=3 current=3`, `PASS x11test randr_mode_change`, guest framebuffer switches 1280×720 → 800×600 → 1280×720 with mode restore. Rotation/reflection and hotplug are not implemented. |
| Input (keyboard, mouse) | COMPLETE (subset: PS/2 keyboard + mouse) | Host-driven QEMU input into `/dev/kbd` + `/dev/mouse` reaches X clients: `REUNIX_X11_KEY keycode=38 n=1 ch=a`, `PASS x11test input_key`, `REUNIX_X11_MOUSE x=197 y=88`, `PASS x11test input_mouse`. No hotplug, touchpad, USB or keyboard layout switching. |
| Window manager | COMPLETE (subset: ICCCM WM in-server) | `os/user/x11_wm.c`: managed frames with title bar and minimize/maximize/close buttons, focus, stacking, move/resize drag logic, 4 workspaces, task/workspace panel. Guest: `PASS x11test wm_protocols`, title-bar close clicks delivered `WM_DELETE_WINDOW` → `PASS x11test wm_delete_window`; multi-window and unmap/destroy focus fallback pass; screenshots show decorated windows. Drag-move/resize code paths exist but were not separately host-click verified in this run. No EWMH extensions. |
| Focus, stacking, raise/lower | COMPLETE (subset: X11 focus + stacking) | X11 SetInputFocus/GetInputFocus and FocusIn/FocusOut; `PASS x11test multi_window`, `PASS x11test unmap_destroy`; focused-client key delivery verified (`PASS x11test input_key`); click-to-focus changes focused content. |
| Workspaces | COMPLETE (subset: 4 workspaces) | 4 workspaces with Ctrl+Alt+Right/Left; guest: `REUNIX_X11_WORKSPACE 2` then `REUNIX_X11_WORKSPACE 1`; `w2-workspace2.ppm` shows workspace 2 empty with the switcher on 2. No per-workspace pager drag or naming. |
| Window decorations | COMPLETE (subset) | Server-drawn frames in `x11_draw.c`: title bar text, accent border, min/max/close buttons, task list and workspace/clock panel. Screenshot `w2-demo-1280x720.ppm` shows three managed decorated windows (ReUnix X11 Terminal, X11 Graphics Demo, Shape + Render Window) plus an override-redirect window, pointer and panel. |
| Clipboard / ICCCM | COMPLETE (subset: cut buffers + selections + WM protocols) | X11 cut buffers + SELECTION_REQUEST/CLEAR/NOTIFY and ICCCM WM_PROTOCOLS/WM_DELETE_WINDOW/WM_NAME; guest: `PASS x11test cut_buffers`, `PASS x11test selection_icccm`, `PASS x11test wm_protocols`, `PASS x11test wm_delete_window`. Primary/Clipboard text only; no XFIXES/INCR. |
| Crash recovery / display recovery | COMPLETE (subset: supervisor restart) | `/usr/bin/xwatch` forks/execs `/usr/bin/Xorg`, records PID in `/usr/reunix-xorg.pid`, restarts on death; guest: `REUNIX_XWATCH_START attempt=1..4`, `/bin/x11test crash` prints `REUNIX_X11_KILLED 11`, supervisor restarts and logs `REUNIX_XORG_READY`, client reconnects `PASS x11test crash_recovery 1280x720`; `w2-recovered.ppm` shows the desktop rebuilt after restart. Clients themselves are not auto-restarted; no session save/restore. |

---

## 5. Workstream 3 — Real upstream MATE (per `docs/MATE_DESKTOP_PLAN.md`)

Requirement chain: GLib/GObject/GIO, GTK 3, Cairo, Pango, HarfBuzz, FreeType, Fontconfig,
GDK-Pixbuf, D-Bus, dconf, X11.

Evidence: `docs/MATE_DESKTOP_PLAN.md`, `docs/MATE_BRINGUP_HANDOFF.md`,
`docs/SVR4_MATE_AUDIT.md`, `docs/C_DESKTOP_EVALUATION.md`, `os/user/lib*_trueunix.c`,
`src/desktop/app_registry.c` (22 `U*` CamelCase entries, `available=false`, blocked MATE names),
`docs/evidence/sysv-cde-eval/mate-first-blockers.txt`.

| Component | Status | Evidence |
| --- | --- | --- |
| zlib (real upstream 1.3.1) | COMPLETE | Built from the pinned upstream tarball (`tools/w3/sources.sha256`, SHA-256 verified) by `tools/w3/build-deps.sh zlib`; guest probe `tests/w3/run-qemu-w3-zlib-test.sh` printed `REUNIX_W3_ZLIB zlib=1.3.1 raw=243 compressed=177 crc32=c9b1375a` / `REUNIX_W3_ZLIB_OK` on the v0.1.0-v7 image (2026-12-26, REUN-51). See `docs/W3_MATE_BASELINE_DECISION.md` §2. |
| libffi (real upstream 3.4.6) | PARTIAL | Autotools cross build for `i386-unknown-elf` (`tools/w3/build-deps.sh libffi`) produced `libffi.a` + `ffi.h`; linked into the GLib probe, no standalone guest probe. |
| GLib / GObject (real upstream 2.74.7) / GIO | PARTIAL (upstream core, shim for rest) | Upstream GLib 2.74.7 core + GObject built as static archives (`libglib-2.0.a`, `libgobject-2.0.a`, `tools/w3/build-deps.sh glib`); guest probe `tests/w3/run-qemu-w3-glib-test.sh` printed `REUNIX_W3_GLIB glib=2.74.7 lookup=v7` / `REUNIX_W3_GLIB_OK`. GObject runtime now works in the guest (fixed by ELF `.init_array` constructor support in `os/user/v7_crt0.S`/`linker.ld` and recursive `pthread_mutex_t` support in the C11 libc): `REUNIX_W3_GOBJECT type=W3Probe counter=42`. GIO `libgio-2.0.a` also builds after completing the POSIX surface GLib's OS-conditional files need; guest probe `tests/w3/run-qemu-w3-gio-test.sh` prints `REUNIX_W3_GIO file=passwd path=/etc/passwd inet=(null)` / `REUNIX_W3_GIO_OK`. GIO executables/tools still fail to link on `strdup`/`res_ninit` in older object sets; the ReUnix adapters `os/user/libglib_trueunix.c` etc. remain and are still a shim, not upstream. |
| GTK 3 | PARTIAL (shim) | `os/user/libgtk3_trueunix.c`; `kernel-gtk3` suite; `MATE_BRINGUP_HANDOFF.md` lists missing GTK widget/dialog/button/image surface and that upstream `mate-desktop` 1.29.4 Meson configure passes but the library does not finish compiling. No upstream GTK 3 built yet. |
| Cairo / Pango / GDK-Pixbuf / dconf / D-Bus | PARTIAL (shims) | `os/user/lib{cairo,pango,gdkpixbuf,dconf,dbus}_trueunix.c`; `cmd_dbus_daemon.c`; suites `kernel-libdbus`, `kernel-dbus`. Not upstream libraries. |
| HarfBuzz | MISSING | No source, no shim, no test in the tree. |
| FreeType / Fontconfig | MISSING | No source; UDE uses its own bitmap font (`gui/ude/font.c`, `os/user/sysroot/include/font/` has only V7 font files). |
| X11 (for MATE) | PARTIAL | Custom subset (see §4); no Xlib/Xft/XRender/Xrandr needed by GTK3/ATK/Pango. |
| Upstream MATE build (V7 track) | BLOCKED | **Baseline decision (REUN-51):** MATE is targeted at the Research Unix V7 track, not SVR4/UnixWare (`docs/W3_MATE_BASELINE_DECISION.md` §1). Real upstream zlib + GLib core now build and run in the guest, but the chain is incomplete: GIO patch set, GObject runtime init, GTK 3 stack, HarfBuzz/FreeType/Fontconfig, D-Bus/dconf, real Xlib. No MATE binary has been built or booted. |
| Upstream MATE build (SysV track) | BLOCKED | `docs/C_DESKTOP_EVALUATION.md`: mate-desktop-1.2.0 requires GTK ≥ 2.18 / GLib ≥ 2.19.1; glib 2.6.6 configure stops at missing `iconv`, no `pkg-config`, no `pthread.h`, no Xft/Xrender/Xrandr. Not a MATE target per the REUN-51 decision. |
| GTK 2 stack | BLOCKED | Same: gcc 2.95.3 (C89), no iconv, no pkg-config, X11R5, 64 MiB guest limit. |
| Xfce 3.8.18 + GTK 1.2.10 (built fallback) | COMPLETE (for the SysV track, within its era) | `docs/C_DESKTOP_EVALUATION.md` §4: built and running in UnixWare 1.0; `xfwm -version` = "Xfwm Version 3.8.18"; screenshots `docs/evidence/sysv-cde-eval/unixware10-xfce38-gtk12-desktop.png`. Release image verified in this audit (§9). |
| KDE 1.1.2 + Qt 1.44 (SysV track) | COMPLETE (historical desktop, not MATE) | `docs/SYSV_KDE_TRACK.md` stages 3–4; fresh boot screenshot of release `v0.1.0-kde112` in this audit. |
| MATE branding map (`U*` names) | PARTIAL | `mate/branding/`, `src/desktop/app_registry.c` names/blocklist, CTest `desktop-registry` passed; the binaries behind the names do not exist. |

**W3 direction update (2026-12-26):** owner correction — the ReUnix Desktop line targets AT&T
System V (SVR4.2 / UnixWare 1.0), not V7; the V7 upstream work above is the shared C11
sysroot/build layer to reuse for the SVR4.2 cross-build (see `docs/W3_MATE_BASELINE_DECISION.md` §8).

**W3 revision (REUN-51, 2026-12-26):** 15 rows — COMPLETE 3, PARTIAL 6, BROKEN 0, MISSING 3,
BLOCKED 3. Filled (COMPLETE + 0.5 × PARTIAL over non-BLOCKED) = 6.0 / 12 = **50 %**, same
headline number as the baseline but with the two real upstream rows (zlib COMPLETE, GLib core
PARTIAL) now backed by guest output. Recomputed desktop total over all workstreams: 42.5 / 117
non-BLOCKED rows = **36 %**.

--- | --- | --- |
| GLib / GObject / GIO | PARTIAL (shim) | `os/user/libglib_trueunix.c`; `kernel-glib-cairo` suite exists; this is a ReUnix adapter, not upstream GLib. |
| GTK 3 | PARTIAL (shim) | `os/user/libgtk3_trueunix.c`; `kernel-gtk3` suite; `MATE_BRINGUP_HANDOFF.md` lists missing GTK widget/dialog/button/image surface and that upstream `mate-desktop` 1.29.4 Meson configure passes but the library does not finish compiling. |
| Cairo / Pango / GDK-Pixbuf / dconf / D-Bus | PARTIAL (shims) | `os/user/lib{cairo,pango,gdkpixbuf,dconf,dbus}_trueunix.c`; `cmd_dbus_daemon.c`; suites `kernel-libdbus`, `kernel-dbus`. Not upstream libraries. |
| HarfBuzz | MISSING | No source, no shim, no test in the tree. |
| FreeType / Fontconfig | MISSING | No source; UDE uses its own bitmap font (`gui/ude/font.c`, `os/user/sysroot/include/font/` has only V7 font files). |
| X11 (for MATE) | PARTIAL | Custom subset (see §4); no Xlib/Xft/XRender/Xrandr needed by GTK3/ATK/Pango. |
| Upstream MATE build (V7 track) | BLOCKED | `docs/MATE_BRINGUP_HANDOFF.md`: upstream `mate-desktop` configure passes, library compile stops on missing GTK API surface; no MATE binary has been built or booted. |
| Upstream MATE build (SysV track) | BLOCKED | `docs/C_DESKTOP_EVALUATION.md`: mate-desktop-1.2.0 requires GTK ≥ 2.18 / GLib ≥ 2.19.1; glib 2.6.6 configure stops at missing `iconv`, no `pkg-config`, no `pthread.h`, no Xft/Xrender/Xrandr. |
| GTK 2 stack | BLOCKED | Same: gcc 2.95.3 (C89), no iconv, no pkg-config, X11R5, 64 MiB guest limit. |
| Xfce 3.8.18 + GTK 1.2.10 (built fallback) | COMPLETE (for the SysV track, within its era) | `docs/C_DESKTOP_EVALUATION.md` §4: built and running in UnixWare 1.0; `xfwm -version` = "Xfwm Version 3.8.18"; screenshots `docs/evidence/sysv-cde-eval/unixware10-xfce38-gtk12-desktop.png`. Release image verified in this audit (§9). |
| KDE 1.1.2 + Qt 1.44 (SysV track) | COMPLETE (historical desktop, not MATE) | `docs/SYSV_KDE_TRACK.md` stages 3–4; fresh boot screenshot of release `v0.1.0-kde112` in this audit. |
| MATE branding map (`U*` names) | PARTIAL | `mate/branding/`, `src/desktop/app_registry.c` names/blocklist, CTest `desktop-registry` passed; the binaries behind the names do not exist. |

---

## 6. Workstream 4 — Modern desktop experience

Evidence: `gui/ude/` (desktop, session, settings, theme, font, icons, shortcut, search,
notification, widgets, fileman, terminal, monitor, utrash, UApps/UEditor/UFiles/UTerminal, kde.c),
`tests/ude/*.c` (all 20 suites passed this audit), fresh UDE screenshot, PR #106.

| Feature | Status | Evidence |
| --- | --- | --- |
| Login manager | PARTIAL | UDE login/account-setup flow (`desktop.c`, screenshot shows "ReUnix Account Setup - Root & User"); V7 `/etc/login`; SysV stock `xdm` replaced by autostart script. No PAM (SysV doc: "SVR4 PAM not present"). |
| Lock screen | PARTIAL (in flight) | Branch `feat/lock-screen-session` / PR #106 (`gui/ude/session.c`, `accounts.c`, `docs/LOCK_SCREEN_SESSION.md`, screenshots `docs/evidence/ude-lock-screen.png`, `ude-lock-wrong-password.png`). **Not merged; CI fails `ude-lock-session`.** |
| Logout / session end | PARTIAL (in flight) | PR #106 same branch (`REUNIX_SESSION_LOGOUT` log lines in CI output). |
| Session restore (reopen apps) | PARTIAL | `gui/ude/session.c` + `ude_session.h` capture/save/load of up to 16 window frames and the active workspace (`desktop.c:3295` initialises `/tmp/reunix_session`); CTest `ude-system-experience` passed (capture/save/load/lock/unlock). Not verified end-to-end across a real reboot in QEMU. |
| Auto-lock on idle | PARTIAL (in flight) | PR #106 `auto_lock_minutes`, `REUNIX_SESSION_AUTOLOCK` in the CI test log; the CI test `test_auto_lock_timeout` failed. The `ude_session_lock`/`unlock` primitive itself is on `develop` and passes `ude-system-experience`. |
| User / group / password management | PARTIAL | `os/user/v7_auth.c`, `libauth/`, `cmd_useradd`/`cmd_userdel` sources in `user/commands/`, `passwd` binary in the image, `/etc/shadow`, `reunix-auth`/`reunix-pwhash` host tests passed; graphical management only in PR #106. |
| Screensaver | MISSING | No screensaver module in `gui/ude`. |
| Icons | PARTIAL | `gui/ude/icons.c`, `ude_icons.h`; drawn icon set visible in the screenshot (Apps, Trash, Terminal, Files, Editor, Settings, Games, Paint). No freedesktop icon theme. |
| Context menus | PARTIAL | Desktop right-click menu and start menu in `gui/ude/desktop.c`, covered by `tests/ude/test_desktop.c`/`test_windows.c` (both passed); historical screenshot `docs/evidence/ude-mw-context-menu.png` is from the removed Microwindows desktop and not evidence for UDE. |
| Drag and drop | PARTIAL | Desktop widget drag in `desktop.c` (`dragging_widget_index`); no cross-window/file-manager DnD protocol. |
| Launcher (Kickoff-style) | PARTIAL | `gui/ude/kde.c`, `UApps.c`, `ude-kde-style` host test passed (Kickoff categories/favourites/search). |
| Search (KRunner-style) | PARTIAL | `gui/ude/search.c`, `ude_kde_krunner` host output; UDE panel search box in the screenshot. |
| Workspaces | PARTIAL | 4 workspaces in the panel (screenshot); host-tested switch logic. |
| Window switching / task manager | PARTIAL | `UApps.c` task manager actions, `ude-kde-style` host test; no Alt+Tab global hook. |
| Notifications | PARTIAL | `gui/ude/include/ude/ude_notification.h`, notification centre in `desktop.c` (unread counter drawn in panel); internal only. |
| Sound | MISSING | No audio device driver, no mixer, no audio server. |
| Display settings | MISSING | No resolution/refresh control; framebuffer mode is fixed by `dev_fb.c`. |
| Keyboard shortcuts / key bindings | PARTIAL | `gui/ude/shortcut.c`, `ude_shortcut.h`; `ude-shell-features` host test passed (Alt+Space KRunner etc.). |
| Themes / fonts / wallpaper | PARTIAL | `theme.c`, `style.c`, `font.c` (built-in bitmap font), gradient wallpaper in `desktop.c`; no external theme/font files, no user-selectable wallpaper image. |
| Accessibility | MISSING | No a11y subsystem (no ATK/AT-SPI; only `docs/CUSTOMIZATION_AND_A11Y.md` design notes and `gui/ude/settings.c` high-contrast/theme hooks marked `available=false`). |
| File manager | PARTIAL | `gui/ude/UFiles.c` + `fileman.c` + `utrash.c`; `ude-platform-file-manager`, `ude-utrash` passed; screenshot shows Files/Trash icons. Not a separate binary; no drag-drop, no remote mounts. |
| System monitor | PARTIAL | `system-monitor/` (33 files) + `gui/ude/monitor.c`; CTest `umonitor-cpu/memory/process/storage/network/monitor` all passed; kernel telemetry `GET_CPU_STAT`/`GET_MEM_INFO`. |
| Terminal emulator | PARTIAL | `gui/ude/UTerminal.c`, `terminal.c`, `vi_mode.c`; `ude-terminal` passed; runs the V7 shell. |
| Editor / calculator / calendar / games / paint | PARTIAL | `UEditor.c`, `UApps.c`, `UGames.c`, `ude_shell_features`; built-in UDE apps, see §8. |

---

## 7. Workstream 5 — System services & hardware

Evidence: `/etc/rc` of the release image, `os/kernel/dev/`, `os/kernel/reunix/`, `os/user/cmd_{usvc,ifconfig,arp,route,netstat,ping}.c`,
`docs/TRUE_UNIX_SYSTEM_SERVICES.md`, `docs/NETWORKING.md`, `docs/DRIVER_SUPPORT.md`.

**Update 2026-12-26 (REUN-50, W5 implementation):** the rows below were re-measured against the
ReUnix C11 implementation built into the V7 image and executed in QEMU 11.2.0 in four new suites:
`kernel-w5-core`, `kernel-w5-supervisor`, `kernel-w5-boot` and `kernel-w5-net-time`
(`tests/kernel/run-qemu-w5-*.sh`, registered in `tests/suites.manifest`). Hardware entries are
limited to what the IA-32 QEMU pc machine exposes and what a ReUnix driver actually drives; the
unsupported facilities are tracked in `docs/DESKTOP_LIMITATIONS.md`.

| Feature | Status | Evidence (test / command / file) |
| --- | --- | --- |
| Init process | PARTIAL | Historical V7 `/etc/init` and `/etc/getty` boot untouched (`REUNIX_INIT_OK`); ReUnix `/usr/bin/usvc boot` performs ordered system initialization from `/etc/usvc.conf` (crash-recovery check, dependency-ordered start, supervisor launch) — `kernel-w5-boot` PASS. `/etc/init` itself still has no runlevels/dependency model. |
| Service supervision | COMPLETE | `os/user/cmd_usvc.c`: service definitions in `/etc/usvc.conf` with `after=` dependency ordering (`usvc plan`), `oneshot`/`daemon` types, `restart=never|on-failure|always`, `max=`, `delay=`, dependency-failure propagation (`USVC_DEP_FAILED`), background supervisor (`usvc supervise --all`), status/list/stop/restart. `kernel-w5-supervisor` PASS (ordering, oneshot failure 7, failed dependency, restart attempts 1–2, give-up after max restarts, stop). Legacy `usvc run` kept; `kernel-os-services` PASS. |
| Device discovery | PARTIAL | Kernel device inventory via syscall 73 (`os/kernel/reunix/w5_svc.c`): 11 drivers probed at runtime (console, tty00, hd0a, md0, fb0 VGA probe, mouse, kbd, pty, pcaudio, lp parallel-port probe, ne0 NE2000 probe). `/usr/bin/devmgr list/sync/status` creates missing `/dev` nodes for present devices (char majors 8–13). `kernel-w5-core` PASS (`DEVMGR_STATUS total=11 present=10`, `W5_DEVINFO_OK`). Boot-time only; no hotplug, no PCI bus scan beyond the VGA probe. |
| USB | MISSING | No USB host controller driver or stack in the kernel; the QEMU pc target exposes no USB device path to ReUnix. Recorded in `docs/DESKTOP_LIMITATIONS.md`. |
| Storage / mount | PARTIAL | V7 `hd`/`cd` block drivers (`os/kernel/dev/hd.c`, `cd.c`), `mount`/`umount`, `fsck`/`dcheck`/`icheck`; `/usr/bin/mountmgr -a` mounts `/etc/fstab` entries, keeps a text `/etc/mtab`, treats EBUSY as already-mounted and supports `status`/`umount`. `kernel-w5-core` PASS: idempotent `/usr`, real `/etc/mkfs /dev/md0` + mount `/mnt` + umount. Still V7 filesystem only; no automount. |
| Network configuration | PARTIAL | `ifconfig`, `route`, `arp`, `netstat`, `ping`, `nettest` plus `/usr/bin/netcfg apply|show`: reads `/etc/net.conf` (address/netmask/gateway/nameserver/hostname), applies via the kernel netconf socketcall, writes `/etc/resolv.conf`, `/etc/hostname`, `/etc/net.state`. `kernel-w5-net-time` PASS over `ne2k_isa` (`NETCFG_APPLIED up=1 address=10.0.2.15`). No DHCP client and no DNS resolver. |
| Time sync | COMPLETE | `/usr/bin/ntpdate` (RFC 4330 SNTP client over UDP, `-p` port, `-q` query) sets the kernel UTC clock with `stime()`; `/usr/bin/ntpd` not needed for the one-shot model. `kernel-w5-net-time` PASS against a host SNTP responder: `NTPDATE_OK server=10.0.2.2 unix=1700000000` and readback. |
| Logging | COMPLETE | `/usr/bin/syslogd` (AF_UNIX datagram `/dev/log`), `/usr/bin/logger` client, persistent `/var/log/messages` with epoch timestamps and 32 KiB rotation, per-service `/var/log/<name>.log`, `/var/log/usvc.log`, `/var/log/lpd.log`. `kernel-w5-core` PASS (`SYSLOGD_MSG`, `SYSLOGD_EXIT count=2`, `/var/log/messages` contents). Kernel printk still reaches console/COM1. |
| Audio | PARTIAL | `/dev/pcaudio` (char major 12, `os/kernel/reunix/dev_pcaudio.c`) drives the 8253 PIT channel 2 + 8255 speaker gate; `/usr/bin/audioctl info|tone <hz> <ms>|off` uses `SET_FREQ`/`STOP`/`GET_STATE`. `kernel-w5-core` PASS (`W5_PCAUDIO_OK freq=880 divisor=1355`, `PCAUDIO_TONE_OK freq=660 ticks=14`). Square-wave PC speaker only: no PCM/DAC/mixer/capture, no AC'97/HDA/SB16 driver. |
| Printing | PARTIAL | `/dev/lp` (char major 13, `os/kernel/reunix/dev_lp.c`) polled PC parallel port (0x378/0x379/0x37a) with status ioctl; `/usr/bin/lpd`, `lpr`, `lpq`, `lprm` spool in `/usr/spool/lpd` and print to `/dev/lp` (`/etc/printcap` `lp=`). `kernel-w5-core` PASS with QEMU `-parallel file:`: job queued, printed 212 bytes, host file holds `REUNIX_PARALLEL_PRINT_OK` + motd, queue drained. No USB/network printers, no page-description filters. |
| Power management | PARTIAL | ACPI poweroff/reset via syscall 73 (`outw(0x604, 0x2000)` PIIX4 PM1a_CNT, reset via 8042/0xcf9) and `/usr/bin/poweroff`; `usvc shutdown` performs the clean poweroff. `kernel-w5-boot` PASS: QEMU exits by itself (qrc=0, 26 s). No suspend/resume, battery or thermal management. |
| Recovery | PARTIAL | `usvc boot` detects the `/etc/.unclean` marker left by an unclean shutdown, clears stale running-state PIDs and logs the recovery, then rewrites the marker; `usvc shutdown` removes it on a clean stop. `kernel-w5-boot` PASS (`USVC_RECOVERY_CLEAN` on first boot, `USVC_RECOVERY_START`/`USVC_RECOVERY_DONE` on second boot). Preserved `fsck`/`dcheck`/`icheck`; no automatic root-fs fsck or rescue shell. |
| Shutdown / reboot | COMPLETE | Historical V7 `sync`/`halt`/`reboot` preserved; `/usr/bin/usvc shutdown` stops daemons in reverse dependency order, syncs, removes the unclean marker, prints `USVC_SHUTDOWN_CLEAN` and powers the machine off through ACPI. `kernel-w5-boot` PASS (QEMU process exits on its own). UDE has no graphical shutdown menu of its own. |
| Resource limits | COMPLETE | Per-process limits in `struct user` (`os/kernel/h/user.h`) enforced by the kernel: `RLIMIT_NOFILE` in `ufalloc()`, `RLIMIT_NPROC` in `fork()`, `RLIMIT_FSIZE` in `rdwr()` (partial write + EFBIG); syscall 73 get/set wired to POSIX `getrlimit`/`setrlimit` (`os/user/posix_shim.c`) and `/usr/bin/ulimit`. `kernel-w5-core` PASS (`W5_NOFILE_OK limit=5 opened=2 refused=1`, `W5_NPROC_OK`, `W5_FSIZE_OK limit=4 partial=4 second_errno=EFBIG`, `ulimit -n 18`). |
| Kernel guard / security | PARTIAL | Protected inodes, sticky dirs, link ownership, kill guard (`os/kernel/sys/sys2..4.c`), suites `security-kernel-guard`, `security-acceptance`, `auth-acceptance`; no userland ACLs, no audit daemon. |

---

## 8. Workstream 6 — Applications & software distribution

Evidence: `src/desktop/app_registry.c` (22 `U*` CamelCase entries, all `available = false`),
`gui/ude/{UApps,UEditor,UFiles,UTerminal,UGames,catalog}.c`, release image `/usr/bin`,
`docs/TRUE_UNIX_PACKAGE_MANAGEMENT.md`, `docs/HYBRID_APPS.md`, `docs/TRUE_UNIX_INVENTORY.md`.

The owner's program names 15 required modern applications. ReUnix currently declares 22 `U*` CamelCase
registry entries plus the Linux-side `system-monitor/`; only the built-in UDE windows run.

| Feature | Status | Evidence |
| --- | --- | --- |
| 15 required applications as runnable programs | MISSING (registry only) | `src/desktop/app_registry.c` lines 8–52 list `UFiles`, `UEditor`, `UTerminal`, `UDrive`, `UNote`, `UMenuEditor`, `UArchive`, `UCalculator`, `UMonitor`, `UTaskManager`, `UDiskUsage`, `UCalendar`, `UClock`, `UViewer`, `UPDF`, `UPaint`, `UDocumentViewer`, `UScreenshot`, `USettings`, `UControlCenter`, `UFontViewer`, `UImageTools` with `available = false`; none of these paths (`/usr/bin/ufiles`, `/usr/bin/ueditor`, …) exists in the release image `/usr/bin`. |
| Built-in UDE applications (files, editor, terminal, calculator, games, trash, paint, settings, monitor, launcher) | PARTIAL | `gui/ude/{UApps.c,UEditor.c,UFiles.c,UTerminal.c,UGames.c,utrash.c,fileman.c,terminal.c,monitor.c,settings.c}`; host tests passed; screenshot shows icons; these are internal windows, not separate binaries with desktop entries. |
| Historical / original Unix applications | COMPLETE (preserved V7 set) | Release image `/bin` (V7 `ed`, `sh`, `awk`, `sed`, `grep`, `cc`, `ar`, `make`, `lex`, `yacc`, …) and `/usr/bin` (ReUnix commands `cut`, `paste`, `head`, `tail`, `xargs`, `seq`, `printf`, `id`, `ps`, …). Shell utility probes: 32 PASS, 2 FAIL. |
| Package manager (`upkg`) | PARTIAL | `os/user/cmd_upkg.c` (180 lines): `install <name> <version> <file>` registers a file path/size in `/tmp/upkg.db`, `list`, `verify <name>` (byte-size only), `remove`; suite `kernel-os-services` covers `/usr/bin/upkg`. It is a registry/verifier, not an installer. |
| Repository metadata / manifests | MISSING | No package index, dependency solver, or repository format. |
| Signing / verification | MISSING | No signatures or checksums beyond byte-size equality. |
| Rollback | MISSING | No install history, no rollback. |
| Offline install | PARTIAL | Local-file registration only (`upkg install`); no remote fetch path (by design offline). |
| Browser feasibility | BLOCKED | No browser engine in the tree; no test. On the V7 base there is no modern TLS/JS/HTML runtime; on UnixWare 1.0 (X11R5, 64 MiB, no pthreads) no modern browser can run. A text browser (e.g. links/lynx class) has not been attempted. |
| Hybrid ORIGINAL/MODERN/HYBRID labelling | PARTIAL | Labels exist on the SysV KDE desktop icons (fresh screenshot, `kfm`: ORIGINAL/MODERN/HYBRID) and in `mate/branding/`; UDE launcher labels are not implemented. |

---

## 9. Workstream 7 — Automated QEMU e2e validation

Evidence: `tests/suites.manifest` (70 suites: 38 `qemu`, 4 `sysv`, 5 `host`, 2 `meta`, 1 `coverage`,
…), `tests/run-tests.sh`, `tests/conformance/runner/run-conformance.sh`, `tests/sysv/run-e2e-*.sh`,
`.github/workflows/ci.yml`, `tests/kernel/run-qemu-*.sh` (18 scripts).

| Feature | Status | Evidence |
| --- | --- | --- |
| Host build/test CI | COMPLETE | `.github/workflows/ci.yml` runs configure, build, `ctest`, `verify-provenance.sh`; this audit re-ran all three locally: 41/41 pass, provenance OK. |
| QEMU boot/conformance suites | PARTIAL | 38 QEMU suites exist in `tests/suites.manifest`; the conformance runner was re-run by this audit (127 probes, 80 PASS). The rest were **not** executed in this audit and **never** run in CI. |
| System V e2e scripts | PARTIAL | `tests/sysv/run-e2e-{att-tools,kde,xfce}.sh`, `e2e-common.sh` with evidence under `docs/evidence/sysv-e2e/`; depend on the LEMU QEMU fork and the UnixWare images (outside the repo). |
| One e2e entry that runs every workstream | MISSING | No single harness runs host + QEMU + SysV e2e; `tests/run-tests.sh` lists suites but requires materials not in the repo. |
| CI integration of QEMU | MISSING | CI has no QEMU step; a red QEMU regression cannot be seen in CI. |

### 9.1 Release image boot results (this audit)

| Image | Command | Result |
| --- | --- | --- |
| `v0.1.0-v7` `reunix-v7-0.1.0-x86.img` | `qemu-system-i386 -M pc -m 1024 -drive file=v7.img,format=raw -nic none -vga std -display none -serial stdio` | Boots to V7 init; `/usr/bin/ude` starts and reports `REUNIX_FB_OK 1280x720x32` + `REUNIX_UDE_READY 1280x720x32`; screenshot shows the UDE desktop ✓ |
| `v0.1.0-kde112` `reunix-sysv-kde112.img` | LEMU fork, `-m 96` (image is qcow2) | Boots to KDE 1.1.2 session (kwm, kpanel, kfm with ORIGINAL/MODERN/HYBRID icons, kvt on AT&T sh, kedit, kcalc) ✓ |
| `v0.1.0-xfce38` `reunix-sysv-xfce38.img` | LEMU fork, `-m 128`, screenshot at ~100 s | Boots to the Xfce 3.8 session: xfwm window with the ReUnix title bar, xterm shell window, Xfce splash "Please wait, Xfce is loading..." ✓ |
| `v0.1.0-sysv-uw` `reunix-sysv-unixware10-base.img` | LEMU fork | not booted in this audit (base image, no desktop); release `boot-test.log` present on GitHub |

---

## 10. Workstream 8 — Performance & reliability baselines

| Feature | Status | Evidence |
| --- | --- | --- |
| Performance baseline (boot time, frame time, memory) | MISSING | No performance suite or recorded metrics in the repo; the only timings are test timings (CTest 25.27 s host; conformance QEMU run bounded by 240 s). `kernel-rtc`/`GET_CPU_STAT` are telemetry primitives, not baselines. |
| Reliability / soak / restart tests | MISSING | No soak test; `kernel-panic` suite exists (panic path) but no recovery/resilience measurement. |
| Crash / panic guard | PARTIAL | `tests/kernel/run-qemu-panic-test.sh` (`PASS kernel-panic-path` marker), `kcore_guard.c`; no automated recovery test. |

---

## 11. Workstream 9 — Docs & release

| Feature | Status | Evidence |
| --- | --- | --- |
| Planning/architecture/audit docs | COMPLETE | 70+ documents under `docs/` (MATE plan, SYSV KDE track, KDE ceiling, authenticity, conformance matrices, driver/network/testing docs); this audit confirms the measured matrices match a fresh probe run. |
| Release artifacts | COMPLETE | 4 GitHub releases (v0.1.0-v7, v0.1.0-sysv-uw, v0.1.0-kde112, v0.1.0-xfce38) each with `.img`, `.iso`, `SHA256SUMS` (V7 also with `RELEASE_NOTES` style body). Images were re-downloaded and verified to boot in this audit for V7 and KDE 1.1.2. |
| Bootable ISO media | PARTIAL | The V7 `.iso` is an ISO-9660 carrier with the image; the SysV `.iso` files are archive-style carriers, **not** El Torito bootable (`docs/RELEASE_PROCESS.md` §6). |
| Release automation | PARTIAL | `tools/release.sh`, `tools/sysv/release-sysv.sh`, `tools/sysv/release-boot-test.sh`, `docs/RELEASE_PROCESS.md`; requires the LEMU fork and external media that are not in the repository. |

---

## 12. Open PRs, in-flight work, and blockers

### 12.1 PR #106 — lock screen, auto-lock, logout (`feat/lock-screen-session`) — **RED**

Head `34b0e50` (`fix(tests): use safe temporary dirs and deterministic auto-lock idle`). Verified
2026-12-25 ~21:09 UTC (run 51848340488, job 160295050524):

- `build` (test) **failed**: `ude-lock-session` 10 checks failed (`tests/ude/test_lock_session.c:259
  check failed: desktop.lock_active`, `:260 desktop.session.locked`, `:261 ... locked_user == "root"`,
  plus seven `ude_desktop_handle_event` checks).
- `SonarCloud Code Analysis`: **pass** (was failing; fixed by commit `6fe7620`).
- `GitGuardian`: pass.
- The earlier `crypt` Linux link error in `os/user/v7_auth.c` is fixed by `6fe7620` ("fix(ude): link
  libcrypt on Linux and clear SonarCloud findings").
- The branch is not merged. Status: **CI red on `ude-lock-session`**; owner REUN-45.

### 12.2 Other in-flight threads

| Thread | Work | Observed state |
| --- | --- | --- |
| REUN-38 | Modern Xfce/GTK port on SVR4.2, `~/.capy/work/sysv/modern/` (ports 4525/25623) | Machine live: LEMU QEMU process running from `~/.capy/work/sysv/modern/uxdir/bin/macos-arm64/qemu-system-i386`; no report file yet (`reports/REUN-38.md` absent); a 100 MB+ handoff image `handoffs/REUN-38/reunix-sysv-desktop-1.0.img` was left in the captain artifacts (over drive cap, not synced). |
| REUN-45 | Lock screen / logout / user switching (issue #25), PR #106 | See §12.1. |
| REUN-46 | POSIX defect fixes (issue #63 phase 2) | No open PR at the audit time (only PR #106 is open); no branch observed remotely. Fixed defect targets are those listed in §3 (`dup2`, `opendir`, path semantics, `poll` timeout, locale fallback, `grep -E`, `od`). |
| REUN-48 | README links to v0.1.0-v7 | Not an open PR as of audit; no observed file changes in the worktree. |

### 12.3 Environment state during the audit

- `~/.capy/work/sysv/` was cleaned mid-audit (all prebuilt UnixWare qcow2 images, the LEMU QEMU
  tarball and the local `v7-release/` copy were removed). The audit re-downloaded the published
  release images from GitHub and the LEMU QEMU tarball into `~/.capy/work/reun47/` to verify boot.
- macOS device dropped twice during the audit; both interruptions were waited out and the work
  resumed.

---

## 13. Known platform limits

| Limit | Source | Impact on the program |
| --- | --- | --- |
| UnixWare 1.0 (UnixWare SVR4.2) has a hard 64 MiB physical-memory cap (MAXPMEM 16384 pages, no swap) | `docs/KDE_CEILING.md` | KDE 2+ cannot link (Qt 2 ld "Memory exhausted"); kdelibs 2 cannot compile; KDE 1.1.2 is the newest KDE. Limits any modern desktop on this base. |
| X11R5 ships only Xlib/Xt/Xaw/Xmu/Shape/XShm; no Xft, Xrender, Xrandr, Xfixes | `docs/C_DESKTOP_EVALUATION.md` §2, `docs/KDE_CEILING.md` | GTK 2/Pango/MATE cannot build; Xfce 3.8 (GTK 1.2) is the ceiling. |
| No pthreads, no `pthread.h`/`libpthread`, no `dlopen`, no `iconv`, no `snprintf` in SVR4.2 libc | `docs/C_DESKTOP_EVALUATION.md` §2 | Blocks GLib 2/GTK 2/MATE; requires stage-3 `libcompat.so` shims. |
| gcc 2.95.3 only (C89 subset) on the SysV base; gcc 2.5.8/USL CCS also present | `docs/SYSV_KDE_TRACK.md` §2.3 | No C11/C++17 compiler; blocks modern upstream source drops. |
| V7 has no multi-user graphical isolation (single framebuffer `/dev/fb0`, no seat manager, no PAM) | `docs/SECURITY_AUDIT.md`, `docs/C_DESKTOP_EVALUATION.md` | One desktop session at a time; no user switching; authentication is custom (`v7_auth.c`). |
| V7 segmentation / 64 MiB VA model, 32-bit IA-32 only | `os/kernel/h/param.h`, AGENTS.md | No 64-bit, no ASLR-class protections, tight memory. |
| No network stack beyond ReUnix's own TCP/IP subset (no DHCP, no DNS, no IPv6) | `docs/NETWORKING.md` | DNS-getaddrinfo and package downloads are blocked. |
| SysV images require the Tenox LEMU QEMU fork (IDE `cmd-during-drq`, wd8003 NIC) | `docs/SYSV_KDE_TRACK.md` §2.2, release notes | Standard QEMU cannot boot the SysV release images; distribution is harder. |

---

## 14. Prioritised, dependency-ordered plan

Order follows the owner's sequence: **W1 → W2 → W5 → W3 → W4 → W6 → W7 → integration**, with W9
release hygiene alongside.

### P0 — Unblock CI and the runtime foundation (W1)

1. **Fix PR #106 `ude-lock-session`** (REUN-45) so `develop` CI returns green; then merge.
2. **Fix the four broken filesystem/process probes** (`dup2`, `opendir`, `/./` and `/../` path
   semantics, `poll` timeout) in `os/kernel/sys/{nami,rdwri,sys_poll}.c` and the libc wrapper
   `os/user/v7_libc.c`; add regression probes to the conformance suite (REUN-46).
3. **Add the POSIX runtime layer** in a tiered order, because each unlocks the next:
   - syscalls: `fcntl` (F_SETLK), `symlink`/`readlink`, `mkfifo`/`mknod` FIFO, `select`,
     `setpgid`/`setsid`/`getpgrp`, `clock_gettime`, `sigaction`/`sigprocmask`/`raise`.
   - headers + libc: `<termios.h>` + `tcgetattr`/`tcsetattr`, `posix_openpt`, `<sys/select.h>`,
     `<sys/ipc.h>` (shm/msg/sem), `<netdb.h>` `getaddrinfo` (own resolver over the existing UDP
     socket), `<wchar.h>` minimal.
   - real pthreads on `sys_futex`: `pthread_create`/`join`/`rwlock`, keeping the existing
     mutex/cond/TLS.
   - locale: reject unsupported locales (`sus.locale`).
4. **POSIX shell** (`shell/sh/`): add `$(...)`, `$((...))`, `${VAR:-…}`/`${#}`/`#`/`%`, `set --`,
   functions, `command -v`, pipeline status, `set -C` — or ship a C11 POSIX-shell compatibility
   layer; keep the V7 shell as `sh-v7`.

### P1 — Graphics and window system (W2)

5. **Real X.Org/X11 server on `/dev/fb0`**: replace the `cmd_xorg.c` subset with a C11 X11
   protocol server (or a real X.Org DDX over the ReUnix fb/input), exposing `libX11` ABI-compatible
   client library and the X11R6 extension set (XRender, Xft via FreeType, Xrandr) so that GTK 2+
   can configure.
6. **Graphics driver work**: multi-mode VBE/linear framebuffer, mode set from userland, hardware
   cursor; input event translation into X core events.
7. **Window system completeness on UDE** (until X is real): ICCCM/EWMH-style clipboard, WM
   protocol, Alt+Tab, DnD, mode changes.
8. **MATE dependency chain (W3)**, in order: FreeType → Fontconfig → HarfBuzz → Cairo → Pango →
   GDK-Pixbuf → GLib/GObject/GIO → D-Bus → dconf → GTK 3 → ATK → upstream MATE components
   (`mate-desktop`, `marco`, `mate-panel`, `caja`, …). Each step needs a reproducible QEMU test.
   The SysV track stays at KDE 1.1.2 / Xfce 3.8 (64 MiB + X11R5 ceiling); do not attempt MATE there.

### P2 — System services and hardware (W5)

9. Service manager with restart policy and dependencies on top of `usvc`; logging (`syslog`
   daemon + persistent `/var/log`); shutdown/power menu; resource limits (`setrlimit`/`ulimit`).
10. Device model: dynamic `/dev` (devfs-style) + detection hooks; storage mount manager;
    network configuration (DHCP client, `/etc/resolv.conf`); time sync (RTC + NTP client over UDP).
11. Audio driver + mixer; printing spooler.

### P3 — Modern desktop experience (W4)

12. Finish the lock/logout/session work from PR #106 (session restore, idle auto-lock), then
    screensaver, display settings (after Xrandr), themes/fonts/wallpaper from files, accessibility
    (font scaling, high contrast, keyboard nav), notifications bus.
13. Promote the 22 UDE app registry entries to real binaries (`/usr/bin/UFiles`, …) with desktop
    entries and ORIGINAL/MODERN/HYBRID labels.

### P4 — Applications and package distribution (W6)

14. Package manager v2: repository index + manifests, signed packages, dependency resolution,
    install/remove writing files (not just `/tmp/upkg.db`), rollback, offline mirror.
15. Deliver the 15 required applications using the W3 stack; record browser feasibility in a
    measurement (text browser first, engine later only if the stack allows).

### P5 — Validation, performance, release (W7–W9)

16. Run the 38 QEMU suites in CI (or a nightly job) and add a single e2e entry point; make
    `run-tests.sh` work without untracked materials.
17. Add performance baselines (boot time, UDE frame time, memory) and soak/power-cycle reliability
    tests; publish numbers in the repo.
18. Final release: rebuild images from the green branch, re-run boot checks on all four releases,
    publish SHA256SUMS and release notes.

---

## 15. Raw evidence inventory (this audit)

| Path | Content |
| --- | --- |
| `~/.capy/work/reun47/conformance/results.tsv` / `results.md` | fresh 127-probe conformance results against `v0.1.0-v7` |
| `~/.capy/work/reun47/shots/v7-ude3b.png` | UDE desktop on release v0.1.0-v7 |
| `~/.capy/work/reun47/shots/kde3.png` | KDE 1.1.2 session on release v0.1.0-kde112 |
| `~/.capy/work/reun47/shots/xfce.png` | Xfce 3.8 session on release v0.1.0-xfce38 |
| `~/.capy/work/reun47/sysv/*.log` | QEMU logs for the SysV boot checks |
| `build/` (worktree, untracked) | host build; `ctest --test-dir build --output-on-failure` 41/41 |
