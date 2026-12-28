# KDE on ReUnix — Feasibility and Base Evaluation

- **Status:** Research complete; recommendation pending owner decision (see ADR-005).
- **Scope:** Evaluate "KDE desktop for ReUnix" against the Research Unix V7 / IA-32 baseline and the AT&T System V candidates in issue #62. This document changes no product code.
- **Evidence basis:** repository trees at `integration/v7-baseline` `5678e39`, GitHub trees of `calmsacibis995/usl-svr42` at `fe51183e3855ff974c1d0ecd38b8e9e00896ca36` (20,944 entries) and `calmsacibis995/svr4-src` at `7dabeda6fc` (13,418 entries), `illumos/illumos-gate`, `oracle/solaris-userland`, and published KDE compiler/platform requirements. No build or runtime claim is made for anything not listed as verified.

## 1. What KDE actually requires

KDE is not one program. It is a stack with separate OS requirements at each layer.

| Layer | Components | What it needs from the OS |
|---|---|---|
| KDE applications/Plasma shell | `plasma-desktop` (shell), `plasma-workspace` (KRunner, panel, lock screen), System Settings, Dolphin, Konsole, KDE Gear apps | All layers below, plus a session manager, configuration storage, D-Bus services, and `/proc`-like process information |
| KDE Frameworks (KF5/KF6) | KConfig, KCoreAddons, KIO, Solid, KWindowSystem, KI18n, KNotifications, Kirigami, Plasma Framework | C++ runtime and standard library, filesystem, threads, sockets, D-Bus, udev/device enumeration, shared libraries (`dlopen`), dynamic loader |
| Qt | QtCore, QtGui, QtWidgets, QtDBus, QtNetwork, QtQuick/QML/Declarative, QtWaylandClient | C++ runtime, pthreads, POSIX signals/timers, `mmap`, ELF shared objects, `poll`/`select`, locale/Unicode, X11 (`libX11`/`libxcb`) or Wayland client libraries, fontconfig/freetype/harfbuzz, OpenGL/EGL (for Qt Quick scene graph) |
| Window manager / compositor | KWin X11 or `kwin_wayland` | X11: X server, xcb, XRender/XComposite/XDamage. Wayland: DRM/KMS, GBM + EGL/OpenGL ES, libinput, libudev, xkbcommon, Wayland protocols, logind/elogind session API, D-Bus, and a DRM device (or software path via a virtual DRM driver) |
| System services | D-Bus daemon, udev, logind or elogind, polkit, fontconfig, shared-mime-info, Optional: PulseAudio/PipeWire, udisks | Unix domain sockets (including abstract namespace on Linux), `/sys` and `/dev` device enumeration, a session/seat service, a compliant `/proc`, a Linux-like `epoll`/`futex`/`eventfd` in modern Qt/KDE code |

### Generations, versions, and practical floors

| KDE generation | Qt / language | Display | ISA | Realistic floor |
|---|---|---|---|---|
| KDE 1.0–1.1.2 (1998–1999) | Qt 1.4x; pre-standard C++ (g++ 2.7 / egcs 1.1 era) | X11R6 (Xlib/Xt) | i386 and other Unix | ~32 MB RAM minimum, 64 MB recommended in 1998; ~30–50 MB disk; requires a writable root filesystem, `fork`/`exec`, UNIX-domain sockets, `mmap`, dynamic loader, and a C++ compiler |
| KDE 2.x / KDE 3.0–3.5 (2000–2008) | Qt 2 / Qt 3.3.2+; C++98 (gcc 2.95–3.3) | X11 (X11R6, later X.Org); XRender, Xft/fontconfig recommended; KDE 3 uses DCOP, not D-Bus | i386 | ~128–256 MB RAM, hundreds of MB disk; pthreads, ELF shared libraries, `mmap` |
| KDE 4 / Plasma 4 (2008–2014) | Qt 4.8; C++98/03 | X11 | i386/x86-64 | ~512 MB RAM; shared libs, pthreads, D-Bus |
| Plasma 5 (2014–2023) | Qt 5.15 (KF5 ≥ 5.91 requires Qt 5.15.2); C++11 | X11 or Wayland; `kwin_wayland` needs DRM/KMS, GBM/EGL, libinput, udev, xkbcommon, logind/elogind, D-Bus | i386 builds existed with Qt 5.15 | ~1.5–2 GB RAM; software rendering possible but slow |
| Plasma 6 (2024–) | Qt 6.7+ (KF6 6.25 in 2026 requires Qt 6.9); C++20 (GCC 12+ / Clang 14+) | Wayland-first; X11 apps through Xwayland; KWin DRM backend uses libdrm ≥ 2.4.116, libinput ≥ 1.26, udev, GBM, EGL, Wayland ≥ 1.22, xkbcommon, logind/elogind | x86-64/arm64 (Qt 6 has no official 32-bit x86 builds) | 2 GB RAM minimum, 4 GB practical, ~10 GB disk |

Key facts behind the table:

- KF6 requires a C++20-capable compiler (GCC 12 / Clang 14 or newer) and follows the last three Qt minor releases; KF 6.25.0 requires Qt 6.9.0.
- Plasma 6 requires Qt 6.6 or newer; current KWin builds require `Wayland`, `Libinput`, `UDev`, `Libdrm` and `gbm`.
- `kwin_wayland`'s DRM backend needs a logind session implementation (systemd-logind or elogind) to open DRM devices; there is no built-in seatd backend in KWin 6. A System V replacement would have to provide that D-Bus API or patch KWin.
- KDE 3.5's own requirements list Qt ≥ 3.3.2, an X server, and XRender/Xft/fontconfig/freetype for anti-aliased fonts.
- Qt 6 supports x86_64 and arm64 on Linux; Qt 5.15 was the last official 32-bit x86 series. The target ISA matters: ReUnix's V7 track is IA-32 only.

## 2. Reality check against the two AT&T candidates

### 2a. Research Unix V7 / IA-32 as it stands: no KDE generation can run

Measured from the baseline tree:

- **Memory/process model:** V7-derived kernel with `MAXMEM = (64*48)` 4 KiB clicks (12 MiB per-process core cap as documented in `os/kernel/h/param.h`), 64 MiB user virtual range, `NPROC = 150`, `NOFILE = 20`, `NSIG = 17`, `HZ = 60`. It uses V7 core allocation and swap, not demand-paged VM with copy-on-write.
- **Experimental modern syscalls:** `sys_mmap.c` (page-table-backed, 16 shared regions `K_MAX_SHM`, `futex`), `sys_poll.c`, `sys_socket.c` (AF_UNIX plus AF_INET loopback, and a bounded NE2000 + IPv4/ARP/ICMP/UDP/TCP stack in `os/kernel/reunix/net_*.c` with no STREAMS), `pty.c`, ELF32 `ET_EXEC`/`ET_DYN` + `dlopen` via `v7_dl.c`/`ldso.c`, and a `v7_pthread.c` shim. These are useful for UDE and test programs but are not a POSIX runtime.
- **Userland:** freestanding V7 C library (`os/user/v7_libc.c`) plus headers; no libstdc++, no C++ compiler in the guest, no general-purpose shared-library ecosystem.
- **Graphics:** `/dev/fb0`, `/dev/mouse`, `/dev/kbd` drivers only; single-process UDE compositor. No X11 server, no Wayland compositor, no DRM/KMS, no libinput/udev.
- **System services:** no D-Bus daemon (only a reference-only offline shim in `os/user/cmd_dbus_daemon.c`), no device manager, no session/login service, no `/proc` filesystem.

Even KDE 1.0 needs X11R6, a C++ toolchain and runtime, dynamic libraries, ~32 MB of working memory and UNIX-domain sockets. The repository's own X11R5 audit (`docs/x11r5-portability-audit.md`, `docs/x11r5-poc-results.md`) could not compile a single Xlib file on a modern host and documented the missing sockets/STREAMS, `select`, timers, and framebuffer DDX. Porting an X server to V7 is itself a multi-year kernel and userland project; porting KDE on top of it is not feasible.

**Verdict:** KDE 1 through Plasma 6 require capabilities the V7/IA-32 kernel does not have and cannot provide within its current memory model. This remains true with V7's experimental `mmap`/`dlopen`/pthread shims.

### 2b. AT&T System V candidates referenced by issue #62

| Candidate | What exists (verified) | IA-32 / QEMU | X11/GUI heritage | Licensing / provenance |
|---|---|---|---|---|
| `calmsacibis995/usl-svr42` (SVR4.2) | 20,944 path entries: `common/uts` + `i386/uts` (1,032) + `i386at/uts` (633) kernel/drivers; `i386/lib/libc` with `rtld`; command userland; compiler toolchain sources under `*/cmd/sgs`; `common/X11R5` (5,447 entries) with DIX/DDX/MI server, `sdd/vga16` and `sdd/vga256` drivers, Xlib/Xt/Xaw/Xol, `uslclients/{olwm,dt*,xterm,xdm}` and `olpkg.oam` Open Look desktop | i386/i386at trees present; SVR4.2 VGA16 X server config uses `/dev/console` + VGA16; historical boot in QEMU is plausible but **not verified in this repo** | Complete historical Open Look stack (X11R5 server, Xol/Open Look toolkit, `olwm`, DeskSet-style `dt*` clients). **No Motif (`libXm`) in the tree.** | No repository-level license; files carry "Copyright (c) ... UNIX System Laboratories, Inc." and "UNPUBLISHED PROPRIETARY SOURCE CODE" notices. X11R5 files also carry MIT/X Consortium notices. Public hosting does not grant redistribution rights. Latest commit "Restored destroyed filenames (#1)" (2026-01-07) is a provenance risk: filenames may have been reconstructed. |
| `calmsacibis995/svr4-src` (SVR4 Version 3, i386) | 13,418 path entries: `uts/i386` (1,253), libc, commands, `:mk` build scripts, `proto/i386/README`; **no X11 tree** | i386 SVR4 v3; README links a third-party installation image on archive.org (not verified) | None in-tree | No repository-level license; same USL/AT&T proprietary lineage |
| `illumos/illumos-gate` | Modern OpenSolaris-derived OS; CDDL 1.1 | x86-64; not IA-32 | Modern X11/Wayland-capable reference, but no AT&T source | CDDL 1.1. **Not AT&T code** — reference only, per issue #62 |
| Oracle Solaris 11.4 | Proprietary OS; `oracle/solaris-userland` is a CDDL build-recipe repo for 302 FOSS components, not the OS kernel | x86-64 | Modern Solaris desktop reference | Component-level licenses; kernel/OS source not open source |

**System V verdict:**
- SVR4.2 is the only candidate that gives a historically AT&T-licensed (USL) i386 kernel, userland and X11/Open Look desktop in one tree. SVR4 v3 is a kernel/userland base without a display stack.
- Both repositories are source-availability artifacts of proprietary products; redistribution and modification rights for the USL files are unresolved. Under issue #62's own rules, no USL source may enter ReUnix until component-level rights are verified.
- Building SVR4.2 from source requires a legacy SVR4 host (CSDS compiler, SVR4 Imake/a.out-ELF binutils); on a modern host it needs a cross-toolchain port. Booting a historical SVR4.2/v3 image in QEMU is the shorter first feasibility test.
- Issue #62's x86-64 port has not started. Modern KDE (Plasma 5/6) expects Linux kernel interfaces (DRM/KMS, udev, logind, epoll/futex, `/proc`, `/sys`) and a glibc-class C++20 userspace; none exists on SVR4 or in the repository.

## 3. What the repository already contains that points at KDE

| Artifact | Branch / commit | What it is | Status |
|---|---|---|---|
| "KDE-style UDE desktop shell, panel, widgets, and launcher" | `feat/microwindows-desktop` commit `a04ab58` | Edits `gui/mw/mw_desktop.c`, `mw_ui.c`, `mw_ui.h`; source comment describes "KDE Breeze-style controls, vector icons, and the fixed app registry" | Archived Microwindows lineage; not on baseline |
| "Plasma-inspired launcher & themes" | `feat/microwindows-desktop` commit `2488723` | Plasma 6-inspired wallpapers, "Nexus Wave", Plasma-style system-tray pill, themes; evidence screenshots | Archived Microwindows lineage; not on baseline |
| Native UDE theme registry | `gui/ude/theme.c` on restored UDE (PR #67, commit `aa07aa9`) | Eight palettes including **Breeze** and **Breeze Dark**, described in-source as "KDE-inspired palettes"; panel/dock/launcher/settings/overview/lock-screen | UDE restoration is on open PR #67; not yet on `integration/v7-baseline` |
| Native UDE shell design | `docs/GUI_ARCHITECTURE.md`, `docs/UDE_IMPLEMENTATION_PLAN.md` on `origin/develop`/`feat/modern-ude`; `docs/DESKTOP_ARCHITECTURE.md`, `docs/UDE_DESKTOP.md` on restored UDE branches | C11 UDE over `/dev/fb0`, `/dev/mouse`, `/dev/kbd`; explicitly no X11/MATE/GTK/D-Bus in V7 | Reference/design; `GUI_ARCHITECTURE.md` and `UDE_IMPLEMENTATION_PLAN.md` are not on the baseline tip |
| True Unix compatibility shims | `os/user/lib*_trueunix.c` (7 libraries, 8,718 lines total with `cmd_xorg.c` and `cmd_dbus_daemon.c`), `os/user/sysroot/include/*`, `tools/build-trueunix-sysroot.sh` | ReUnix-authored C11 subsets of GTK3/GLib/cairo/Pango/X11/D-Bus plus a custom `/usr/bin/Xorg` and offline `dbus-daemon` | Present on baseline but **reference-only** per ADR-002; precedent for a compatibility shim, and a warning: these are not upstream GTK/MATE and upstream MATE did not compile |
| X11R5 and SVR4 audits | `docs/x11r5-*.md`, `docs/SVR4_MATE_AUDIT.md`, `docs/UNIX_SOURCES.md` | Portability, licensing, dependency matrix, failed PoC compile results, upstream repository catalogue | Baseline docs; reference only |
| KDE-pointing UDE features | restored `gui/ude` (64 files) and tests (22 files) on PR #67 | Panel/dock, launcher, system settings, search, overview, notification centre, lock screen, file manager, terminal, themes | Needs PR #67 merged before feature work |

## 4. Three delivery paths

### Path A — KDE experience on the native C11 UDE desktop (runs on V7 now)

- **What:** Keep UDE as the desktop; deliver the KDE look and workflow in native C11: Breeze/Breeze Dark as default themes, KDE-style panel and application launcher, KRunner-style search, Dolphin-style file manager, System Settings-style control centre, Konsole-style terminal, session/lock screen.
- **Is the OS core still AT&T Unix code?** Yes — Research Unix V7 kernel and userland remain the base; UDE is clearly labelled ReUnix C11 project code. No third-party desktop stack is linked into the kernel or base image.
- **C11-only rule:** Fully preserved. Everything is C11 over the existing framebuffer/input ABI.
- **Cost:** Low to moderate: weeks to a few months of feature and polish work on top of restored UDE; no new kernel prerequisites beyond what PR #67 already builds.
- **Risk / caveat:** This is **not KDE code**. Calling it "KDE" would be inaccurate; "KDE-style UDE desktop" is the honest label. No Qt/KDE application compatibility.
- **Prerequisites:** Land PR #67 (UDE restore) first; the KDE-style Microwindows/Plasma-inspired commits remain archival history for reference.

### Path B — Real KDE userland on an AT&T System V base

Two very different sub-paths:

**B1 — Historical KDE 1.x/Qt 1.4 on SVR4.2 IA-32 (only genuinely AT&T+real-KDE route with a realistic ceiling)**

What must be built/obtained first:
1. A reproducible SVR4.2 IA-32 system (or boot a historical SVR4.2/v3 image in QEMU) and a documented license decision for USL files.
2. A working C++ toolchain targeting SVR4 i386 (port g++ 2.95-era or a modern cross-compiler; SGS is a C toolchain) and the runtime/libstdc++.
3. X11 server and client libraries: SVR4.2 ships X11R5 with VGA16/VGA256 DDX, Xlib, Xt, Xaw/Xol and `olwm`. KDE 1 expects X11R6-era APIs, so either port X11R6 or backport KDE's X11R6 dependencies to X11R5.
4. Qt 1.4x and KDE 1.1.2 (`kdesupport`, `kdelibs`, `kdebase`: `kwin`, `kpanel`, `kdesktop`, `kfm`) built against that X11 and C++ toolchain; add Xpm and image/font libraries as required.
5. Session startup from SVR4 init/login and QEMU keyboard/mouse/VGA validation; then userland apps.

Milestone ladder: M0 boot SVR4.2 i386 in QEMU with raw log → M1 X11R5 server starts and an X client renders → M2 C++ toolchain compiles a Qt 1.4 smoke program → M3 Qt 1.4 builds; X11R6 gap resolved → M4 KDE 1.1 libraries/core build → M5 KDE 1 session (`kdesktop`/`kpanel`/`kwin`) runs in QEMU → M6 KDE 1 apps and a documented user workflow.

- **OS core still AT&T Unix?** Yes for the SVR4.2 branch itself, but that is a **separate System V track**; it is not the V7 kernel and must stay on separate branches per ADR-003. Whether the project ships USL code depends on the licensing decision.
- **C11-only rule:** The SVR4 kernel/userland is historical C code; KDE is C++ (KDE 1, Qt 1.4) and requires a documented exception for an optional, userland-only desktop stack. The C11 rule would continue to bind ReUnix-authored OS code.
- **Cost:** Realistically **12–36 person-months** for a minimal KDE 1 working session (toolchain port, X11R6 gap, Qt 1.4 port, KDE 1 port, QEMU validation), with high legacy-toolchain risk. KDE 2/3 on SVR4 adds C++98 compiler, XRender/fontconfig/freetype, pthreads/shared-lib work: multiple additional years.

**B2 — Modern KDE Plasma 5/6 on a System V-derived OS**

- Requires DRM/KMS + GBM/EGL (with a virtual or GPU driver), libinput/evdev, udev and `/sys`, logind/elogind D-Bus API, Wayland, xkbcommon, Mesa/llvmpipe, D-Bus, fontconfig/freetype/harfbuzz, a glibc-class libc or extensive porting, Linux-adjacent syscalls (epoll/futex/eventfd/inotify), `/proc`, C++20 toolchain, and x86-64. That is effectively building a Linux-compatible userland and graphics/session stack on a System V kernel — years to decades, with a direct conflict between "pure AT&T Unix" and the Linux-shaped interfaces modern KDE assumes.
- **Verdict:** not a realistic delivery path for ReUnix. It would be the opposite of the owner's "pure AT&T Unix" constraint in practice.

### Path C — Hybrid: native C11 UDE shell with a compatibility boundary for later real KDE

- **What:** Ship Path A now on V7. Define a narrow, honest boundary rather than imitation shims: (1) a documented display/input client protocol for UDE (or an adapter that can front an X11/Wayland server), (2) a clean POSIX/ABI compatibility surface (sockets, pthreads, mmap, ELF dynamic linking) in `os/user`, and (3) keep the System V track separate for any real KDE userland. If a real KDE port is chosen later, it runs unmodified upstream code on the System V track — the compatibility layer must never be a handwritten fake of GTK/Qt.
- **Is the OS core still AT&T Unix code?** On V7 yes. Real KDE userland only enters via the System V track and a new ADR.
- **C11-only rule:** Preserved for OS and UDE. Any future real KDE/Qt userland is an explicit userland exception, not a kernel change.
- **Cost:** Low for the boundary design; Path A cost now; Path B cost later only if approved. Risk: scope creep and the existing "True Unix shim" trap where shims look like upstream but no upstream binary runs.

**Recommendation:** **Path A now, with the System V track gated by owner decision (C as the roll-forward architecture).** The V7 line can deliver a KDE-style experience in the VM without breaking AT&T authenticity or the C11 rule. A genuine KDE binary requires a separate SVR4.2-based historical KDE 1.x effort, with proprietary USL licensing and a C++ userland exception; modern Plasma 6 is not realistic.

## 5. Dependencies, blockers, and first three steps for the recommended path

### Dependencies

- UDE restoration PR #67 (`feat(ude): restore native C11 UDE desktop onto integration baseline`) — it is the working tree for any KDE-style UDE work.
- ADR-002 (native C11 UDE) and ADR-004 (ownership boundaries); ADR-005 (this evaluation) amended/superseded by reference.
- V7 framebuffer/input drivers (`os/kernel/reunix/dev_fb.c`, `dev_input.c`) and the V7 UDE binary build (`tools/build-ude.sh`).
- Issue #4 (ReUnixUI contract; window/focus/damage tests) and issue #25/#44 (lock screen and user switching).
- For Path B only: issue #62 (System V foundation), license review, QEMU SVR4.2 media, C++ toolchain, issue #61 (System V desktop).

### Blockers

1. **PR #67 is not merged**; the baseline tip still has `gui/` empty. KDE-style work cannot start on the integration branch until that lands.
2. **No untracked V7/x86 disk image in a clean clone**; QEMU desktop acceptance requires the materials kit described in `docs/MASTER_REPOSITORY_AUDIT.md` §4.4.
3. **SVR4.2 licensing is unresolved** (USL proprietary; no repo license), so Path B cannot copy source into ReUnix.
4. **No x86-64 System V port** exists (issue #62 not started); modern KDE is blocked on far more than x86-64.
5. **C11-only rule blocks any real KDE (C++/Qt) userland** until the owner approves a narrowly scoped userland exception.
6. **Issue #25 duplicates closed #44**; lock-screen scope should be reconciled by the Captain/owner.

### First three implementable steps (Path A)

**Step 1 — Establish the KDE-style UDE baseline on the restored tree.**
Land the restored UDE (PR #67) and make Breeze the default desktop profile, with a profile selector for Midnight/Paper fallback and the KDE-style panel/launcher layout. *Acceptance:* `cmake -S . -B build && cmake --build build --parallel && ctest --test-dir build --output-on-failure` passes; a host test asserts the default theme is Breeze, the alternate profile still selects Midnight/Paper, and the panel/launcher render state is deterministic; QEMU 1280x720 boot shows the panel, Breeze wallpaper and launcher (with recorded raw log/screenshot).

**Step 2 — Add KRunner-style global search with deterministic tests.**
Implement an application/file/settings search overlay with keyboard shortcut and action catalog entries in `gui/ude`; keep it over UDE's existing search/action APIs. *Acceptance:* host tests in `tests/ude` cover query matching, ranking/selection, launcher action dispatch and no-result behavior; CTest entries pass; QEMU run shows the search overlay opening, filtering and launching a built-in app.

**Step 3 — Complete the Dolphin/System Settings-style workflows and lock screen.**
Bring the file manager and settings centre to KDE-style parity (breadcrumb navigation, icon/list views, trash, settings categories) and wire lock/sign-in to the existing session state (tracking #25). *Acceptance:* host tests cover navigation, selection, trash/restore, settings persistence across restart, and lock-state input blocking; CTest passes; QEMU test demonstrates lock/unlock and settings persistence across reboot.

For Path B (only if the owner chooses it), the first three steps are: (1) publish a license/provenance report for SVR4.2 + a manifest snapshot with no product code; (2) boot a historical SVR4.2/v3 IA-32 image in QEMU and record raw `uname`/login evidence; (3) build and run the SVR4.2 X11R5 server with a simple X client in QEMU. Each step has a raw-log acceptance criterion and does not touch the V7 tree.

## Sources inspected

- Repository: `docs/ARCHITECTURE_DECISIONS.md` (ADR-001–004), `docs/MASTER_REPOSITORY_AUDIT.md`, `docs/ISSUE_MAP.md`, `docs/UNIX_SOURCES.md`, `docs/SVR4_MATE_AUDIT.md`, `docs/x11r5-*.md`, `os/kernel/h/param.h`, `os/kernel/sys/sys_mmap.c`, `os/user/*_trueunix.c`, `gui/ude` on `feat/restore-ude`/PR #67, `gui/mw` on `feat/microwindows-desktop` commits `a04ab58`/`2488723`.
- Upstream: `calmsacibis995/usl-svr42` tree `fe51183e3855ff974c1d0ecd38b8e9e00896ca36`; `calmsacibis995/svr4-src` tree `7dabeda6fc`; `illumos/illumos-gate`; `oracle/solaris-userland`; KDE/KF/Qt requirements pages (community.kde.org/Frameworks/Policies, kde.org/info/1-2-3/requirements/3.5, community.kde.org/Plasma/Plasma_6.0_Release_notes, doc.qt.io/qt-6/supported-platforms.html).
