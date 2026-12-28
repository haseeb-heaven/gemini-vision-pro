# Architecture Decisions

Architecture Decision Records (ADRs) for the ReUnix V7 / IA-32 track. These decisions are the Day 1 baseline rulings requested by the program; they do not authorize merging feature branches, changing kernel ABI, or adopting new third-party stacks.

---

## ADR-001 — Integration baseline is `feat/mate-att-unix` tip `8e442b46e4600adbf13eaa76da4b8279f077fa6f`

- **Status:** Proposed (accepted as the Day 1 baseline for `integration/v7-baseline`)
- **Decision:** Use commit **`8e442b46e4600adbf13eaa76da4b8279f077fa6f`** (the tip of `origin/feat/mate-att-unix`) as the single integration baseline. `integration/v7-baseline` is branched from this commit and has `origin/develop` merged into it (merge commit `c58d35c`; only README conflict).
- **Context:** The audit (see `docs/MASTER_REPOSITORY_AUDIT.md`) shows:
  - All implemented V7 work is on the feature chain that terminates at `8e442b4`. `feat/v7-x86-port`, `feat/v10-userland`, `feat/modern-ude`, `feat/microwindows-desktop`, and `feat/att-unix-hybrid-desktop` are ancestors of this commit.
  - `origin/develop` (`e1d8aae`) is a docs-only README line based on `d598abf`; it contains no kernel, userland, or desktop code and is not an ancestor of the feature work. The local unpushed `develop` (`fa88710`) is a separate older sibling.
  - `8e442b4` has the largest code and test surface: C11 V7/x86 kernel with memory, process, filesystem, security and driver work; V10 clean-room userland; `os/user` runtime and compatibility sysroot; 17 QEMU runner scripts; 40 test files; 16 host CTest tests (verified passing on the merged baseline in this audit).
  - Its one substantive regression relative to its immediate ancestor (`1cad220`) is that the UDE/Microwindows desktop under `gui/mw` was deleted and replaced by reference-only MATE/X11 shims (`gui/` is only `.gitkeep`). The deleted tree remains in the baseline's own ancestry and can be restored on a feature branch without merging another branch.
- **Alternatives considered:**
  - **`origin/develop` `e1d8aae` / `d598abf`:** rejected. No implementation, no historical import, no tests; merging the baseline into it later would lose nothing but would discard the whole feature lineage if used as baseline.
  - **`feat/att-unix-hybrid-desktop` `1cad220`:** rejected as the baseline even though it keeps `gui/mw`. It lacks the last 30 commits of kernel/memory/process/IPC/ELF work and the QEMU regression scripts; choosing it would force cherry-picking more code than restoring one deleted directory tree.
  - **`feat/v10-userland` `c012057` / `feat/mw-retarget`:** rejected; older kernel and no `mmap`/`poll`/`socket`/PTY work.
  - **`feat/v7-x86-port` `8158c8c`, `feat/modern-ude` `573523b`, `feat/microwindows-desktop` `dca929b`:** rejected; strict prefixes of the chain.
  - **`feat/v7-original-import` `e4017d3`:** rejected; independent old import line, not an ancestor of the current work.
- **Consequences:**
  - The baseline carries experimental True Unix / MATE compatibility shims in `os/user`; ADR-002 keeps them reference-only and they must not become V7 kernel dependencies.
  - A Day 2+ feature task must restore the UDE desktop from the baseline's ancestry (last intact UDE trees: `gui/ude` on `feat/modern-ude`/`feat/v10-userland`; `gui/mw` on `feat/att-unix-hybrid-desktop`) if the primary desktop decision below is adopted.
  - `origin/develop` remains a stale remote branch until a reviewed PR moves the integration line into it; no one should merge into `develop` manually.
  - `tools/verify-provenance.sh` currently fails on this baseline (clean-room `userland/v10` files are treated as historical); CI will be red until a tooling fix is merged.

---

## ADR-002 — Primary V7/IA-32 desktop direction: native C11 UDE (reference-only: MATE/X11/GTK, Microwindows)

- **Status:** Proposed
- **Decision:**
  - The **one primary desktop direction for the V7 / IA-32 track is UDE (Unix Desktop Environment), implemented as ReUnix C11 code** over the V7 framebuffer/input devices (own compositor, window manager, desktop shell, panel, launcher, terminal, files, settings), with the vendored Nuklear library as an optional immediate-mode widget layer and `system-monitor/` for telemetry.
  - **Reference-only, not adopted as the V7 kernel or base OS:** the `feat/mate-att-unix` True Unix/GTK3/GDK/X11/D-Bus/cairo/GLib compatibility shims and custom `/usr/bin/Xorg`/`dbus-daemon`; the upstream MATE 18-repo target; the Microwindows/Nano-X `gui/mw` integration; and the X11R5/Xfce/OpenIndiana portability audits. They may be studied and may continue on separate research branches, but they do not become a dependency of the V7 kernel, V7 process model, or base image.
- **Context / what was actually examined:**
  - `feat/mate-att-unix` has **no desktop code**: `gui/` is `.gitkeep`; `mate/` is only 12 `.desktop` branding files. The extra `os/user` work (105 new files) is ReUnix-authored C11 shims under names such as `libgtk3_trueunix.c`, `libglib_trueunix.c`, `libx11_trueunix.c`, `cmd_xorg.c`, `cmd_dbus_daemon.c`; the branch's own handoff (`docs/MATE_BRINGUP_HANDOFF.md`) says upstream `mate-desktop` does not compile yet, and `vendor/mate/UPSTREAM_MANIFEST.md` marks the MATE sysroot target as "Not Yet Bootable on IA-32".
  - The program identity (`AGENTS.md`, `docs/GUI_ARCHITECTURE.md`, `docs/UDE_IMPLEMENTATION_PLAN.md`) defines UDE as a separate C11 graphical layer, not X11/MATE, and forbids an X11/MATE dependency in the V7 kernel.
  - Remaining `os/user` shims are dense custom reimplementations of headers/libraries that would mislead future work if treated as upstream GTK. Keeping them on the research branch avoids silently turning the V7 track into an X11 clone.
- **Consequences:**
  - Native UDE code must be restored onto the integration baseline from ancestry (see ADR-001 consequences) before desktop feature work resumes; `gui/ude` (Nuklear UDE) is the direct ancestor of the primary direction; `gui/mw` remains reference/archived.
  - No X11, MATE, GTK, D-Bus or third-party desktop framework may be added to the V7 kernel or required for boot. If any are later proposed, they need a new ADR and must stay in userland on a separate branch.
  - The MATE/X11 work already in the baseline `os/user` tree must be labelled reference-only in docs and must not be built into the default image.
  - The desktop ownership boundary and tests for UDE belong under `gui/ude/` and `tests/ude/` (see ADR-004).

---

## ADR-003 — Branch policy

- **Status:** Accepted baseline policy
- **Decision:**
  - `develop` is the long-term integration branch name; **`integration/v7-baseline`** is the active V7 integration branch for this program until `develop` is advanced to the baseline by a reviewed PR.
  - `master` is the stable public branch and receives only reviewed merges from the integration line.
  - All implementation work happens on `feature/*` or `feat/*` branches created from the integration branch; PRs target `integration/v7-baseline` (and later `develop` after sync).
  - No force-push, no history rewriting, no branch deletion, and no closing/reopening issues without evidence.
  - Every PR must pass host CMake/CTest, provenance checks after the known failure is fixed, and the repo OpenQodex review; QEMU evidence is required for kernel/boot claims and is recorded as raw command/output.
  - The System V / x86-64 track (issues #61, #62, plus System V research parts of #63) stays on separate branches and must not be mixed into the V7 kernel.
- **Reason:** `origin/develop` currently has no code and diverges from every feature branch. The baseline integration branch gives every V7 task one verifiable ancestor while the old branch is reconciled.
- **Consequences:** merging into `develop`/`master` and merging feature branches is a Captain/user decision, not something an agent does on its own.

---

## ADR-004 — File and module ownership boundaries

- **Status:** Accepted baseline policy
- **Decision:** Areas are owned as follows. A change that needs a shared interface change is reported to the owning area rather than edited across boundaries.

| Area | Owned paths | Boundary rules |
|---|---|---|
| Historical preservation | `kernel/`, `userland/` (V7 originals), `utils/`, `shell/`, `vendor/unix-v7/`, `vendor/v7x86/` | **Read-only.** No edits. New code goes in `os/`, `user/`, `gui/`, `src/`, or `vendor/third_party/`. Verify with manifests. |
| Kernel core | `os/kernel/conf/`, `os/kernel/h/`, `os/kernel/sys/`, `os/kernel/reunix/`, `include/reunix/` | C11 + required IA-32 assembly only. Every historical behaviour change recorded in `HISTORICAL_CHANGES.md`. |
| Memory | `os/kernel/sys/{malloc,alloc,utab,sys_mmap}.c`, `os/kernel/h/{param,map,user,seg}.h` | Owner coordinates with process and ELF loader; `MAXMEM`, page-table limits, `mmap` ABI changes need ADR/issue reference. |
| Process / execution | `os/kernel/sys/{sys1,sysent,trap,slp,text,sig,clock,fio}.c`, ELF loading in `os/kernel/sys/sys1.c`, `os/user/v7_dl.c`, `os/user/ldso.c`, `os/user/v7_pthread.c` | Kernel process owner owns syscall numbers; userland runtime owner owns `os/user` wrapper ABI. No SysV kernel code. |
| Filesystem | `os/kernel/sys/{iget,nami,rdwri,pipe,subr,sys2,sys3,sys4}.c`, `os/kernel/dev/{bio,hd,...}`, `os/kernel/h/{inode,file,filsys,mount,dir}.h`, `src/tools/v7fs_tool.c` | V7 filesystem semantics are preserved; security checks in `sys2/sys3/sys4` follow issue #54 owner. Commands in `user/commands` consume interfaces, not duplicate them. |
| Drivers | `os/kernel/reunix/{dev_fb,dev_input,pty,net_ne2k,net_kernel}.c`, `os/kernel/dev/*`, `include/reunix/v7_devices.h`, `os/kernel/conf/c.c`, `os/kernel/conf/mch.S` | New drivers are isolated files with explicit device majors/minors; the NE2000 ISA NIC driver is polled PIO only; no X11 drivers in the V7 kernel. |
| Userland / libc | `os/user/{v7_libc.c,v7_syscalls.S,v7_crt0.S,posix_shim.c,compat,include,sysroot}`, `user/commands/`, `userland/v10/` | New implementations are C11 clean-room; unchanged V7 `userland/` stays untouched. `os/user` True Unix shims are reference-only per ADR-002. |
| Networking | `os/kernel/sys/sys_socket.c`, `os/kernel/sys/sys_poll.c`, `os/kernel/sys/fio.c`, `os/kernel/h/file.h`, `os/kernel/reunix/net_*.c`, networking headers in `os/user` | AF_UNIX and AF_INET sockets, with a bounded NE2000 ISA driver and IPv4/ARP/ICMP/UDP/TCP stack, DNS resolver and DHCP client (`docs/NETWORKING.md`). The legacy loopback path is kept. No STREAMS, IPv4 fragmentation or congestion control; no Linux/illumos code copied. |
| Security | `os/kernel/sys/{sys2,sys3,sys4,sysent,main}.c`, `os/user/cmd_*` security tests, `tests/kernel/security_guard.c`, `docs/SECURITY_AUDIT.md` | Changes must include a test or documented reason; issue #54 tracks phases. Trash/auth UX belongs to the userland/desktop owner. |
| Desktop (primary UDE) | `gui/ude/`, `tests/ude/`, `system-monitor/` (UI/backend interfaces), `tools/build-ude.sh` (to restore) | Only native C11 UDE; no X11/MATE/GTK in the V7 kernel or base build. |
| Desktop (reference-only) | `gui/mw/` (archived ancestry), `mate/`, `os/user/lib*_trueunix.c`, `os/user/cmd_xorg.c`, `os/user/cmd_dbus_daemon.c`, `vendor/mate/`, `vendor/openindiana/`, `src/svr4/` (host validators) | Not built into default image; any promotion requires an ADR. |
| Tests and verification | `tests/host` CTest targets, `tests/kernel/run-qemu-*.sh`, `tests/mw`, `tests/ude`, `tests/svr4`, `tests/desktop`, `tests/vendor`, `tests/tools`, `tests/commands`, `tests/v10` | Test owners may not weaken/delete existing tests to pass. QEMU claims require recorded command + raw log. Host tests must remain runnable without QEMU. |
| Build / tooling | `CMakeLists.txt`, `Makefile`, `tools/*.sh`, `.github/workflows/`, `scripts/` | Keep host-side tooling in existing shell; remove generated artifacts (`__pycache__`, `build-cov`) from tracking. |
| Documentation | `docs/`, `README.md`, `HISTORICAL_CHANGES.md`, `THIRD_PARTY.md` | Provenance and historical changes are append-only records; decisions go in this file. |

---

## Follow-ups required of Day 2+ owners

1. Fix `tools/verify-provenance.sh` so clean-room `userland/v10` does not fail the historical scan (tooling owner; required for green CI).
2. Restore the primary UDE tree onto `integration/v7-baseline` from its ancestry on a feature branch; remove or clearly gate the reference-only MATE/X11 shims from the default build.
3. Correct `kernel/NOTICE.md` to reflect the 377 TUHS V7 + 894 V7/x86 mixed historical baseline.
4. Publish a fetch script (or manifest check) for the `reunix-materials` V7/x86 baseline image/boot files so boot image construction is reproducible from a clean clone.
5. Untrack generated artifacts (`scripts/__pycache__`, tracked `build-cov/` on `feat/v7-original-import`) and document or restore the missing ignored `REUNIX.MD`.

---

## ADR-005 — KDE desktop direction and base choice: V7 now vs System V track

- **Status:** Accepted — owner decision: **"KDE-styled UDE now"** (2026-12-25)
- **Owner ruling:** Extend the restored native C11 UDE into a KDE Plasma-styled desktop and app set (Breeze theme, Kickoff-style panel launcher, KRunner-style search, task manager, system tray, Dolphin/System Settings-style workflows). No Qt/C++, no KDE/Qt/X11 code in the tree, and no move to System V. The optional System V path (Path B) is not pursued.
- **Relation to prior ADRs:** Amends ADR-002 by reference for the KDE question; does **not** replace ADR-002's native C11 UDE direction or ADR-003's branch separation.
- **Context:**
  - Issue brief: deliver "KDE desktop for ReUnix", keep it "pure Unix with AT&T code", with either Research Unix V7 or AT&T System V acceptable as the base.
  - Evaluation in `docs/KDE_FEASIBILITY.md` found that **no KDE generation can run on the V7/IA-32 kernel as it stands**: 12 MiB per-process core cap, V7 core/swap memory model, no C++ toolchain or standard shared-library ecosystem, no X11/Wayland server, no DRM/KMS, no i386 KDE-era dependencies — while even KDE 1.0 requires X11R6, C++, UNIX sockets and ~32 MB working memory. Modern Plasma 6 requires Qt 6.7+/C++20 on x86-64, glibc-class libc, DRM/KMS, libinput/udev, logind/elogind, D-Bus, Wayland and 2–4 GB RAM.
  - The only AT&T System V candidate with a complete i386 kernel, userland and display stack is `calmsacibis995/usl-svr42` (SVR4.2: USL kernel + X11R5 server/DDX + Open Look desktop). Its files carry proprietary USL/AT&T notices with no repository license, so redistribution/modification rights are unresolved. SVR4 Version 3 (`svr4-src`) has no X11; illumos is CDDL and not AT&T code; Oracle Solaris 11.4 is not open source.
  - The repository already has KDE-style native UDE work (Breeze/Breeze Dark themes; KDE-style shell commits on `feat/microwindows-desktop`; restored UDE on PR #67), which can deliver the experience on V7 without a new OS stack.
- **Proposed decision:**
  1. **Base:** Keep Research Unix V7 / IA-32 as the primary ReUnix base for now. Do not move the V7 kernel or branches to System V.
  2. **V7 desktop:** Adopt a **KDE-style UDE desktop in native C11** (Breeze look, KDE-style panel/launcher, KRunner-style search, Dolphin/System Settings-style workflows) on restored UDE as the only KDE-related delivery on V7. It is labelled "KDE-style", not KDE.
  3. **Genuine KDE:** Treat real KDE as a **separate, optional AT&T System V track** (`feat/*` branch, per ADR-003), gated on an owner decision and a component-level license review of USL SVR4.2. If authorized, the target is historical KDE 1.x/Qt 1.4 on SVR4.2 IA-32 (X11R5) with the milestone ladder in `docs/KDE_DESKTOP_PLAN.md`; modern Plasma 5/6 is not a realistic path.
  4. **C11 rule:** The C11-only rule remains in force for all OS implementation and UDE code. Any real KDE/Qt userland is C++ and requires an explicit userland-only exception in a later ADR; it must never enter the V7 kernel or default image.
  5. **Provenance:** No USL SVR4.2 source is copied into ReUnix until its redistribution and modification rights are verified; illumos/Solaris remain reference-only and are not counted as AT&T code.
- **Consequences:**
  - KDE-style UDE work depends on landing the UDE restore (PR #67) and on issues #4 and #25.
  - Any System V work stays isolated from `integration/v7-baseline` and cannot claim x86-64 support or boot success without reproducible QEMU evidence.
  - If the owner requires unmodified KDE code and rejects the System V/licensing/C++ path, then "KDE desktop" must be scoped as KDE-style UDE only.
- **Follow-ups:** Owner decides (a) V7 primary with KDE-style UDE vs System V track pursuit, and (b) whether to authorize the SVR4.2 license review and C++ userland exception.

---

## ADR-006 — System V + real KDE track (separate from V7)

- **Status:** Accepted (proposed after Stage 4, 2026-12-25) — the Stage 4 result verifies a real KDE 1.1.2 desktop session on AT&T UnixWare 1.0 (SVR4.2-derived) under QEMU, reached by the one-command pipeline `tools/sysv/kde-desktop.sh`; ratification by the Captain/owner merge review remains.
- **Relation to prior ADRs:** Implements the optional System V track left open by ADR-005; keeps ADR-002's native C11 UDE as the V7 desktop and ADR-003's branch separation. Does not change the V7/IA-32 kernel, `gui/ude`, or any default build.
- **Context:**
  - The owner opened a track for real KDE on an AT&T System V base: KDE should be possible on System V, not only a KDE-styled desktop.
  - Stage 1 evaluation (`docs/SYSV_KDE_TRACK.md`) confirmed `calmsacibis995/usl-svr42` (SVR4.2) contains an i386 kernel, userland, X11R5 server/clients (including Shape/XShm/XIM extensions), Open Look (`Xol`, `olwm`) and ELF dynamic linking (`rtld`), but no Motif, no standalone Xpm and no C++ compiler. All files carry USL/AT&T unpublished-proprietary notices with no repository license.
  - Qt 1.44 documents X11R5 as sufficient, needs a C++ compiler with multiple inheritance and templates (no RTTI/exceptions), and ships a UnixWare (`unixware-g++`) config; KDE 1.1.2 uses X11R5-available headers and extensions (XPM optional, no X11R6-only requirement found). No threads are used by KDE 1.x/Qt 1.4x; SVR4.2 has no pthreads library.
  - Boot test on the host: the SVR4.0 v2.1 base floppy boots in `qemu-system-i386` to the installer prompt; pure SVR4.2 binary media was not found, and the SVR4.2-derived UnixWare 1.1 images that were downloaded did not boot. Full installation/login remains unverified.
- **Proposed decision:**
  1. **Track:** Establish a separate, optional AT&T System V + real KDE track on `feat/sysv-kde-*` branches only. It must not touch, mix with, or destabilize the V7 kernel/desktop work on `integration/v7-baseline`.
  2. **Target:** Historical KDE 1.1.2 / Qt 1.42–1.44 on SVR4.2 i386 with X11R5 (Open Look / olwm), as staged in `docs/SYSV_KDE_TRACK.md`. Modern Plasma 5/6 is out of scope.
  3. **Licensing gate:** SVR4.2/4.0 source remains reference-only until an owner/licensing decision permits modification or redistribution. No USL/AT&T source is copied into ReUnix in the meantime.
  4. **C++ exception:** Any KDE/Qt userland on this track is a userland-only C++ exception to the C11 rule; ReUnix-authored OS code remains C11.
  5. **Evidence:** Each milestone requires reproducible QEMU evidence (commands, exit codes, raw output, screendumps) before a capability is claimed.
- **Consequences:**
  - The V7 baseline is unaffected; `docs/SYSV_KDE_TRACK.md` and stage-1 evidence are documentation-only.
  - Boot success requires either obtainable SVR4.2 media or approval of the SVR4.0 v2.1 + SCDE bootstrap route.
  - A C++ toolchain port (g++ 2.95.3-class, ELF i386) on SVR4 is the highest schedule risk.
- **Follow-ups:** Owner decides (a) licensing/redistribution status of USL SVR4.2 material and (b) which SVR4.2 media or SVR4.0 v2.1 bootstrap host to authorize; then proceed with M0–M6 milestones in `docs/SYSV_KDE_TRACK.md`.
- **Stage 4 outcome (2026-12-25):** M0–M4 and M6 are PASS on UnixWare 1.0 (SVR4.2-derived, booted in QEMU from the Tenox LEMU kit); M5/M7 are PARTIAL (core KDE 1.1.2 libraries and the main apps built/launched; `kab`, `kwmmodules`, `kwmsound`, `kcontrol`, `konsole` remain unbuilt). The `kfm` "virtual memory exhausted" blocker was root-caused to the SVR4.2 kernel's default 16 MiB `SVMMLIM`/`HVMMLIM` limits and fixed with `idtune` + `idbuild -B`. No USL/AT&T source, binary or media is committed; all build artifacts stay outside the repository. Status proposed Accepted by the System V stage-4 thread.
- **Ceiling outcome (2026-12-25, Stage 5 — `docs/KDE_CEILING.md`):**
  - **Reached:** Stage 3 (`PR #81`) verified KDE 1.1.2 / Qt 1.44 (`kwm`, `kpanel`, `krootwm`) on UnixWare 1.0 (SVR4.2-derived, i386) in QEMU. This is the newest KDE generation that builds and runs on AT&T Unix today.
  - **KDE 2.x / Qt 2.3.1:** tried in a private image copy. Qt 2.3.1 configures (`unixware-g++`, threads off, Xft off) and all its library translation units compile after guest-side fixes (CJK codec stubs, `<sys/filio.h>`, `res_init`, jpeg include, `-O0`), but the final `libqt.so` link fails (`ld: failed to set dynamic section sizes: Memory exhausted`) in the 64 MiB UnixWare 1.0 guest; KDE 2.2.2 also embeds aRTS which needs pthreads, absent on SVR4.2. Not built.
  - **KDE 3.x / Qt 3.3.8:** Qt 3.3.8's configure aborts building `qmake` with `unixmake2.cpp:990: virtual memory exhausted` in the same guest; KDE 3.5 also requires pthreads and an X11R6-era Xft/fontconfig/XRender stack that SVR4.2 X11R5 lacks. Not built.
  - **KDE 4 / Plasma 5 / Plasma 6:** impossible on AT&T SVR4.2 (Qt 6.6+, C++17/20, KF6, glibc-class libc, D-Bus, udev, logind, DRM/KMS + EGL Wayland compositor, 64-bit, GB-class RAM). The line-by-line Plasma 6 requirement table is in `docs/KDE_CEILING.md`.
  - **Decision:** the System V track's ceiling is **KDE 1.1.2 on UnixWare 1.0**. Do not spend further time on KDE 2/3/Plasma on SVR4.2 unless the owner changes the OS-base rule (no Linux/BSD/illumos core).
