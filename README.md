# ReUnix — Preserving and modernizing the Bell Labs / AT&T Unix legacy

<p align="center">
  <img src="assets/reunix-logo.svg" alt="ReUnix — Unix remastered for modern Desktop OS" width="760">
</p>

<p align="center">
  <strong>A long-term Unix preservation and modernization project in C.</strong><br>
  Preserving original Bell Labs Research Unix and AT&amp;T System V heritage while developing a modern x86 desktop environment.
</p>

<p align="center">
  <a href="https://github.com/haseeb-heaven/ReUnix/actions">
    <img src="https://shieldcn.dev/github/ci/haseeb-heaven/ReUnix.svg?workflow=ci.yml&branch=develop&variant=secondary" alt="CI status">
  </a>
  <a href="https://github.com/haseeb-heaven/ReUnix/stargazers">
    <img src="https://shieldcn.dev/github/stars/haseeb-heaven/ReUnix.svg?variant=secondary" alt="GitHub stars">
  </a>
  <a href="https://github.com/haseeb-heaven/ReUnix/blob/develop/LICENSE">
    <img src="https://shieldcn.dev/github/license/haseeb-heaven/ReUnix.svg?variant=secondary" alt="MIT license">
  </a>
  <img src="https://shieldcn.dev/badge/language-C11-00599C.svg?variant=secondary" alt="C11">
</p>

ReUnix is a pure-C **strictly AT&T / Bell Labs Unix** operating-system preservation and modernization project (**not Linux, not BSD, not illumos**). It spans the original **Bell Labs Research Unix lineage (V1–V10)** and **AT&T UNIX System III / System V (SVR4)**, paired with one unified, **MATE-inspired hybrid graphical desktop** built over AT&T Unix userland (`17` native GUI applications + `42` AT&T Unix CLI tools in one coherent launcher, with no separate modes).

The project has **two distinct historical preservation tracks**. They share the ReUnix project identity and desktop ambitions, but they are not one blended kernel or a claim that Research Unix V7 and System V are the same codebase.

## 🖼 Showcase

Three ReUnix systems, captured full-screen from running QEMU guests on IA-32. Every entry below boots in the documented QEMU environment; capture methods, hashes, and original evidence are indexed in [docs/screenshots/README.md](docs/screenshots/README.md).

### 1. ReUnix Original — Research Unix V10 + native C11 UDE desktop

![ReUnix Original booting into the native C11 UDE desktop](docs/screenshots/reunix-original-desktop.png)

ReUnix Original boots the ReUnix IA-32 kernel straight into the native C11 Unix Desktop Environment (UDE) with the original Research Unix V10 userland installed under `/usr/bin`: 41 V10 commands compiled from the pinned upstream V10 source (vendored verbatim with SHA-256 manifest), the V10-interface libraries, and the V7 foundation underneath. The logged-in session runs the top panel, desktop icons, Files and Terminal windows, system monitor, and dock with a visible pointer cursor and the full W6 app suite (Archive Manager, Screenshot, Disk Usage, Package Manager, Menu Editor, Clock, Browser, Document Viewer, pty Terminal, File Manager, and the Snake game), while the original V10 commands remain first-class alongside the graphical desktop and the W5 system services.

**Download — release `v0.2.1-v10`:** [reunix-v10-0.2.1-x86.img](https://github.com/haseeb-heaven/ReUnix/releases/download/v0.2.1-v10/reunix-v10-0.2.1-x86.img) · [reunix-v10-0.2.1-x86.iso](https://github.com/haseeb-heaven/ReUnix/releases/download/v0.2.1-v10/reunix-v10-0.2.1-x86.iso) · [SHA256SUMS](https://github.com/haseeb-heaven/ReUnix/releases/download/v0.2.1-v10/SHA256SUMS) · [release notes](https://github.com/haseeb-heaven/ReUnix/releases/tag/v0.2.1-v10)

### 2. AT&T System V (UnixWare 1.0) + real KDE 1.1.2 + HYBRID apps

![Real KDE 1.1.2 session on AT&T UnixWare 1.0](docs/screenshots/sysv-kde112-session.png)

AT&T UnixWare 1.0 (SVR4.2-derived; `UNIX_SV uxw 4.2 1 i386 386/AT`) running real KDE 1.1.2 — `kwm`, `kpanel`, `kfm`, `krootwm`, `kvt`, `kedit`, `kcalc`, and `kfind` — on QEMU, with HYBRID C11/Xlib apps such as the ReUnix Editor driving original System V tools like `/usr/bin/ed`, every launcher entry labelled ORIGINAL, MODERN, or HYBRID, plus the ORIGINAL Lock Screen (`xlock`) and Log Out (`xdm` login) desktop entries.

**Download — release `v0.1.1-kde112`:** [reunix-sysv-kde112.img](https://github.com/haseeb-heaven/ReUnix/releases/download/v0.1.1-kde112/reunix-sysv-kde112.img) · [reunix-sysv-kde112.iso](https://github.com/haseeb-heaven/ReUnix/releases/download/v0.1.1-kde112/reunix-sysv-kde112.iso) · [SHA256SUMS](https://github.com/haseeb-heaven/ReUnix/releases/download/v0.1.1-kde112/SHA256SUMS) · [release notes](https://github.com/haseeb-heaven/ReUnix/releases/tag/v0.1.1-kde112)

### 3. AT&T System V (UnixWare 1.0) + ReUnix Desktop 1.0 Preview

![ReUnix Desktop 1.0 on AT&T UnixWare 1.0](docs/screenshots/sysv-reunix-desktop-1.0.png)

AT&T UnixWare 1.0 (SVR4.2) running ReUnix Desktop 1.0 Preview, a native C11/Xlib desktop with a 212-colour dithered canvas, SHAPE rounded windows, a visible pointer cursor, a repainting window manager, 4 workspaces, Alt+Tab cycling, notification toasts, panel, dock and a 17-entry Applications menu, FreeType 2.1.10 anti-aliased text, and launchers for the original AT&T `vi` and `ed`. Apps: Files, Editor, Terminal on a pty, Calculator, Clock & Calendar, System Monitor, Image Viewer, Archive Manager, Disk Usage, Screenshot, Settings, Package Manager, Menu Editor and Document Viewer. Xfce 4 / GTK 2/3 cannot run on this guest: the X11R5 XWIN server exposes only SHAPE and XIdle, gcc 2.95 is C89, there are no pthreads, and the kernel caps memory at 64 MiB.

**Download — release `v0.1.2-sysv-desktop`:** [reunix-sysv-desktop-1.0.img](https://github.com/haseeb-heaven/ReUnix/releases/download/v0.1.2-sysv-desktop/reunix-sysv-desktop-1.0.img) · [reunix-sysv-desktop-1.0.iso](https://github.com/haseeb-heaven/ReUnix/releases/download/v0.1.2-sysv-desktop/reunix-sysv-desktop-1.0.iso) · [SHA256SUMS](https://github.com/haseeb-heaven/ReUnix/releases/download/v0.1.2-sysv-desktop/SHA256SUMS) · [release notes](https://github.com/haseeb-heaven/ReUnix/releases/tag/v0.1.2-sysv-desktop)

**UnixWare 1.0 base image — release `v0.1.0-sysv-uw`:** [reunix-sysv-unixware10-base.img](https://github.com/haseeb-heaven/ReUnix/releases/download/v0.1.0-sysv-uw/reunix-sysv-unixware10-base.img) · [reunix-sysv-unixware10-base.iso](https://github.com/haseeb-heaven/ReUnix/releases/download/v0.1.0-sysv-uw/reunix-sysv-unixware10-base.iso) · [release notes](https://github.com/haseeb-heaven/ReUnix/releases/tag/v0.1.0-sysv-uw)

> **Running the images:** copy-paste one-line download-and-boot commands for all four live releases (ReUnix Original V10, ReUnix Desktop 1.0 Preview, KDE 1.1.2 and the UnixWare 1.0 base) are in [docs/RUN_COMMANDS.md](docs/RUN_COMMANDS.md). Entries 2, 3 and the base image need the Tenox LEMU QEMU build with the `wd8003` NIC; see [tools/sysv/README.md](tools/sysv/README.md) for the launcher and environment setup.

## 🎯 Mission

ReUnix has two complementary goals:

1. Preserve and modernize the Research Unix lineage, starting with Version 7 (V7), while developing the ReUnix Unix Desktop Environment (UDE).
2. Establish a future x86-64 preservation and modernization track based on original AT&amp;T UNIX System V source, with SVR4 as the principal target for a complete workstation-class system.

The long-term vision is a usable Unix desktop that respects the original systems: retain historical code and behavior where possible, make architecture-specific changes explicit, and keep new desktop and compatibility work clearly separated from historical source.

## 🏛 Preservation tracks

### Track A — Research Unix (V1–V10) & System III / System V Bring-Up

The active IA-32 foundation preserves the Bell Labs Research Unix lineage (Research Unix V7 kernel/userland plus Research Unix V10 utilities) associated with Dennis M. Ritchie and Ken Thompson, alongside AT&T System III / System V compatibility:

- Preserve original Bell Labs Research Unix (V1–V10) and AT&T System III / System V kernel, shell, utilities, and interfaces.
- Continue the 32-bit IA-32 bring-up and validation work strictly on AT&T / Bell Labs Unix (never Linux).
- Run one unified **MATE Desktop** (`https://github.com/mate-desktop`) over AT&T Unix (the previous Microwindows Desktop, `reunix-0.0.3-mwm-alpha.iso`, has been removed from this branch; its archived release was withdrawn in the release consolidation, history is in [CHANGELOG.md](CHANGELOG.md)).
- Real upstream MATE Desktop bring-up follows the AT&T SVR4 -> ELF/`mmap`/`pthreads`/`AF_UNIX` -> X.Org -> D-Bus -> GLib/GTK 3 -> MATE roadmap in [docs/MATE_DESKTOP_PLAN.md](docs/MATE_DESKTOP_PLAN.md).

The active IA-32 foundation preserves Bell Labs Research Unix (V1–V10) alongside AT&T System III / System V compatibility. This is the active AT&T True Unix bring-up track.

### Track B — AT&T System V and SVR4 (future x86-64 preservation track)

Upstream AT&T / Bell Labs Unix source references (full index in [docs/UNIX_SOURCES.md](docs/UNIX_SOURCES.md)):
- Research Unix V7 / V8 / V10: `https://github.com/DoctorWkt/v7`, `https://github.com/Alhadis/Research-Unix-v8`, `https://github.com/Alhadis/Research-Unix-v10`
- AT&T Unix History & SVR2: `https://github.com/dspinellis/unix-history-repo`, `https://github.com/calmsacibis995/svr2-src`, `https://github.com/ryanwoodsmall/oldsysv`
- AT&T UNIX System V Release 4 / 4.2: `https://github.com/calmsacibis995/svr4-src`, `https://github.com/calmsacibis995/svr4-v4`, `https://github.com/calmsacibis995/svr4-src-3b2`, `https://github.com/calmsacibis995/usl-svr42`

The future System V track will study and preserve original AT&amp;T UNIX System V source, with UNIX System V Release 4.2 (SVR4.2) as the leading candidate for a full x86-64 workstation port.

Its goals are to:

- Preserve original System V kernel and userland code wherever technically and legally possible.
- Develop a native x86-64 architecture port, rather than presenting a 32-bit guest running on a 64-bit processor as a 64-bit port.
- Retain and bring up the original System V facilities, including its process, memory, filesystem, IPC, terminal, and networking subsystems.
- Evaluate the existing System V TCP/IP, STREAMS, sockets, NFS, libraries, and development tools for the target configuration.
- Bring up an X Window System environment and build or adapt a ReUnix desktop environment above it.
- Consider a 32-bit compatibility execution environment to preserve original applications where practical.
- Document every architecture change, compatibility layer, source import, and deviation from historical behavior.

This is a planned research and engineering track, not a claim that SVR4.2 already builds or boots on x86-64 in this repository. The exact source baseline, source provenance, licensing, ABI strategy, and porting scope must be audited before implementation begins.

## 🖥 Desktop vision

ReUnix aims to provide a coherent graphical Unix workstation while keeping the operating-system lineage underneath it understandable and attributable.

The desktop direction includes:

- A ReUnix desktop environment with a window manager, panel, launcher, terminal, file manager, settings, and session management.
- Support for an appropriate graphics stack for each preservation track.
- Preservation of the original command-line environment alongside graphical applications.
- Clear separation between historical window-system components, third-party software, and ReUnix-developed desktop components.

The desktop must not be confused with the historical operating systems themselves. ReUnix UDE is new project work, not an original Bell Labs or AT&amp;T component.

## ⚙️ Engineering and preservation principles

- **Preserve before replacing:** retain original source and behavior when possible.
- **Separate the lineages:** V7 and System V remain distinct source and architecture tracks.
- **Make ports explicit:** architecture-specific code belongs in clearly identified architecture directories and interfaces.
- **Keep provenance:** record upstream repositories, exact revisions, file-level notices, modifications, and generated artifacts.
- **Respect licensing:** historical Unix source and third-party components retain their own terms. The repository's MIT license applies only to new ReUnix code where explicitly stated; it does not relicense imported historical material.
- **Test complete systems:** boot, shell, storage, process management, networking, graphical sessions, and sustained desktop use must be validated independently.
- **Use modern tooling carefully:** C11 and contemporary build/test tools may be used for new and modernized code without misrepresenting historical code as original.

## 🔨 Active AT&T / Bell Labs True Unix development

The active implementation and boot materials target **AT&T / Bell Labs True Unix (Research Unix V1–V10, System III, System V / SVR4)** on 32-bit IA-32.

Build the current C foundation:

```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
./build/reunix-info
```

Build and boot the ReUnix `0.0.4` AT&T True Unix IA-32 disk image or ISO in QEMU (press `Ctrl-D` at the single-user `#` prompt if prompted):

```sh
cmake -S . -B build
cmake --build build --parallel
make run-x86
# Build bootable El Torito ISO:
make x86-iso
# Or run QEMU directly:
qemu-system-i386 -M pc -m 128M -rtc base=utc -drive file=build-x86/reunix-0.0.4-x86.img,format=raw,media=disk -vga std -display cocoa,zoom-to-fit=on -serial stdio
```

## 🕰 Historical attribution

ReUnix pays tribute to the original Unix work at Bell Labs, including the foundational contributions of Ken Thompson and Dennis M. Ritchie, and to the subsequent AT&amp;T System V development lineage. Attribution is attached to the source and work it actually describes; ReUnix UDE and other new components are not attributed to the historical authors.

## 📜 License

New ReUnix code is released under the MIT License where explicitly covered. Historical Unix source and third-party components retain their original notices and licenses; they are not relicensed by this repository. No historical source will be imported or redistributed until its provenance and applicable rights have been reviewed.
