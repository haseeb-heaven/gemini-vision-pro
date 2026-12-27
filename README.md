# ReUnix — Preserving and modernizing the Bell Labs / AT&T Unix legacy

A True Unix from **AT&T** which has original roots from **Bell labs** and was actaully developed by legends **Dennis Ritchie** and **Ken Thompson**,

## What is ReUnix

ReUnix preserves original Research Unix V10 and AT&T System V userlands verbatim and brings them up on IA-32 with a new C11 graphical desktop, keeping historical code separate from new project work and recording every deviation in [HISTORICAL_CHANGES.md](HISTORICAL_CHANGES.md). Historical sources stay cleanly separated under `vendor/` and in the original source trees; detailed plans and history live in `docs/`.

## Versions

**ReUnix Original** boots the ReUnix IA-32 kernel into the native C11 Unix Desktop Environment over the Research Unix V10 userland: 41 V10 commands built from pinned upstream source, the V10-interface libraries, the V7 foundation underneath, and the W6 app suite alongside first-class V10 commands.

**ReUnix Modern** runs on AT&T System V — UnixWare 1.0 (SVR4.2) in QEMU — and ships in two flavors: ReUnix Desktop 1.0 Preview, a native C11/Xlib desktop, and real KDE 1.1.2 with HYBRID apps that front original AT&T tools.

## Showcase

### 1. ReUnix Original

![ReUnix Original logged in to its own native UDE desktop with Terminal, System Monitor and Files open](docs/screenshots/reunix-original-desktop.png)

ReUnix's own native Unix Desktop Environment (UDE) — plain C, not Xfce — over the V10 userland: top panel with the Applications launcher, workspaces and window title, desktop icons, the System widget and bottom dock, with Terminal showing `cal 12 2026`, System Monitor (CPU, RAM, disk, network) and Files listing `/usr/bin`. Captured from a running QEMU guest on the `v0.2.2-v10` image; evidence is indexed in [docs/screenshots/README.md](docs/screenshots/README.md).

**Download — release `v0.2.2-v10`:** [reunix-v10-0.2.2-x86.img](https://github.com/haseeb-heaven/ReUnix/releases/download/v0.2.2-v10/reunix-v10-0.2.2-x86.img) · [reunix-v10-0.2.2-x86.iso](https://github.com/haseeb-heaven/ReUnix/releases/download/v0.2.2-v10/reunix-v10-0.2.2-x86.iso) · [SHA256SUMS](https://github.com/haseeb-heaven/ReUnix/releases/download/v0.2.2-v10/SHA256SUMS) · [release notes](https://github.com/haseeb-heaven/ReUnix/releases/tag/v0.2.2-v10)

### 2. ReUnix Modern

**Flavor 1 — ReUnix Desktop 1.0 Preview**

![ReUnix Desktop 1.0 on AT&T UnixWare 1.0](docs/screenshots/sysv-reunix-desktop-1.0.png)

A native C11/Xlib desktop on AT&T UnixWare 1.0: dithered canvas, rounded SHAPE windows, 4 workspaces, Alt+Tab, notifications, panel, dock, a 17-entry Applications menu, anti-aliased FreeType text, and launchers for the original AT&T `vi` and `ed`.

**Download — release `v0.1.3-sysv-desktop`:** [reunix-sysv-desktop-1.0.img](https://github.com/haseeb-heaven/ReUnix/releases/download/v0.1.3-sysv-desktop/reunix-sysv-desktop-1.0.img) · [reunix-sysv-desktop-1.0.iso](https://github.com/haseeb-heaven/ReUnix/releases/download/v0.1.3-sysv-desktop/reunix-sysv-desktop-1.0.iso) · [SHA256SUMS](https://github.com/haseeb-heaven/ReUnix/releases/download/v0.1.3-sysv-desktop/SHA256SUMS) · [release notes](https://github.com/haseeb-heaven/ReUnix/releases/tag/v0.1.3-sysv-desktop)

**Flavor 2 — KDE 1.1.2 + HYBRID apps**

![Real KDE 1.1.2 session on AT&T UnixWare 1.0](docs/screenshots/sysv-kde112-session.png)

Real KDE 1.1.2 (`kwm`, `kpanel`, `kfm`, `krootwm`, `kvt`, `kedit`, `kcalc`, `kfind`) on AT&T UnixWare 1.0, with HYBRID C11/Xlib apps such as the ReUnix Editor driving original System V tools like `/usr/bin/ed`; every launcher entry is labelled ORIGINAL, MODERN, or HYBRID.

**Download — release `v0.1.2-kde112`:** [reunix-sysv-kde112.img](https://github.com/haseeb-heaven/ReUnix/releases/download/v0.1.2-kde112/reunix-sysv-kde112.img) · [reunix-sysv-kde112.iso](https://github.com/haseeb-heaven/ReUnix/releases/download/v0.1.2-kde112/reunix-sysv-kde112.iso) · [SHA256SUMS](https://github.com/haseeb-heaven/ReUnix/releases/download/v0.1.2-kde112/SHA256SUMS) · [release notes](https://github.com/haseeb-heaven/ReUnix/releases/tag/v0.1.2-kde112)

**UnixWare 1.0 base image (shared by both flavors) — release `v0.1.0-sysv-uw`:** [reunix-sysv-unixware10-base.img](https://github.com/haseeb-heaven/ReUnix/releases/download/v0.1.0-sysv-uw/reunix-sysv-unixware10-base.img) · [reunix-sysv-unixware10-base.iso](https://github.com/haseeb-heaven/ReUnix/releases/download/v0.1.0-sysv-uw/reunix-sysv-unixware10-base.iso) · [SHA256SUMS](https://github.com/haseeb-heaven/ReUnix/releases/download/v0.1.0-sysv-uw/SHA256SUMS) · [release notes](https://github.com/haseeb-heaven/ReUnix/releases/tag/v0.1.0-sysv-uw)

## Run it

Copy-paste download-and-boot commands for all four live releases are in [docs/RUN_COMMANDS.md](docs/RUN_COMMANDS.md); both ReUnix Modern flavors and the base image need the Tenox LEMU QEMU build with the `wd8003` NIC (see [tools/sysv/README.md](tools/sysv/README.md)).

## Active AT&T / Bell Labs True Unix development

The active implementation targets 32-bit IA-32 on AT&T / Bell Labs True Unix (Research Unix V1–V10, System III, System V / SVR4).

```sh
cmake -S . -B build && cmake --build build && ctest --test-dir build --output-on-failure
make run-x86   # boot the IA-32 disk image in QEMU; make x86-iso builds the El Torito ISO
```

## Historical attribution

Thanks to **Dennis M. Ritchie** and  **Ken Thompson** , and everyone at Bell Labs for the Unix work this project preserves, and to the AT&T System V developers who carried it forward. Attribution belongs to the source and work it describes: ReUnix UDE and other new desktop components are new project work, not components of the historical systems.

## License

New ReUnix code is MIT licensed where explicitly stated; historical Unix and third-party components retain their own notices and are not relicensed here.
