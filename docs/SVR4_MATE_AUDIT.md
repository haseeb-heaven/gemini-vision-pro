# AT&T SVR4.2 & MATE Desktop Source Audit

Recorded from direct inspection of shallow upstream clones in `reunix-materials/third_party/`.

## 1. Audited Upstream Repositories

| Component | Upstream URL | Inspected Commit SHA | Key License Files |
|---|---|---|---|
| `usl-svr42` | `https://github.com/calmsacibis995/usl-svr42` | `fe51183e3855ff974c1d0ecd38b8e9e00896ca36` | USL SVR4.2 source headers |
| `mate-desktop` | `https://github.com/mate-desktop/mate-desktop` | `24d5b753f8688435c85fa309f1a26c34451f0b33` | `COPYING` (GPL), `COPYING.LIB` (LGPL) |
| `mate-panel` | `https://github.com/mate-desktop/mate-panel` | `7ee0959bbb2302792ef2ef1993e0672192685493` | `COPYING` (GPL), `COPYING.LIB` (LGPL) |
| `marco` | `https://github.com/mate-desktop/marco` | `3e2692603901951ff5765cafe7fe4df7d8d69c13` | `COPYING` (GPL) |
| `caja` | `https://github.com/mate-desktop/caja` | `205c9c78e8b5451c58e644399748b1ef06f343e6` | `COPYING` (GPL), `COPYING.LIB` (LGPL) |

## 2. USL SVR4.2 Layout Findings (`usl-svr42`)

- Top-level trees: `common/`, `i386/`, `i386at/`, `work/`.
- Key ELF & VM definitions for IA-32: `common/head/elf.h`, `common/head/libelf.h`, and `i386/head/sys.i386/`.
- Phase 1 ReUnix clean-room C11 implementations in this branch:
  - `include/reunix/svr4_elf.h` + `src/svr4/svr4_elf.c`: ELF32 (`EM_386`, `ET_EXEC`/`ET_DYN`), `PT_LOAD`, `PT_INTERP`, and `PT_DYNAMIC` validator (`svr4-elf` CTest passing).
  - `include/reunix/svr4_vm.h` + `src/svr4/svr4_vm.c`: IA-32 multi-PDE `mmap()`/`munmap()`/`mprotect()` VMA manager across `0x00010000`–`0xBFFFFFFF` (`svr4-vm` CTest passing).

## 3. Verified MATE Desktop Build Requirements

From direct inspection of `configure.ac` and `meson.build` in the cloned MATE repositories:

- **`mate-desktop`**: `glib-2.0 >= 2.50.0`, `gio-2.0 >= 2.50.0`, `gtk+-3.0 >= 3.22.0`, `dconf >= 0.13.4`, `gdk-pixbuf-2.0`, `x11`, optional `xrandr >= 1.3`.
- **`mate-panel`**: `glib-2.0 >= 2.50.0`, `gtk+-3.0 >= 3.24.0`, `gio-unix-2.0`, `pango`, `cairo`, `dconf`, `libmate-menu`, `mate-desktop-2.0`, `libwnck-3.0`, `ice`, `sm`.
- **`marco`**: `glib-2.0 >= 2.58.0`, `gtk+-3.0`, `gio-2.0`, `pango`, `mate-desktop-2.0`, `x11`, `xres`, `libcanberra-gtk3`.
- **`caja`**: `gtk+-3.0`, `glib-2.0`, `gmodule-2.0`, `ice`, `sm`.

None of these components are claimed bootable yet; they define the exact dependency stack required over AT&T SVR4 before MATE binaries can link and launch on ReUnix.

## 4. Pinned build status (2026-12-27, issue #573)

Pinned release tarballs and SHA-256 checksums now live in
`tools/sysv/mate/sources.sha256`, built by `tools/sysv/mate/build-mate.sh`.
`mate-desktop` 1.28.3 was verified running in the SVR4.2 guest; `mate-menus`
1.28.1 builds; `marco` compile blockers and the missing dependency for every
other component are itemized in [SVR4_MATE_PORT.md](SVR4_MATE_PORT.md).
