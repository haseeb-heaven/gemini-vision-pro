# Master Repository Audit

> **Historical snapshot — superseded (issue #578, 2026-12-27).** Measured
> 2026-12-25 on `feat/baseline-audit`; branch topology has since converged on
> `develop` (default/integration branch) and `master` (stable). Current status
> is in [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) and
> [CAPABILITY_EVIDENCE.md](CAPABILITY_EVIDENCE.md).

- **Repository:** `haseeb-heaven/reunix`
- **Audit date:** 2026-12-25
- **Audit branch:** `feat/baseline-audit`
- **Method:** `git fetch origin --prune`, `git for-each-ref`, `git merge-base`, `git rev-list --left-right --count`, `git ls-tree -r --name-only`, `git diff --stat`, `git show`, plus a host CMake/CTest and provenance run on the selected baseline.
- **Evidence rule:** every statement below is derived from file contents, trees, ancestry, or executed commands. Commit subjects were used only to locate commits and are never treated as proof of behaviour.

## 1. Actual branch topology

The starting assumption that `develop` is an ancestor of every feature branch does **not** hold for the pushed `origin/develop`.

```mermaid
gitGraph
    commit id: "d598abf master/feature"
    branch origin-develop
    commit id: "7b95d96 README"
    commit id: "e1d8aae README (origin/develop)"
    checkout main
    branch v7-original-import
    commit id: "e4017d3 (base fe0eb9a)"
    checkout main
    branch v7-x86-port
    commit id: "8158c8c"
    branch v10-userland
    commit id: "c012057"
    branch modern-ude (merged)
    commit id: "573523b"
    checkout v10-userland
    branch microwindows-desktop
    commit id: "dca929b"
    checkout microwindows-desktop
    branch hybrid
    commit id: "1cad220"
    branch mate
    commit id: "8e442b4 (baseline)"
```

Concrete ancestry findings (`git merge-base --is-ancestor`, `git rev-list`):

| Fact | Evidence |
|---|---|
| `origin/develop` (`e1d8aae`) and the feature line share only `d598abf` (`origin/master`, `origin/feature`). | `git merge-base origin/develop origin/feat/mate-att-unix` → `d598abf8` |
| `origin/develop` is 2 commits ahead of `d598abf`: README-only changes (`7b95d96`, `e1d8aae`). | `git show --stat 7b95d96 e1d8aae` → `README.md` only |
| `origin/develop` is **not** an ancestor of any feature branch. | `git merge-base --is-ancestor origin/develop <branch>` → false for all six |
| A local unpushed `develop` (`fa88710`) exists and is a sibling line: V7 import plus the early UDE skeleton. Its merge-base with the feature branches is `fe0eb9a5`; it is not an ancestor of them either. | `git merge-base develop origin/feat/mate-att-unix` → `fe0eb9a5`; `git rev-list --left-right --count develop...origin/feat/mate-att-unix` → `4/165` |
| The feature chain is linear through merges and ends at `8e442b4`: `feat/v7-x86-port` → `feat/v10-userland` → `feat/microwindows-desktop` (merge of `v10-userland` and `modern-ude` at `5d99f84`) → `feat/att-unix-hybrid-desktop` → `feat/mate-att-unix`. | `git merge-base --is-ancestor` returns true for every link |
| `feat/modern-ude` (`573523b`) is an ancestor of `feat/mate-att-unix` through the `microwindows-desktop` merge. | `merge-base(is-ancestor)` true |
| `feat/mw-retarget` (`c012057`) is the same commit as `feat/v10-userland`. | `git rev-parse` equal |
| `feat/v7-original-import` (`e4017d3`) is an independent older import line based on `fe0eb9a5`; it is not an ancestor of the feature chain. | `merge-base --is-ancestor` false |
| The remote has no `feat/v7-original-import`, `feat/modern-ude`, or `feat/mw-retarget` ref. | `git ls-remote --heads origin` |

## 2. Branch inventory

File counts are repository-tracked files. `total` includes every tracked file on the branch.

| Branch | Tip | Relation to baseline `8e442b4` | Total | `kernel/` | `os/kernel` | `os/user` | `userland/` | `user/` | `gui/ude` | `gui/mw` | `tests/` | `tools/` | `docs/` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `origin/master`, `origin/feature` | `d598abf` | sibling (base of both lines) | 39 | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 1 | 0 | 12 |
| `origin/develop` | `e1d8aae` | 2 README commits ahead of `d598abf`; not ancestor | 39 | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 1 | 0 | 12 |
| local `develop` | `fa88710` | sibling; 4 commits not in the feature chain | 1342 | 108 | 0 | 0 | 403 | 0 | 25 | 0 | 15 | 0 | 12 |
| `feat/v7-original-import` | `e4017d3` | sibling; 8 commits not in baseline | 1477 | 108 | 0 | 0 | 403 | 0 | 25 | 0 | 18 | 0 | 12 |
| `origin/feat/v7-x86-port` | `8158c8c` | ancestor of baseline | 1562 | 81 | 73 | 16 | 412 | 14 | 60 | 0 | 29 | 4 | 21 |
| `origin/feat/v10-userland` | `c012057` | ancestor of baseline | 1600 | 81 | 73 | 16 | 416 | 28 | 62 | 0 | 35 | 5 | 23 |
| `origin/feat/microwindows-desktop` | `dca929b` | ancestor of baseline | 1626 | 81 | 73 | 15 | 416 | 28 | 2 | 62 | 31 | 7 | 57 |
| `origin/feat/att-unix-hybrid-desktop` | `1cad220` | ancestor of baseline | 1630 | 81 | 73 | 15 | 416 | 28 | 2 | 64 | 31 | 7 | 59 |
| `origin/feat/mate-att-unix` | `8e442b4` | **baseline candidate** | 1703 | 81 | 77 | 120 | 416 | 28 | 0 | 0 | 40 | 10 | 55 |
| `feat/modern-ude` (local only) | `573523b` | ancestor of baseline via merge | 1603 | 81 | 73 | 16 | 412 | 14 | 80 | 0 | 31 | 5 | 39 |
| `feat/mw-retarget` (local only) | `c012057` | duplicate of `feat/v10-userland` | 1600 | 81 | 73 | 16 | 416 | 28 | 62 | 0 | 35 | 5 | 23 |

Additional retained areas: `kernel/` is the historical import on every code-bearing branch; `utils/` holds 744 V7/V7x86 files from `v7-x86-port` onward; `shell/` 32 files; `system-monitor/` 33 files on V7/UDE branches and 26 on the Microwindows/MATE branches; `vendor/` 8–13 files (manifests only, upstream trees are ignored).

## 3. Per-branch audit

### 3.1 `origin/develop` (`e1d8aae`), `origin/master` (`d598abf`), `origin/feature` (`d598abf`)

- **Content:** documentation/bootstrap only (`kernel/.gitkeep`, `user/.gitkeep`, `gui/.gitkeep`, `tests/.gitkeep`, `src/reunix_info.c`, 12 docs). `origin/develop` differs only by two README commits.
- **Kernel:** none. **Userland:** none. **Desktop:** none. **Build scripts:** none.
- **Tests:** no CTest targets; only `.gitkeep`.
- **QEMU evidence:** none.
- **Provenance:** bootstrap `vendor/README.md` only; no historical source imported here.
- **Problem:** `origin/develop` is treated by CI and GitHub as the integration branch, but it does not contain any V7, kernel, userland, or desktop implementation. Feature branches do not descend from it.

### 3.2 Local `develop` (`fa88710`, not pushed)

- **Content:** 1,342 files. `kernel/` 108 (V7 import), `userland/` 403, `utils/` 719, `shell/` 32, `gui/ude` 25, `tests/` 15, 12 docs.
- **Kernel:** historical import only; no `os/kernel` C11 build tree, no QEMU kernel tests.
- **Userland:** historical V7 import only; no C11 runtime (`os/user`).
- **Desktop:** early `gui/ude` skeleton (25 files), no compositor build scripts.
- **Build scripts:** none (`tools/` absent). Tests: `tests/ude` and `tests/vendor` C sources, no QEMU runner.
- **QEMU evidence:** none recorded.
- **Provenance:** V7 manifests present under `vendor/unix-v7`; no `vendor/v7x86` split.
- **Unresolved:** diverges from the pushed `develop`; its V7 import was re-created separately on the feature line. It should not be merged as-is.

### 3.3 `feat/v7-original-import` (`e4017d3`, local only)

- **Content:** 1,477 files. `kernel/` 108, `userland/` 403, `utils/` 719, `shell/` 32, `gui/ude` 25, `tests/` 18, `vendor/` 4.
- **Kernel / userland:** pristine V7 snapshot import (`NOTICE.md` markers, V7 manifest, V7 test). No compile or boot tree.
- **Desktop:** early UDE host skeleton under `gui/ude`; no framebuffer/V7 platform backend.
- **Build scripts:** none (`tools/` absent). **Tests:** `tests/ude` host tests and vendor SHA-256 test; no QEMU scripts.
- **QEMU evidence:** none in tree.
- **Provenance:** `vendor/unix-v7/MANIFEST.sha256` only; no Nordier V7/x86 split yet.
- **Cleanliness problem:** a tracked `build-cov/` directory exists on this branch (CMake cache/compiler-probe artifacts), contrary to repository hygiene.

### 3.4 `feat/v7-x86-port` (`8158c8c`)

- **Kernel:** `kernel/` 81 historical files (V7 + Nordier V7/x86) plus `os/kernel/` 73 C11-modernized files (`conf`, `h`, `sys`, `dev`, `reunix` with `dev_fb.c`, `dev_input.c`). `HISTORICAL_CHANGES.md` records the mechanical C11 conversion and ReUnix framebuffer/input drivers.
- **Userland/libc:** `os/user/` 16 files (freestanding `v7_libc.c`, `v7_syscalls.S`, `v7_crt0.S`, minimal headers and two target commands `clear`/`uname`); `user/commands/` 13 files (12 C11 commands + CMakeLists); `userland/` 412 historical V7 files; `userland/v10` not present.
- **Desktop stack:** UDE in `gui/ude` (60 files), using vendored Nuklear (`vendor/third_party/nuklear`, MIT/Public Domain, pinned) and host/V7 platform backends; `system-monitor/` 33 files (UMonitor host tests + kernel telemetry backend).
- **Build scripts:** `tools/build-kernel.sh`, `tools/build-reunix-image.sh`, `tools/build-ude.sh`, `tools/verify-provenance.sh`. No ISO script.
- **Tests:** 29 files under `tests/{commands,tools,ude,vendor}`: host tests for UDE (`ude-*` CTest targets), framebuffer, compositor, WM, terminal, multitasking, RTC/memory discovery, entry/version; **no QEMU runner scripts**.
- **QEMU evidence:** only prose claims in docs; no committed logs or screenshots in this tree.
- **Provenance/licensing:** V7/TUHS and V7/x86 manifests split; Nordier attribution recorded. `verify-provenance.sh` scans historical directories and (on later branches) fails once `userland/v10` exists.
- **Unresolved/duplicates:** two kernel trees (`kernel/` historical and `os/kernel/` rebuilt modernized copy) coexist; two libc paths (`userland/libc` historical and `os/user/v7_libc.c`); `scripts/find_knr.py` host-side Python helper is present even though new OS code must be C11 (helper, not OS).

### 3.5 `feat/v10-userland` (`c012057`) and `feat/mw-retarget` (same commit)

- **Delta over `v7-x86-port`:** adds V10 userland work. `user/commands/` grows to 26 C11 commands (`cut`, `paste`, `head`, `tail`, `fold`, `expand`, `unexpand`, `fmt`, `xargs`, `dirname`, `printenv`, `strings`, `seq`, `printf`, `id`, `groups`, `vmstat`, `renice`, `ps`, `mk`, `useradd`, `userdel`, `hoc`, `cpio`, `compress`, `tput` and `mk`/`hoc` sources); `userland/v10/` adds 4 files (`libcurses/curses.c`, `libtermlib/termlib.c`, headers); `vendor/third_party/nuklear` tracked.
- **Kernel:** same `kernel/` 81 + `os/kernel/` 73; security hardening commits (sticky directories, link ownership, superuser mount, protected entries, kill guards, serial TX fix, per-process CPU accounting) and QEMU security test (`tests/kernel/run-qemu-security-tests.sh`, `security_guard.c`).
- **Desktop:** still `gui/ude` (62 files).
- **Build scripts:** `build-kernel.sh`, `build-reunix-image.sh`, `build-ude.sh`, `fetch-v10-source.sh`, `verify-provenance.sh`.
- **Tests:** 35 files: commands, tools, UDE host tests, `tests/v10/test_curses.c`, `tests/kernel` security QEMU, vendor; one QEMU security script.
- **QEMU evidence:** `docs/SECURITY_AUDIT.md` table quotes QEMU results; no committed serial logs on this branch.
- **Provenance:** `V10_USERLAND_PROVENANCE.md` declares the V10 code clean-room/not copied; `verify-provenance.sh` fails on `userland/v10/*` because the scan includes all of `userland/`.

### 3.6 `feat/modern-ude` (`573523b`, local only)

- **Base:** `feat/v7-x86-port`; it does **not** include the V10 userland commands (`user/commands` stays at 13).
- **Delta:** expands UDE to 80 files in `gui/ude`, 39 docs (X11R5/Xfce/SVR4 audits, Microwindows decision records, visual revamp, lock screen commits in history), 31 tests; adds `tools/build-mw-v7-demo.sh`. No `gui/mw` directory yet; it is an ancestor of `microwindows-desktop` through the merge graph.
- **Kernel/userland:** same C11 kernel and `os/user` runtime as `v7-x86-port` (73/16).
- **Evidence:** 4 docs evidence/screenshots; no QEMU runner scripts.
- **Provenance:** `vendor/unix-v7` + `vendor/v7x86` manifests; Nuklear not vendored on this branch (vendor count 8).
- **Problem:** includes a native lock-screen implementation in `gui/ude` (history) that is absent from the current baseline tip after the later Microwindows/MATE rewrites.

### 3.7 `feat/microwindows-desktop` (`dca929b`)

- **Desktop stack:** replaces `gui/ude` with `gui/mw` (62 files): ReUnix-authored Nano-X/Microwindows presentation layer, `scr_v7fb.c`, `mw_v7host.c`, `mw_session.c`, `v7compat/`; upstream Microwindows itself is **not tracked** (fetched to ignored `reunix-materials/third_party/microwindows`, pinned `77c9a355...`, MPL 1.1/GPL-2.0 per `docs/MICROWINDOWS_INTEGRATION.md`). Uses `tools/build-mw-session.sh`.
- **Kernel:** 81 historical + 73 `os/kernel`; adds 12 MiB `MAXMEM` change, serial fix, per-process CPU accounting; no `sys_mmap`/`sys_socket`/`sys_poll`/pty yet.
- **Userland:** retains V10 commands (27) and `userland/v10`; `os/user` 15 files (drops one file vs `v10-userland`).
- **Build scripts:** 7 (`build-kernel`, `build-mw-session`, `build-reunix-image`, `build-reunix-iso`, `build-v7-userland`, `fetch-v10-source`, `verify-provenance`).
- **Tests:** 31 files; `tests/mw` host tests (auth, config, theme, wm, tar, editbuf, catalog, shellutil etc.) and `tests/mw/run-qemu-mouse-test.sh`; no UDE test suite.
- **QEMU evidence:** 24 evidence/screenshot files committed under `docs/evidence` and `docs/screenshots`, including `docs/evidence/mw-qemu-e2e-log.txt` (4 lines: kernel banner, memory, RTC, framebuffer info).
- **Provenance:** V7/V7x86 + Nuklear still tracked; Microwindows provenance/license recorded in docs only, source not in repo. `verify-provenance.sh` still fails on `userland/v10`.
- **Unresolved:** the "Microwindows" direction is a rewrite of the desktop; some docs (`GUI_ARCHITECTURE.md`/`UDE_IMPLEMENTATION_PLAN.md`) were removed or superseded; QEMU evidence is screenshot-level and cannot be regenerated from a clean clone (materials are ignored).

### 3.8 `feat/att-unix-hybrid-desktop` (`1cad220`)

- **Delta over `microwindows-desktop`:** adds two GUI apps (`UDiskUsage`, `UDocumentViewer`), AT&T branding, `docs/UNIX_SOURCES.md`; `gui/mw` 64 files, docs 59, tests 31.
- **Kernel/userland:** same 81 + 73 kernel and 27 V10 commands.
- **Build/tests:** 7 tools; `tests/mw` host tests + `run-qemu-mouse-test.sh`; 25 evidence/screenshots.
- **Provenance:** same as `microwindows-desktop`; includes upstream AT&T/Bell Labs source catalog docs but no additional vendored sources.
- **Note:** this is the last branch where the UDE/Microwindows desktop tree is intact in the ancestry.

### 3.9 `feat/mate-att-unix` (`8e442b4`) — baseline candidate

- **Desktop/gui reality (important):** `gui/` contains only `.gitkeep`. The `gui/mw` tree was deleted by commit `55e67b2` ("remove custom Microwindows/UDE and start AT&T Unix MATE Desktop branch"). `mate/` holds only 12 `.desktop` branding files. The branch's own `docs/MATE_BRINGUP_HANDOFF.md` says real upstream `mate-desktop` still fails to compile and lists missing GTK/GDK/GIO surfaces.
- **`os/user` reality:** 120 files, +104 vs hybrid. These are not upstream MATE: ReUnix C11 compatibility shims implementing a subset of POSIX, GLib/GObject/GIO, cairo, Pango, gdk-pixbuf, GTK3, X11, D-Bus and dconf, plus a custom `/usr/bin/Xorg` (`cmd_xorg.c`), offline `dbus-daemon`, `ld.so.1`, and 7 `os/user/sysroot/include` fake upstream headers. Upstream MATE repositories are fetched into ignored `reunix-materials/third_party/mate/` by `tools/fetch-mate-upstream.sh`, pinned in `vendor/mate/UPSTREAM_MANIFEST.md` (18 GPL/LGPL modules); `tools/build-trueunix-sysroot.sh` builds the shims; `tools/build-mate-upstream.sh` attempts the upstream build.
- **Kernel:** `os/kernel` grows to 77 files: adds `sys_mmap.c` (`mmap`/`munmap`/`mprotect`, `MAP_SHARED` refcount, `sys_futex`), `sys_poll.c`, `sys_socket.c` (`AF_UNIX` stream/dgram + peer creds; `AF_INET` loopback), `reunix/pty.c`, and expands user VA from 4 MiB to 64 MiB (`utab.c`); adds ELF32 `ET_EXEC` loading, `ET_DYN` `dlopen`, and `PT_INTERP`/`ld.so.1`. All changes are recorded in `HISTORICAL_CHANGES.md`; historical `kernel/` remains untouched (81 files).
- **Userland/libc:** keeps V10 commands; adds `os/user` shims and test programs (`cmd_posixtest`, `cmd_threadtest`, `cmd_inet`, etc.) and `os/user/v7_libc.c`/`v7_dl.c`/`v7_pthread.c`.
- **Other new code:** `src/svr4/` (host clean-room ELF32/VM/IPC validators: `svr4_elf.c`, `svr4_vm.c`, `svr4_ipc.c`), `src/desktop/app_registry.c` (19 U-prefixed apps, all `available=false` except `UControlCenter` boolean), tests `tests/svr4`, `tests/desktop`, 10 tools, `vendor/mate` + `vendor/openindiana` manifests.
- **Tests:** 40 test files; 17 QEMU runner scripts (`tests/kernel/run-qemu-*.sh`): dbus, dlopen, elf32, glib-cairo, gtk3, inet, libdbus, mmap, os-services, poll, ptinterp, pty, security, socket, sysroot, thread, x11; host CTest 16 tests.
- **Verified in this audit:** host `cmake -S . -B build && cmake --build build && ctest` → **16/16 passed** (13.55 s). `tools/verify-provenance.sh` → **exit 1**, reporting the four `userland/v10/*` files as untracked historical files.
- **QEMU evidence:** 11 old evidence files under `docs/evidence` (Microwindows-era screenshots/logs that no longer correspond to any desktop code on this branch). No recent serial logs for the 17 QEMU scripts are committed. QEMU boot/verification is being produced by the parallel REUN-3 thread.
- **Provenance/licensing:** V7/V7x86 manifests and notices preserved; ReUnix additions marked `ReUnix project code` at file head; MATE/OpenIndiana upstream sources are not committed. GPLv2+/LGPLv2+ MATE licensing is only referenced, not vendored.
- **Unresolved:** baseline contains custom GTK/X11 shims whose naming ("True Unix GTK+ 3") can be mistaken for upstream; no upstream MATE binary exists in tree; desktop direction conflict with the program's UDE identity; `gui/mw` and `gui/ude` deleted; `os/user` shims duplicate kernel tests in `src/svr4`; docs include stale QEMU evidence.

## 4. Cross-cutting findings

### 4.1 Kernel provenance status (all code branches)

- `kernel/` is a **historical mixed snapshot**, not byte-identical TUHS V7: per `vendor/v7x86/PROVENANCE.md`, 377 files are byte-identical TUHS V7 and 894 files are Robert Nordier V7/x86 0.8a modified/new files. However, `kernel/NOTICE.md` still states "Everything in this directory is original Research Unix V7 kernel source ... file contents and file names are unchanged." That notice contradicts the manifest split for the 894 V7/x86 files and should be corrected in a docs follow-up (no code change needed).
- `os/kernel/` is derived from Nordier V7/x86 and mechanically modernized to C11 (per-file headers carry the V7/Nordier notices plus "Changed Codebase (ReUnix project): Mechanically modernized to C11"). ReUnix additions carry the `ReUnix project code` header and are logged in `HISTORICAL_CHANGES.md`.
- `kernel/` remains untouched across branches; all modifications live in `os/kernel/`, `os/user/`, `src/`, `gui/`, `tools/`.

### 4.2 Userland/libc

- Historical V7 `userland/` (416 files on the baseline) and `shell/` are preserved.
- Target runtime: `os/user/v7_libc.c`, `v7_syscalls.S`, `v7_crt0.S`, `posix_shim.c`, `v7_dl.c`, `v7_pthread.c`, `ldso.c`, plus `os/user/sysroot` shims.
- V10 work is clean-room (`user/commands` 26 commands, `userland/v10` curses/termlib only); upstream V10 snapshot is not tracked.
- Duplicate/overlapping command sets exist (historical `utils/` V7 commands vs new `user/commands/` C11 ports). This is intentional per issue #55, but ownership must prevent two definitions of the same command being installed.

### 4.3 Desktop stacks and third-party dependencies

| Stack | Where | Third-party code | Status at baseline tip |
|---|---|---|---|
| UDE / Nuklear (`gui/ude`) | `v7-x86-port`, `v10-userland`, `modern-ude` | Nuklear (MIT/PD, tracked in `vendor/third_party/nuklear`) | Not present at `8e442b4`; last intact on `feat/modern-ude` (80 files) and `feat/v10-userland` (62 files) |
| Microwindows/Nano-X (`gui/mw`) | `microwindows-desktop`, `att-unix-hybrid-desktop` | Microwindows pinned `77c9a355...` MPL 1.1/GPL-2.0, **not tracked** (ignored materials) | Not present at `8e442b4`; last intact on `1cad220` (64 files) |
| "True Unix" GTK3/X11/D-Bus sysroot shims (`os/user/lib*_trueunix.c`, `cmd_xorg.c`) | `mate-att-unix` | Upstream MATE 18 repos GPLv2+/LGPLv2+ pinned in `vendor/mate/UPSTREAM_MANIFEST.md`, not tracked; OpenIndiana recipes reference only | Present at baseline, experimental, upstream MATE not built |
| X11R5 / Xfce / OpenIndiana audits | docs on `modern-ude`/`hybrid`/`mate` | None imported | Reference-only |

Only Nuklear is actually tracked third-party code. Upstream MATE, Microwindows, USL SVR4.2, and OpenIndiana trees are fetched into the git-ignored `reunix-materials/` directory.

### 4.4 Provenance and licensing issues to resolve

1. **`tools/verify-provenance.sh` fails on the baseline** (`exit 1`) because it recursively scans `userland/` and flags the clean-room `userland/v10` files. CI runs this script on every PR/push. Fix requires either excluding `userland/v10` from the historical scan or moving those files; this is a code/tooling change beyond this audit.
2. **`kernel/NOTICE.md` overstates purity** (see 4.1); historical files are V7/x86-modified, not all unmodified V7.
3. **Stale/duplicate provenance docs**: `docs/TRUE_UNIX_AUDIT.md` claims "16/16 CTest passed" (verified) and many QEMU PASS results (not reproducible here); `docs/MATE_BRINGUP_HANDOFF.md` acknowledges upstream MATE does not compile.
4. **Untracked source of record:** image builds require `reunix-materials/extracted/v7x86-vm/.../hd0.img` and `.../boot` which are not in the repository; there is no V7/x86 fetch script analogous to `fetch-v10-source.sh`. Clean-clone boot is therefore impossible without manual materials.
5. **Third-party licensing not vendored:** MATE (GPL/LGPL) and Microwindows (MPL/GPL) license texts are not in the repository; provenance is documented but redistribution/attribution review is pending if they are ever committed or linked into binaries.
6. **Host-side Python artifacts:** `scripts/find_knr.py` and tracked `scripts/__pycache__/find_knr.cpython-312.pyc` exist on the baseline (host helper, not OS implementation). The `.pyc` should be untracked.
7. **`REUNIX.MD` is absent and gitignored** even though `AGENTS.md` requires every task to read it.
8. **Historical attribution wording:** `tools/build-reunix-iso.sh` writes "Historical Unix V7 foundation by Dennis M. Ritchie and Ken Thompson" and then attributes UDE to the ReUnix project, which is consistent; README on the baseline says "MATE-inspired hybrid graphical desktop" even though the branch has committed to upstream MATE bring-up — documentation drift.

### 4.5 Duplicate / unresolved implementations

- Two kernel source trees: historical `kernel/` and modernized `os/kernel/`; two C libraries: historical `userland/libc` and `os/user/v7_libc.c`; two V10 command paths (`utils/` V7 originals and `user/commands/` clean-room ports).
- Three desktop lineages in history: `gui/ude` (Nuklear UDE), `gui/mw` (Microwindows/Nano-X UDE), and the `mate-att-unix` True Unix sysroot shims; baseline has only the third (and it is reference-only).
- SVR4 clean-room primitives in `src/svr4/svr4_{elf,vm,ipc}.c` duplicate the kernel implementations in `os/kernel/sys/{sys1.c,sys_mmap.c,sys_socket.c}`; `src/svr4` is host-tested but not wired into the kernel on the baseline.
- `system-monitor/` has both host unit tests and kernel telemetry readers; `gui/mw` had its own `mw_sysmon.c`; keep one owner.
- `os/user/cmd_*` are both test harnesses and target binaries; they should not become production user commands without ownership review.

## 5. Validation performed by this audit

On the merged integration baseline (`integration/v7-baseline`, based on `8e442b4`, merge commit `c58d35c`):

```sh
cmake -S . -B build
cmake --build build --parallel
ctest --test-dir build --output-on-failure
# 16/16 passed in 13.55 s
./tools/verify-provenance.sh
# exit 1: untracked/missing historical files: userland/v10/include/curses.h,
# userland/v10/include/termlib.h, userland/v10/libcurses/curses.c,
# userland/v10/libtermlib/termlib.c
```

QEMU kernel tests were not re-run by this audit (the parallel boot-evidence thread owns that evidence; QEMU now exists on the host at `/opt/homebrew/bin/qemu-system-i386`). The image build depends on untracked materials, so a clean-clone reproduction requires the materials kit described in section 4.4.
