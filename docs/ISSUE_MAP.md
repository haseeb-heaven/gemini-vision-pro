# GitHub Issue Map vs Branch Reality

> **Historical snapshot — superseded (issue #578, 2026-12-27).**
> The audit below was measured on 2026-12-25 at baseline `8e442b4` (before the
> UDE desktop, Research Unix V10 userland, POSIX conformance suite and System V
> track images landed). Its "NOT STARTED" / "NOT PRESENT" rows describe that
> baseline, not current `develop`. Current capability status and its evidence
> are in [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) and
> [CAPABILITY_EVIDENCE.md](CAPABILITY_EVIDENCE.md). The body below is kept
> unchanged as the historical record.

## Current reality versus this snapshot (2026-12-27, develop `0affae33`)

| Snapshot row | Snapshot said | Current state with evidence |
|---|---|---|
| #63 authenticity / POSIX / certification | No authenticity audit; no conformance run | `docs/ATT_UNIX_AUTHENTICITY_AUDIT.md`, `docs/TRUE_UNIX_CONFORMANCE_SCORECARD.md` (128 probes: 117 PASS / 11 FAIL, all V7 `/bin/sh`), provenance 1,265 files OK; not certified |
| #62 System V foundation | No System V branch or build | UnixWare 1.0 (AT&T SVR4.2) boots in LEMU QEMU; the Desktop 1.0 Preview and KDE 1.1.2 images ship in the single `v0.2.2-v10` release; see `docs/SYSV_KDE_TRACK.md` |
| #61 Desktop for System V | Not started | ReUnix Desktop 1.0 Preview and real KDE 1.1.2 released in the single `v0.2.2-v10` release; re-run on the downloaded assets: KDE 1.1.2 e2e 15/15 PASS, ReUnix Desktop 1.0 Preview e2e 7/8 (`editor-save-file` fails). See `docs/evidence/releases/2026-12-28.md` |
| #55 Import Unix V10 userland | 26 clean-room commands, snapshot not vendored | 41 original V10 commands vendored verbatim in `vendor/research-unix-v10/v10/cmd` (checksums verified) plus the clean-room commands in `user/commands` |
| #54 Security audit | Partial (~40%) | Partial: kernel guards, accounts, session lock e2e recorded; open items in `docs/SECURITY_AUDIT.md` |
| #53 TCP/IP networking | Loopback only | NE2000 ISA driver, IPv4/ARP/ICMP/UDP/TCP stack, DNS resolver and DHCP client in `os/kernel/reunix/net_*.c` and `os/user` (`docs/NETWORKING.md`); suites `networking-ne2000`, `networking-inbound`, `networking-dns`, `networking-dhcp`, `networking-sockapi`, `networking-config-link` PASS. Bounded stack: no IPv4 fragmentation, no congestion control/SACK, polled PIO NIC, no STREAMS |
| #25 / #44 lock screen and user switching | Not present | UDE session lock, wrong-password deny and unlock recorded in `docs/evidence/ude-lock-session-e2e.txt`; KDE lock/logout entries in `v0.1.2-kde112` |
| #4 native ReUnixUI | Absent at baseline | Native C11 UDE restored in `gui/ude`; e2e 29/29 PASS; deterministic host `ude-tests` |
| #5 V9/V10 tools as optional packages | Partial | Not revisited since the snapshot; V10 commands ship in the default image |

## Original audit (2026-12-25, baseline `8e442b4`)

- **Repository:** `haseeb-heaven/reunix`
- **Audit date:** 2026-12-25
- **Issues reviewed (read-only):** #63, #62, #61, #55, #54, #53, #25, #5, #4, and closed #44.
- **Rule:** this audit does **not** close, reopen, edit, or create issues or duplicates. States below are the repository's current states plus the true completion state measured from code at baseline `8e442b4` and the branches named.

## Summary table

| Issue | State | Branch / code reality | True completion | Primary gaps |
|---|---|---|---|---|
| #63 True Unix authenticity / POSIX / UNIX certification | OPEN | Docs on `feat/mate-att-unix`; no certification artifact | **PARTIAL research / NOT COMPLIANT** | No `docs/ATT_UNIX_AUTHENTICITY_AUDIT.md`; no POSIX or SUS conformance run; "True Unix" name exceeds evidence |
| #62 System V foundation (SVR4.2 / illumos / Solaris 11.4) | OPEN | No System V branch or source build; docs only | **NOT STARTED** (research notes only) | No chosen baseline build/boot, no x86-64 port, no SVR4 snapshot in repo |
| #61 Desktop environment for System V | OPEN | No System V desktop | **NOT STARTED** | Entire deliverable absent; do not mix with V7 UDE |
| #55 Import Unix V10 userland | OPEN | `feat/v10-userland` (`c012057`) and descendants | **PARTIAL (~70% of listed scope)** | 26 commands + 2 libraries; snapshot not vendored; libpicfile, V10 ipc/netfs, dev tools comparisons deferred |
| #54 Security / safety / filesystem integrity audit | OPEN | `feat/v10-userland` onward; `docs/SECURITY_AUDIT.md` | **PARTIAL (~40% of phases)** | Lock/logout/user-switch UX, supplementary groups, full syscall audit/fuzzing, boot integrity, password rotation workflow missing |
| #53 TCP/IP networking | OPEN | `os/kernel/sys/sys_socket.c` on `feat/mate-att-unix` | **SUPERSEDED — at baseline 8e442b4 loopback only; now NE2000 + IPv4/ARP/ICMP/UDP/TCP (see top table)** | No STREAMS, IPv4 fragmentation or congestion control; polled PIO NIC |
| #25 Lock screen and user switching | OPEN | Duplicate of closed #44; old lock-screen code in `feat/modern-ude` history not at baseline | **DUPLICATE / NOT PRESENT at baseline** | No lock screen/session auth tests on baseline; no user-switch isolation |
| #44 (closed) Lock screen and user switching | CLOSED (completed) | Same as #25 | **Unverifiable at baseline** | Closed without code/tests in baseline; lock screen code existed only in `gui/ude` before it was removed |
| #5 Evaluate V9/V10 tools as optional packages | OPEN | Overlaps #55; `mk`/`ps`/`hoc` etc. in `user/commands` | **PARTIAL / SUPERSEDED** | No feasibility matrix for sam/rc; tools are not optional package separation; no V9 `sam`/V10 `rc` |
| #4 Native ReUnixUI windowing (Blit-informed) | OPEN | `gui/ude` (Nuklear UDE) and `gui/mw` in ancestry; removed at baseline; design docs on `origin/develop` | **PARTIAL design; implementation absent at baseline** | No reviewed ReUnixUI contract; no deterministic window/focus/redraw tests at baseline; primary UDE restore needed |

---

## #63 — True Unix — AT&T Authenticity, POSIX and UNIX Certification Readiness

- **State:** OPEN, `enhancement`.
- **Reality on branches:**
  - The issue requires a `docs/ATT_UNIX_AUTHENTICITY_AUDIT.md` and a standards/certification plan. No such file exists at the baseline; `docs/TRUE_UNIX_AUDIT.md`, `docs/TRUE_UNIX_COMPATIBILITY.md`, `docs/TRUE_UNIX_INVENTORY.md` exist only on the `feat/mate-att-unix` line and are self-assessments, not a certification audit.
  - The C11 kernel exposes V7 syscalls plus new syscalls 45 (`poll`), 49/50/57 (`mmap`/`munmap`/`mprotect`), 58 (`socketcall`), 63 (`futex`), but many POSIX interfaces are custom shims in `os/user` (`libgtk3_trueunix.c` etc.), not a standards-conformant libc.
  - No POSIX test suite (e.g. Open POSIX / LSB) is present in the repo. The issue explicitly distinguishes source authenticity from standards certification; the repo currently has neither a complete authenticity audit nor a certification campaign.
- **Dependencies:** #55 (V10 userland), #54 (security), #53 (networking), and the System V track separately.
- **Tests present:** no authenticity/certification test; host CTest only smoke/command tests.
- **Acceptance criteria status:** not met — no complete source-origin classification with percentages, no POSIX conformance evidence, no SUS edition/certification scope document.
- **Missing work:** produce the authenticity audit; decide specification/certification target; add POSIX test harness; audit syscall/process/filesystem gaps; declare non-certified status honestly.

## #62 — System V Foundation: Evaluate SVR4.2, illumos and Oracle Solaris 11.4

- **State:** OPEN, `enhancement`. Explicitly a **separate x86-64 System V track** and must not destabilize the V7 kernel.
- **Reality on branches:**
  - No `system-v` branch or SVR4.2 kernel/userland build exists. `docs/UNIX_SOURCES.md` and `docs/SVR4_MATE_AUDIT.md` catalogue reference repositories and pinned commits; upstream clones live only in ignored `reunix-materials/third_party/`.
  - `src/svr4/*` on `feat/mate-att-unix` is a clean-room host-side validator/manager for ELF32, VM, and IPC, not an SVR4.2 kernel or x86-64 system.
  - No x86-64 code exists in this repository; architecture constraint for V7 remains IA-32.
- **Dependencies:** separate track; issue #61 desktop for System V; #53 networking research overlaps.
- **Tests:** host `tests/svr4/{test_svr4_elf,test_svr4_vm,test_svr4_ipc}.c` cover the clean-room primitives only, not System V.
- **Acceptance criteria status:** not met (no documented selection decision, no SVR4 inventory comparison committed, no source verification/manifest for SVR4.2, no build/boot evidence, no x86-64 plan).
- **Missing work:** all acceptance deliverables; strict branch separation; licensing verification of USL SVR4.2 before any source is committed.

## #61 — Desktop Environment for SystemV

- **State:** OPEN.
- **Reality on branches:** only research audits exist (`docs/x11r5-*`, `docs/xfce-portability/*` on `modern-ude`/`hybrid`, `docs/MATE_DESKTOP_PLAN.md` on `mate`), all written around the V7/IA-32 branch. No System V desktop, X11 server for System V, or desktop implementation exists.
- **Dependencies:** #62 must establish System V first; historical X11R5/SVR4 sources must be verified for licensing.
- **Tests:** none for a System V desktop.
- **Acceptance criteria status:** not met.
- **Missing work:** all research/implementation/deliverables from the issue; do not conflate V7 UDE with the System V desktop track (issue itself forbids mixing tracks).

## #55 — Import Unix V10 Userland

- **State:** OPEN. Starting branch was `feat/v7-x86-port`; current implementation lives on `feat/v10-userland` (`c012057`) and descendants.
- **What exists:**
  - `user/commands/` (26 C11 commands): `cut`, `paste`, `head`, `tail`, `fold`, `expand`, `unexpand`, `fmt`, `xargs`, `dirname`, `printenv`, `strings`, `seq`, `printf`, `id`, `groups`, `vmstat`, `renice`, `ps`, `mk`, `useradd`, `userdel`, `hoc`, `cpio`, `compress`, `tput`; source per command built by `user/commands/CMakeLists.txt`.
  - `userland/v10/` (4 files): `libcurses/curses.c` (partial subset; `subwin` returns NULL), `libtermlib/termlib.c`; headers `curses.h`, `termlib.h`.
  - Tests: `tests/commands/test_v10_commands.sh`, `tests/commands/test_accounts.sh`, `tests/v10/test_curses.c`; host CTest suite passed 16/16 on the baseline.
  - Provenance/decision docs: `docs/V10_SOURCE_INVENTORY.md`, `docs/V10_USERLAND_PROVENANCE.md`; `tools/fetch-v10-source.sh` pins upstream commit `59b9cdae...`.
- **Deviations from the issue text:** no `vendor/research-unix-v10/` tracked snapshot and no `utils/v10/` directory; instead clean-room C11 implementations live in `user/commands/` and `userland/v10/`, with upstream snapshot kept local/ignored to avoid redistributing questionable-license V10 code. This is a documented policy decision, not a silent omission.
- **Missing:** `libpicfile` (deferred, Jerq target), V10 `libdbm`/`libm`/`libmp` comparison/import decisions done (kept V7), `lex`/`yacc`/`lint` backport analysis done and deferred, `u9fs`, `ipc/`, `netfs/` not imported; no `mk` test in repo? host tests include v10-userland-commands; no direct `mk` test file maybe test script covers some.
- **Acceptance criteria status:** substantial partial; all 17 named commands implemented as clean-room ports plus extras; libraries partial; snapshot/vendor form differs from issue.
- **Blocking defect:** `tools/verify-provenance.sh` fails on the added `userland/v10` files (CI blocker; needs a tooling fix).

## #54 — Critical OS Security, Safety & Filesystem Integrity Audit

- **State:** OPEN, `bug`. `docs/SECURITY_AUDIT.md` self-declares "partially complete".
- **Implemented and claimed verified (per code + doc):**
  - protected root/system entries and system inodes in `unlink`, `chmod`, `chown`, `link` (`os/kernel/sys/sys4.c`, `sys2.c`, `main.c`); sticky directory unlink semantics; owner/root link check; root-only `mount`/`umount` in `os/kernel/sys/sys3.c`; `kill` guards for swapper/init/SSYS/ZOMB/idle and `setprio` in `sys4.c`; serial TX fix in `os/kernel/dev/sr.c`; per-process CPU accounting; UID drop to `reunix` (1000) and salted SHA-256 `/etc/shadow` verification lived in the deleted `gui/mw` (`mw_auth.c`, `mw_session.c`) and is **not present at baseline**; account tools `useradd`/`userdel` exist in `user/commands`; `tests/kernel/security_guard.c` + `run-qemu-security-tests.sh`.
  - Host tests `reunix-accounts` and `v10-userland-commands` passed in this audit; QEMU security test was not re-run here.
- **Missing / open (from code and `docs/SECURITY_AUDIT.md`):** interactive login/logout/lock and user-switching; supplementary group membership; full audit/fuzzing of all syscalls; boot integrity verification; password rotation workflow; UDE desktop trash system was in the removed desktop and is not at baseline; per-user session isolation/desktop settings not testable at baseline; complete audit of memory safety impossible under V7 segmentation.
- **Acceptance / true state:** partial — kernel destructive-path protections and a security test exist, but most phases of #54 are incomplete or absent at baseline.
- **Dependencies:** #55, #53, #25 (lock/user switch), and future desktop restore.

## #53 — TCP/IP Networking

> **Superseded (issue #578, 2026-12-28):** the baseline text below describes `8e442b4`. Current implementation and test evidence are in the current-reality table above and `docs/NETWORKING.md`.

- **State:** OPEN, `enhancement`.
- **What exists:** `os/kernel/sys/sys_socket.c` on `feat/mate-att-unix` extends `K_AF_INET` loopback `127.0.0.1`/`0.0.0.0` stream/dgram over the path-keyed endpoint encoding; `os/user/posix_shim.c` translates `sockaddr_in` and supplies `inet_addr`; `netinet/in.h`, `arpa/inet.h` headers; tests `tests/kernel/run-qemu-inet-test.sh`, `run-qemu-socket-test.sh`, `run-qemu-poll-test.sh`.
- **Not present:** TCP/IP protocol stack, routing, ARP, ICMP, UDP/TCP state machines, NIC/Ethernet driver, STREAMS, SVR4.2 networking sources (`vendor/usl-svr42` absent; only referenced), DNS, non-loopback addresses; `docs/TRUE_UNIX_AUDIT.md` §6 explicitly states "loopback only; no TCP/IP protocol stack, NIC driver, or Ethernet yet".
- **Acceptance criteria status:** not met — this is a loopback IPC feature, not TCP/IP networking.
- **Missing work:** acquire/pin SVR4.2 networking reference with license review; implement a bounded TCP/IP stack or port reference code; add NIC driver; add QEMU networking tests; keep scope separate from V7 baseline ABI unless approved.

## #25 — Build a proper lock screen and user-switching workflow

- **State:** OPEN. **Duplicate of closed #44** (same title/scope; #44 is CLOSED COMPLETED).
- **Reality on branches:**
  - At baseline `8e442b4` there is no lock screen or user-switching implementation (grep finds no lock/session-switch code in `gui/`, `src/`, `tests/`; `gui/` is empty).
  - Historical UDE code on `feat/modern-ude` (`gui/ude/desktop.c`, `ude_nuklear.c`) has a lock-screen draw/interaction path and commit history mentions "native lock screen"; `tests/ude` has no lock-state/input-blocking tests. That code was deleted when the desktop was replaced.
  - `docs/SECURITY_AUDIT.md` open items explicitly list "interactive graphical login/logout/user-switch greeter yet" and no supplementary groups.
- **Dependencies:** #54 (isolation/permissions), UDE restore (ADR-002).
- **Acceptance criteria status:** not met at baseline; duplicate needs reconciliation by the Captain/owner, not by this audit.
- **Missing work:** lock/unlock flow with authentication, input blocking to locked apps, failed-auth handling, logout/user-switch semantics only when isolation exists, tests for lock state/input blocking/timeout/logout; decide disposition of duplicate #25 vs closed #44 without deleting history.

## #5 — Evaluate selected V9/V10 userland tools as optional ReUnix packages

- **State:** OPEN, `enhancement`, `[LATER]`.
- **Reality:** overlaps #55. `mk`, `ps`, `hoc`, `tput`, `compress`, etc. are implemented in `user/commands/` and built by the main `CMakeLists.txt` (not as optional packages); feasibility/provenance notes exist in `docs/V10_SOURCE_INVENTORY.md` and `docs/V10_USERLAND_PROVENANCE.md`; no V9 `sam` and no V10 `rc` work; no per-tool feasibility matrix table in the issue's exact format; no optional install toggles.
- **Dependencies:** #55.
- **Tests:** covered in host `v10-userland-commands`; no optional-build test.
- **Acceptance criteria status:** partial (tool-by-tool notes partly present; optional omission requirement not met; V9/V10 source licensing review only partially documented).
- **Missing work:** publish feasibility matrix for sam/rc and selected tools; decide optional package mechanism; ensure tools can be omitted without affecting boot; preserve notices.

## #4 — Design a native ReUnixUI windowing system informed by the Bell Labs Blit

- **State:** OPEN, `enhancement`, `[LATER]`.
- **Reality:**
  - Design docs on `origin/develop` and `feat/v7-x86-port`: `docs/GUI_ARCHITECTURE.md` (UDE architecture, optional Nuklear/stb_truetype/etc., V7 calls only, bounded system-call additions) and `docs/UDE_IMPLEMENTATION_PLAN.md` (phases, repository architecture). Neither was present in `origin/feat/mate-att-unix` (`docs/DESKTOP_SHELL.md` and `docs/MATE_DESKTOP_PLAN.md` remain, while UDE docs were removed/renamed).
  - Implementations in history: native UDE `gui/ude` (Nuklear; compositor, WM, desktop, terminal, files, settings, lock screen) on `v7-x86-port`/`v10-userland`/`modern-ude`; Microwindows/Nano-X `gui/mw` on `microwindows-desktop`/`hybrid`; tests under `tests/ude` and `tests/mw`. **At the baseline tip both trees are deleted**, and only reference-only X11/MATE shims remain.
  - No evidence of Blit source copied (no Blit files found); Blit/V8V9 mpx/mux analysis is documented in planning docs but not as a dedicated interface spec.
- **Dependencies:** ADR-002 (primary UDE direction); #25 lock screen; #54 desktop security.
- **Acceptance criteria status:** design partially exists on `origin/develop` and older branches; minimal implementation on V7/x86 existed in ancestry but is absent at baseline; deterministic host tests existed (`tests/ude`, `tests/mw`) but not at baseline; reviewed architecture doc for the chosen UDE direction still needed.
- **Missing work:** restore UDE primary implementation on integration baseline; finalize ReUnixUI interface spec (display surfaces, windows, input, focus, clipping, redraw, client communication); keep WM/compositor separate from V7 shell; ensure deterministic host tests and QEMU run; document which concepts are Blit-inspired vs new.

## #44 — Build a proper lock screen and user-switching workflow (CLOSED)

- **State:** CLOSED, completed; **duplicate of #25**.
- **Reality:** no corresponding implementation or test remains at baseline `8e442b4`; the only lock-screen code seen is historical `gui/ude` on `feat/modern-ude`, removed before the baseline. The close reason cannot be verified from current tree.
- **Action:** do not reopen or alter; map #25 to this closed issue and let the Captain decide duplicate disposition after desktop restore and #54 isolation work.
