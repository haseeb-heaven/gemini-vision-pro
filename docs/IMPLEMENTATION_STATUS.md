# Implementation Status

Audited for issue #578 on 2026-12-27 against `develop` at commit `0affae33`.
This replaces the 2026-12-25 baseline audit at `8e442b4` (kept in git history);
that baseline predates the restored UDE desktop, the Research Unix V10 userland,
the complete host test suite and the System V track's working images, so its
"NOT PRESENT" / "out of 16" entries are no longer current.

The per-claim evidence map is [CAPABILITY_EVIDENCE.md](CAPABILITY_EVIDENCE.md).
Every row below names the evidence it rests on; a row is never promoted from
source presence alone.

**Status definitions used here**

- **VERIFIED (host)** — re-run by this audit on `0affae33`.
- **STORED GUEST EVIDENCE** — a QEMU run recorded in the repo at the cited
  commit/image; not re-run by this audit (two guests from other threads were
  running during the audit window).
- **PARTIAL** — a bounded subset has evidence; listed work is missing.
- **NOT VERIFIED** — code exists, no recorded run; not claimed as working.
- **NOT FUNCTIONAL / NOT PRESENT** — no working implementation.

## Host verification re-run on `0affae33`

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build --parallel
ctest --test-dir build --output-on-failure
sh tools/verify-provenance.sh
sh tests/check-manifest.sh
```

| Step | Result |
| --- | --- |
| Host build | exit 0 |
| Host tests | `100% tests passed out of 45` (44 before this audit's `docs-evidence-consistency` test) |
| Provenance | exit 0 — `Provenance OK: 377 TUHS V7 + 888 V7/x86 = 1265 historical files verified.` |
| V10 vendored sources | 41/41 checksums OK in `vendor/research-unix-v10/v10/MANIFEST.sha256` |
| Suite manifest | `sh tests/check-manifest.sh` exits 1: 55 suites registered but 7 QEMU scripts are unregistered (listed in `docs/CAPABILITY_EVIDENCE.md`) |

## Subsystem status

| Subsystem | Status | Implementation | Evidence | Gaps / notes |
|---|---|---|---|---|
| **Boot (ReUnix Original)** | STORED GUEST EVIDENCE | `os/kernel`, `os/user/ude_main.c`, `tools/build-reunix-image.sh` | `docs/evidence/e2e/v10.checks.tsv` (`boot`, `login` PASS); release `v0.2.1-v10` assets confirmed | Branch-build e2e 2026-12-27; not re-run in this audit |
| **Kernel core / memory / process / filesystem / drivers** | PARTIAL (stored matrix) | `os/kernel` | 2026-12-25 matrix at `e161830` in `docs/TESTING.md`; 55-suite manifest | Not re-verified on `0affae33`; QEMU suites need the out-of-tree materials kit |
| **Userland / libc** | VERIFIED (host) + STORED GUEST EVIDENCE | `os/user`, `user/commands`, `vendor/research-unix-v10/v10/cmd` | `v10-userland-commands` and host tests RE-VERIFIED; guest transcript in `docs/evidence/reunix-original-v10.md` | 41 V10 commands vendored verbatim and checksum-verified |
| **Networking** | PARTIAL | `os/kernel/reunix/net_core.c`, `net_tcp.c`, `net_inet.c` | host `reunix-net-protocol-test` RE-VERIFIED; guest `network-connectivity` ping PASS in e2e | The last recorded NIC/TCP suite (`networking-ne2000`) FAILED; full TCP interoperability is not claimed until it passes |
| **Security / auth** | PARTIAL | `os/kernel/sys`, `os/user` session auth | host `reunix-auth`, `reunix-pwhash` RE-VERIFIED; `docs/evidence/ude-lock-session-e2e.txt` | Open items listed in `docs/SECURITY_AUDIT.md`; QEMU security suites not re-run |
| **Desktop — native UDE (V7/V10)** | STORED GUEST EVIDENCE | `gui/ude` | `docs/evidence/e2e/v10.checks.tsv` 29/29 PASS; `docs/screenshots/reunix-original-desktop.png` | Harness-driven single-session run; W6 apps guest run only partially recorded |
| **ReUnix Desktop 1.0 Preview (AT&T SVR4.2)** | STORED GUEST EVIDENCE | `tools/sysv/modern-desktop` | `docs/evidence/e2e/svr4-desktop.checks.tsv` 8/8 PASS; release `v0.1.2-sysv-desktop` assets confirmed | FreeType text rendering works; no MATE |
| **KDE 1.1.2 + HYBRID apps (AT&T SVR4.2)** | STORED GUEST EVIDENCE | `tools/sysv/stage8-kde-session.sh`, `tools/sysv/hybrid` | `docs/evidence/e2e/kde112.checks.tsv` 15/15 PASS; release `v0.1.1-kde112` (prerelease) | Lock/logout staging fixed in `v0.1.1-kde112` |
| **GTK 3 on SVR4.2** | PARTIAL | `tools/w3/build-svr4-gtk.sh`, `os/user/cmd_gtk3_demo.c` | component probes in `docs/SVR4_GTK3_CHAIN.md`; fullscreen demo harness `tests/sysv/run-w3-svr4-gtk3.sh` (PR #569) | Full GTK 3 library not compiled; demo text is missing-glyph boxes (no fonts) |
| **Upstream MATE** | NOT FUNCTIONAL | — | `docs/C_DESKTOP_EVALUATION.md`, `docs/MATE_BRINGUP_HANDOFF.md` | Blocked by GTK 2 floor on UnixWare 1.0; no MATE binary built or booted |
| **POSIX conformance subset** | STORED GUEST EVIDENCE | `tests/conformance` | 117 PASS / 11 FAIL / 0 UNSUPPORTED of 128 (`docs/evidence/posix-conformance/results.json`) | Project-authored subset; 11 FAIL are preserved V7 `/bin/sh` probes; not certification |
| **SUS / UNIX certification** | NOT CERTIFIED | — | `docs/TRUE_UNIX_CONFORMANCE_SCORECARD.md` | 0 of 4 mandatory areas demonstrated; no authorized suite run |
| **Host tests** | VERIFIED (host) | 45 CTest targets | `ctest` 45/45 PASS | Includes `docs-evidence-consistency` added by this audit |
| **QEMU matrix (55 suites)** | NOT RE-VERIFIED on this commit | `tests/suites.manifest` | last full matrix 2026-12-25 at `e161830` (43 PASS / 1 FAIL, `kernel-dbus` intermittent) | Run `sh tools/verify-all.sh` with the V7/x86 materials kit |

## Known verification gaps at this commit

1. `networking-ne2000` last recorded FAIL; no passing run is stored.
2. The complete QEMU matrix has not been re-run on `0affae33`.
3. GTK 3 has no fonts in the guest and the full library does not compile yet.
4. Upstream MATE is not built or booted on either track.
5. `sh tests/check-manifest.sh` exits 1: 7 QEMU scripts (`run-qemu-marco-test.sh`, `run-qemu-v10-userland-test.sh`, `run-qemu-w6-ude-test.sh`, `run-qemu-x11-w2-test.sh`, and the three `tests/w3/run-qemu-w3-*-test.sh` scripts) are not registered in `tests/suites.manifest`, so `host-manifest-check` fails.
6. No SUS/UNIX certification; the POSIX suite is a project-authored subset.
