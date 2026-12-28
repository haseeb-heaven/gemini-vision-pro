# Implementation Status

Audited for issue #578 on 2026-12-27 against `develop` at commit `0affae33`;
manifest and host test counts refreshed 2026-12-28 at `2ad831e4`; the
userland command fixes and application tests were re-verified 2026-12-28 on
`develop` 67217fb9, and the POSIX option fixes were added on a branch off
`develop` 67217fb9.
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

## Host verification (re-run on `0affae33`; refreshed 2026-12-28 on `2ad831e4`)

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
| Host tests | `100% tests passed out of 51` |
| Provenance | exit 0 — `Provenance OK: 377 TUHS V7 + 888 V7/x86 = 1265 historical files verified.` |
| V10 vendored sources | 41/41 checksums OK in `vendor/research-unix-v10/v10/MANIFEST.sha256` |
| Suite manifest | `MANIFEST_OK 79 entries; all QEMU scripts registered` |

## Subsystem status

| Subsystem | Status | Implementation | Evidence | Gaps / notes |
|---|---|---|---|---|
| **Boot (ReUnix Original)** | STORED GUEST EVIDENCE | `os/kernel`, `os/user/ude_main.c`, `tools/build-reunix-image.sh` | `docs/evidence/e2e/v10.checks.tsv` (`boot`, `login` PASS, 29/29 overall); fresh image built from `develop` `7a9f07b5` on 2026-12-28 | Harness-driven single-session run |
| **Kernel core / memory / process / filesystem / drivers** | PARTIAL (stored matrix) | `os/kernel` | 2026-12-25 matrix at `e161830` in `docs/TESTING.md`; 71-suite manifest | Not re-verified on `0affae33`; QEMU suites need the out-of-tree materials kit |
| **Userland / libc** | VERIFIED (host) + STORED GUEST EVIDENCE | `os/user`, `user/commands`, `vendor/research-unix-v10/v10/cmd` | `v10-userland-commands`, `apps-userland-integration` and `apps-qemu` (2026-12-28: grep regex classes/braces, printf float/precision, seq range, long-line tail, on-target `cc`/`make` application pipeline, UDE app catalog strings); guest transcript in `docs/evidence/reunix-original-v10.md` | 41 V10 commands vendored verbatim and checksum-verified |
| **Networking** | PARTIAL | `os/kernel/reunix/net_core.c`, `net_tcp.c`, `net_inet.c` | host `reunix-net-protocol-test` RE-VERIFIED; guest `network-connectivity` ping PASS in e2e | The last recorded NIC/TCP suite (`networking-ne2000`) FAILED; full TCP interoperability is not claimed until it passes |
| **Security / auth** | PARTIAL | `os/kernel/sys`, `os/user` session auth | host `reunix-auth`, `reunix-pwhash` RE-VERIFIED; `docs/evidence/ude-lock-session-e2e.txt` | Open items listed in `docs/SECURITY_AUDIT.md`; QEMU security suites not re-run |
| **Desktop — native UDE (V7/V10)** | STORED GUEST EVIDENCE | `gui/ude` | `docs/evidence/e2e/v10.checks.tsv` 29/29 PASS (fresh image built from `develop` `7a9f07b5`, 2026-12-28); `docs/screenshots/reunix-original-desktop.png` | Harness-driven single-session run; W6 apps guest run only partially recorded |
| **ReUnix Desktop 1.0 Preview (AT&T SVR4.2)** | VERIFIED GUEST EVIDENCE | `tools/sysv/modern-desktop` | `docs/evidence/e2e/svr4-desktop.checks.tsv` 8/8 PASS; asset `reunix-sysv-desktop-1.0.img` of `v0.2.2-v10` SHA-256 verified | Re-run on the downloaded asset 2026-12-28 with the #605 driver; no MATE |
| **KDE 1.1.2 + HYBRID apps (AT&T SVR4.2)** | VERIFIED GUEST EVIDENCE | `tools/sysv/stage8-kde-session.sh`, `tools/sysv/hybrid` | `docs/evidence/e2e/kde112.checks.tsv` 15/15 PASS; asset `reunix-sysv-kde112.img` of `v0.2.2-v10` (SHA-256 verified) | Re-run on the downloaded asset 2026-12-28 |
| **GTK 3 on SVR4.2** | PARTIAL | `tools/w3/build-svr4-gtk.sh`, `os/user/cmd_gtk3_demo.c` | component probes in `docs/SVR4_GTK3_CHAIN.md`; fullscreen demo harness `tests/sysv/run-w3-svr4-gtk3.sh` (PR #569) | Full GTK 3 library not compiled; demo text is missing-glyph boxes (no fonts) |
| **Upstream MATE** | NOT FUNCTIONAL | — | `docs/C_DESKTOP_EVALUATION.md`, `docs/MATE_BRINGUP_HANDOFF.md` | Blocked by GTK 2 floor on UnixWare 1.0; no MATE binary built or booted |
| **POSIX conformance subset** | STORED GUEST EVIDENCE | `tests/conformance` | 117 PASS / 11 FAIL / 0 UNSUPPORTED of 128 (`docs/evidence/posix-conformance/results.json`) | Project-authored subset; 11 FAIL are preserved V7 `/bin/sh` probes; not certification |
| **SUS / UNIX certification** | NOT CERTIFIED | — | `docs/TRUE_UNIX_CONFORMANCE_SCORECARD.md` | 0 of 4 mandatory areas demonstrated; no authorized suite run |
| **Host tests** | VERIFIED (host) | 51 CTest targets | `ctest` 51/51 PASS | Includes `docs-evidence-consistency`, `apps-userland-integration` and `posix-options` |
| **QEMU matrix (71 suites)** | NOT RE-VERIFIED on this commit | `tests/suites.manifest` | last full matrix 2026-12-25 at `e161830` (43 PASS / 1 FAIL, `kernel-dbus` intermittent) | Run `sh tools/verify-all.sh` with the V7/x86 materials kit |

## Known verification gaps at this commit

1. `networking-ne2000` last recorded FAIL; no passing run is stored.
2. The complete QEMU matrix has not been re-run on `0affae33`.
3. GTK 3 has no fonts in the guest and the full library does not compile yet.
4. Upstream MATE is not built or booted on either track.
5. No SUS/UNIX certification; the POSIX suite is a project-authored subset.
6. The V10/BRE regex engine in the ReUnix `grep` covers the documented common
   syntax (literal, `.`, `^`, `$`, classes, POSIX classes, `*`, `+`, `?`,
   `{m,n}`, alternation and grouping) but not GNU extensions such as `\b`,
   back-references or `-r`.
