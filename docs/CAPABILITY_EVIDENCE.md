# ReUnix capability evidence map

Audit for issue #578 (documentation versus implementation). This document maps
each capability the project claims in `README.md`, `CHANGELOG.md` and the
release notes to the code that implements it and the test or guest evidence
that backs it.

- **Audit date:** 2026-12-27; manifest count and host test count refreshed
  2026-12-28 on `develop` at commit `67217fb9` and again 2026-12-31 on
  `develop` at `150f2841` (host CTest 54/54, manifest 90 suites, MATE guest
  suites in section B)
- **Repository:** `haseeb-heaven/ReUnix`, branch `develop` at commit `150f2841`
  (the original audit branch was `feature/issue-578-doc-evidence-audit`)
- **Rule:** a capability is never listed as working because its code exists or
  because a configuration step succeeded. `PASS` is only claimed where a test
  or guest run actually recorded it.

## Verification vocabulary

| Token | Meaning |
| --- | --- |
| **RE-VERIFIED (host)** | The command was re-run by this audit on this commit; raw result is recorded in section A. |
| **STORED GUEST EVIDENCE** | A guest (QEMU) run recorded in the repository by an earlier thread, at the cited commit/image. It is real evidence but this audit did not re-run it. |
| **PARTIAL** | A bounded subset has evidence; the listed remainder does not. |
| **NOT VERIFIED** | Code exists but there is no recorded run; it is not claimed as working. |
| **NOT PRESENT** | No implementation at this commit. |

The original audit did **not** start any QEMU guest: two guests were running
from other threads during the audit window. The guest rows outside the
MATE subsection below are that stored evidence, and their commits are stated
so they cannot be mistaken for a fresh run. The MATE rows were re-run in fresh
UnixWare 1.0 QEMU guests on 2026-12-31 at `150f2841`.

## A. Host re-runs (`0affae33` audit; refreshed 2026-12-28 at `2ad831e4`; refreshed 2026-12-31 at `150f2841`)

| Step | Command | Result |
| --- | --- | --- |
| Host configure + build | `cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug` and `cmake --build build --parallel` | exit 0 |
| Host test suite | `ctest --test-dir build --output-on-failure` | `100% tests passed out of 54` (2026-12-31, `150f2841`) |
| Historical provenance | `sh tools/verify-provenance.sh` | exit 0, `Provenance OK: 377 TUHS V7 + 888 V7/x86 = 1265 historical files verified.` |
| Vendored V10 command sources | `(cd vendor/research-unix-v10/v10/cmd && shasum -a 256 -c ../MANIFEST.sha256)` | 41/41 `OK` |
| Live release and assets | `gh release view v0.2.2-v10` | only `v0.2.2-v10` exists; all six `.img`/`.iso` files named in `README.md` plus one combined `SHA256SUMS` are present as assets |
| Manifest registrations | `sh tests/check-manifest.sh` | ``MANIFEST_OK 90 entries; all QEMU scripts registered`` |

Reproduce:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build --parallel
ctest --test-dir build --output-on-failure
sh tools/verify-provenance.sh
(cd vendor/research-unix-v10/v10/cmd && shasum -a 256 -c ../MANIFEST.sha256)
sh tests/check-manifest.sh
```

## B. Capability to evidence map

The automated suite manifest is `tests/suites.manifest`: 92 suites (66 QEMU,
7 host, 16 System V, 2 meta, 1 coverage) covering the host, build, boot, kernel,
memory, process, filesystem, drivers, networking, security, auth, userland,
desktop, System V, provenance and coverage facets.
The last recorded complete matrix is in `docs/TESTING.md` (run at commit
`e161830`, 2026-12-25: 43 PASS, 1 FAIL, details in
`tests/reports/verify-e1618303eb1c3b6ddb5af97273b51bea51cd72ae`). That matrix
predates the current commit and is for the V7/V10 track only.

### ReUnix Original — Research Unix V10 userland + native UDE (V7/V10 track)

| Claim | Code | Evidence | State |
| --- | --- | --- | --- |
| Boots to login / UDE greeter on a fresh V10 image built from `develop` | `os/kernel`, `os/user/ude_main.c`, `tools/build-reunix-image.sh` | `docs/evidence/e2e/v10.checks.tsv` (`boot`, `login`, `desktop-startup`, `login-desktop` PASS), `docs/evidence/e2e/report.md` | STORED GUEST EVIDENCE (fresh image built from `develop` `7a9f07b5`, 2026-12-28, 29/29 PASS) |
| 41 upstream V10 commands vendored and installed | `vendor/research-unix-v10/v10/cmd`, `tools/build-v10-userland.sh` | checksum manifest RE-VERIFIED (41/41 OK); guest transcript excerpt in `docs/evidence/reunix-original-v10.md`; host test `v10-userland-commands` RE-VERIFIED | RE-VERIFIED (sources) + STORED GUEST EVIDENCE (guest behaviour) |
| Native UDE desktop: panel, windows, terminal, files, editor, calculator, monitor, workspaces, lock screen, settings, logout/login | `gui/ude` | `docs/evidence/e2e/v10.checks.tsv` (29/29 PASS), screenshots `docs/evidence/e2e` and `docs/screenshots/reunix-original-desktop.png` | STORED GUEST EVIDENCE (fresh image built from `develop` `7a9f07b5`, 2026-12-28, 29/29 PASS); 29 checks by one driver, no independent re-run |
| W6 app suite (Archive, Screenshot, Disk Usage, Package Manager, Menu Editor, Clock, Browser, Document Viewer, Snake) | `gui/ude/UAppsExtra.c`, `gui/ude/USnake.c` | host `ude-tests` in CTest (RE-VERIFIED build/pass); guest run recorded for Snake/UDE in `docs/evidence/snake-app` | PARTIAL: host path RE-VERIFIED, guest run stored; Document Viewer is text-only (PDF out of scope) |
| V5/V6 kernel/userland features (ptys, pty-backed terminal, UID/session lock, package manager) | `os/kernel`, `os/user` | `docs/evidence/ude-lock-session-e2e.txt`, `docs/evidence/e2e/v10.checks.tsv` | STORED GUEST EVIDENCE |
| Memory, process, filesystem, drivers, security, auth, kernel matrix | `os/kernel` | `docs/TESTING.md` matrix at `e161830`; suites in `tests/suites.manifest` | STORED (2026-12-25 complete run); NOT RE-VERIFIED on `0affae33` |
| Networking: NE2000 driver, ARP/IPv4/ICMP/UDP/TCP, static config | `os/kernel/reunix/net_core.c`, `os/kernel/reunix/net_tcp.c`, `os/kernel/reunix/net_inet.c` | code described in `docs/NETWORKING.md`; host `reunix-net-protocol-test` RE-VERIFIED; guest `network-connectivity` (ping 10.0.2.2) PASS in `docs/evidence/e2e/v10.checks.tsv` | PARTIAL: loopback + e2e ping have stored guest PASS; the last recorded NIC/TCP suite run (`networking-ne2000`) FAILED (see `docs/TESTING.md`), so full TCP interoperability is **not** claimed |
| Lock screen, wrong-password deny, unlock, logout | `gui/ude` session code | `docs/evidence/ude-lock-session-e2e.txt`, `docs/evidence/ude-lock-session-serial.txt`, lock screenshot captures | STORED GUEST EVIDENCE |

### ReUnix Modern — AT&T System V R4.2 (UnixWare 1.0) track

| Claim | Code | Evidence | State |
| --- | --- | --- | --- |
| UnixWare 1.0 (AT&T SVR4.2-derived) base boots in LEMU QEMU | `tools/sysv/README.md` | the base image ships inside the `reunix-sysv-desktop-1.0.img` and `reunix-sysv-kde112.img` assets of `v0.2.2-v10`; guest boot recorded in `docs/evidence/releases/2026-12-28.md` | STORED GUEST EVIDENCE |
| ReUnix Desktop 1.0 Preview: C11/Xlib desktop, 4 workspaces, menu, apps, editor save | `tools/sysv/modern-desktop/rd_desktop.c`, `tools/sysv/modern-desktop/rd_apps.c`, `tools/sysv/modern-desktop/rd_suite.c` | `docs/evidence/e2e/svr4-desktop.checks.tsv` (8/8 PASS), `docs/screenshots/sysv-reunix-desktop-1.0.png`, asset `reunix-sysv-desktop-1.0.img` of `v0.2.2-v10` (SHA-256 verified) | PASS 8/8 on the downloaded release image (2026-12-28, driver after #605) |
| KDE 1.1.2 (`kwm`, `kpanel`, `kfm`, `krootwm`, `kvt`, `kedit`, `kcalc`) with ORIGINAL/MODERN/HYBRID labels, lock/logout entries | `tools/sysv/stage8-kde-session.sh`, `tools/sysv/hybrid` | `docs/evidence/e2e/kde112.checks.tsv` (15/15 PASS), `docs/screenshots/sysv-kde112-session.png`, asset `reunix-sysv-kde112.img` of `v0.2.2-v10` (SHA-256 verified) | PASS on the downloaded release image (2026-12-28) |
| HYBRID apps drive original AT&T tools (`ed`, `ls`, files) | `tools/sysv/hybrid` | `docs/evidence/sysv-kde-eval/hybrid-acceptance.txt`, `docs/HYBRID_APPS.md`, e2e `hybrid-ed-window`/`hybrid-fm-window` PASS | STORED GUEST EVIDENCE |
| AT&T System V tools still work in the guest (`ed`, `vi`, `sed`, `awk`, `tar`, `cpio`, `compress`) | historical guest userland | `docs/evidence/sysv-e2e/att-tools-e2e.txt` | STORED GUEST EVIDENCE |
| Xfce 3.8.18 / GTK+ 1.2 evaluation (not shipped) | `tools/sysv` stage scripts | `docs/C_DESKTOP_EVALUATION.md`, `docs/evidence/sysv-cde-eval` | STORED GUEST EVIDENCE; not part of any live release |
| GTK 3.24.38 chain: GLib/GIO, FreeType, Fontconfig, pixman, Cairo, gdk-pixbuf, ATK, HarfBuzz, Pango all build and pass component probes; GTK 3 toolkit compile blocked on Xlib internals | `tools/w3/build-svr4-gtk.sh`, `os/user/svr4` | `docs/SVR4_GTK3_CHAIN.md`; guest probe logs under `build-x86/svr4` (untracked) | STORED GUEST EVIDENCE (component probes); GTK 3 full toolkit NOT BUILT |
| Real GTK 3.24.38 demo window runs fullscreen on the ReUnix X11 server in the SVR4.2 guest | `os/user/cmd_gtk3_demo.c`, `os/user/x11_server.c`, `os/user/svr4/s4_vbe_present.c` | harness `tests/sysv/run-w3-svr4-gtk3.sh`; run recorded in Captain report REUN-77 (PR #569, 9 harness checks PASS, 800x600x32, screenshot under `~/.capy/work/gtk3-fullscreen`); no raw log committed to the repo | PARTIAL: demo runs, text renders as missing-glyph boxes (no fonts in guest), full GTK 3 library still not compiled |
| Upstream MATE 1.x desktop on AT&T SVR4.2 | `tools/sysv/mate`, `os/user/x11_server.c`, `os/user/svr4` | see the MATE table below and `docs/SVR4_MATE_PORT.md` (2026-12-31 snapshot) | **PARTIAL, verified in the UnixWare 1.0 guest**: real MATE session components run; `sysv-mate-session` and caja still fail, see open items below |
| Networking on SVR4.2 | `os/user/svr4` TLI sockets | `docs/SVR4_GTK3_CHAIN.md` (two-process AF_UNIX stream PASS) | STORED GUEST EVIDENCE |
| UnixWare media licensing | out-of-tree media, not committed | `tools/sysv/README.md` | Media stays outside the repo; USL/AT&T rights unresolved |

### MATE desktop stack on AT&T SVR4.2 — guest evidence at `150f2841` (2026-12-31)

The S4 sysroot (libc with the #663 file-backed heap), the ReUnix X11 server,
the GTK 3 chain and the MATE components were rebuilt from `develop` at
`150f2841`; every row below is a fresh UnixWare 1.0 (AT&T SVR4.2) QEMU guest
run by the evidence thread on that commit. Full narrative in
`docs/SVR4_MATE_PORT.md`.

| Claim | Code | Evidence | State |
| --- | --- | --- | --- |
| Upstream MATE stack compiles from pinned tarballs with isolated patches (mate-desktop 1.28.3, mate-menus 1.28.1, marco 1.28.2, mate-session-manager 1.28.2, mate-settings-daemon 1.28.0, mate-panel 1.28.8, caja 1.28.1) | `tools/sysv/mate/build-mate.sh`, `tools/sysv/mate/patches` | rebuilt from this commit for the evidence refresh (static 32-bit ELF) | RE-VERIFIED (compile) |
| marco window manager: decorations, titlebar pixels, move, resize, iconify, restore, close | `tests/sysv/run-w3-svr4-marco.sh` | 19/19 PASS on `150f2841`; `docs/screenshots/marco-wm.png` | PASS (guest, 2026-12-31) |
| mate-settings-daemon owns `org.mate.SettingsDaemon` and publishes `Net/ThemeName=Menta`, `Net/IconThemeName=menta` | `tests/sysv/run-w3-svr4-mate-msd.sh` | 8/8 PASS on `150f2841` | PASS (guest, 2026-12-31) |
| GSettings keyfile backend, `GtkSettings` Menta theme and menta icon theme through the XSETTINGS bridge | `tests/sysv/run-w3-svr4-mate-gsettings.sh` | 19/19 PASS on `150f2841` | PASS (guest, 2026-12-31) |
| Appearance set (icons, Menta GTK/Marco theme, wallpaper, schemas, dconf profile) with a live session probe | `tests/sysv/run-w3-svr4-mate-appearance.sh` | 24 PASS / 1 FAIL (`REUNIX_PANEL_ALIVE`, the test's own mate-panel is refused by the session-autostarted one); `docs/screenshots/mate-appearance.png` | PARTIAL (guest, 2026-12-31) |
| Real `dbus-daemon` session bus on the SVR4 TLI socket shim (`unix:path=/tmp/reunix-bus`) | `tests/sysv/run-w3-svr4-dbus-session.sh` (suite `sysv-dbus-session`) | 9/9 PASS on `150f2841` | PASS (guest, 2026-12-31) |
| HYBRID U* apps (UNote, UDrive, UCalculator, UTerminal, UFiles, UEditor) with provenance labels; UFiles window shows original AT&T System V `/usr/bin/ls` output | `tests/sysv/run-w3-svr4-mate-hybrid.sh` (suite `sysv-mate-hybrid`) | 12/12 PASS; `docs/screenshots/mate-hybrid.png` | PASS (guest, 2026-12-31) |
| U* app desktop entries, labels, start and registry checks | `tests/sysv/run-w3-svr4-mate-uapps.sh` (suite `sysv-mate-uapps`) | 32/32 PASS on `150f2841` | PASS (guest, 2026-12-31) |
| S4 heap and user-thread stress (32 slots, 200+200 threads, 30 MiB heap) | `tests/sysv/run-w3-svr4-thread-stress.sh` (suite `sysv-thread-stress`) | 8/8 PASS, `REUNIX_S4_THREAD_STRESS_OK` | PASS (guest, 2026-12-31) |
| Full MATE session autostart (mate-session + marco + mate-panel + caja + msd) | `tests/sysv/run-w3-svr4-mate-session.sh` (suite `sysv-mate-session`) | 11 PASS / 13 FAIL on two runs at `150f2841` and once at `de574487`: dbus and mate-session start and stay alive, the screenshot shows the landed session, but `mate-settings-daemon` logs `Unable to register client: Timeout was reached`, so marco/mate-panel/caja are not autostarted before the probe and the late marco fails the decoration probe; `docs/screenshots/mate-session.png`, `docs/screenshots/mate-panel.png` | **FAIL (open)** — timing/liveness, not a claimed PASS |
| Caja 1.28.1 file manager window | `tests/sysv/run-w3-svr4-caja.sh` | 3 PASS / 2 FAIL at `150f2841` and again at `de574487`: caja aborts on `Icon 'image-missing' not present in theme Adwaita`; `docs/screenshots/caja-desktop.png`, `docs/screenshots/caja-folder.png` | **FAIL (open)** |

Still not built for this track: `mate-control-center`, `pluma`, `mate-terminal`
(blocked on `libmarco-private` staging, `gtksourceview-4`/`libpeas`, and
`vte-2.91` respectively). No MATE release is claimed.

### Cross-cutting claims

| Claim | Evidence | State |
| --- | --- | --- |
| Historical provenance (377 TUHS V7 + 888 V7/x86 = 1,265 files) | `sh tools/verify-provenance.sh` | RE-VERIFIED (exit 0) |
| Authenticity measurements (29.8% byte-identical TUHS V7, counts) | `docs/ATT_UNIX_AUTHENTICITY_AUDIT.md` | Measured 2026-12-25/26 at commit `0cba1c3c`; the file-verification step is RE-VERIFIED on `0affae33`, the per-line counts were not recomputed by this audit |
| POSIX conformance subset: 137 probes, 137 PASS, 0 FAIL, 0 UNSUPPORTED, 100.00% | `docs/evidence/posix-conformance/results.json`, `docs/evidence/posix-conformance/results.md` | STORED GUEST EVIDENCE (integration tree, image `reunix-v10-0.2.2-x86.img` sha256 `febeec01...`); numbers match `docs/TRUE_UNIX_CONFORMANCE_SCORECARD.md` (checked by `docs-evidence-consistency`) |
| SUS / UNIX certification | `docs/TRUE_UNIX_CONFORMANCE_SCORECARD.md`, `docs/CERTIFICATION_TARGET.md` | **Not certified; 0 of 4 mandatory areas demonstrated** |
| Host coverage | `tests/reports/coverage-e1618303eb1c3b6ddb5af97273b51bea51cd72ae.txt` | Stored at `e161830`; not re-run on `0affae33` |
| Releases buildable and installable per `docs/RUN_COMMANDS.md` | `docs/RUN_COMMANDS.md` | Release assets RE-VERIFIED; the boot one-liners were run by the release threads for the four images, not re-run by this audit |

## C. Honest completion scores (separate, never combined)

| Area | Score | Basis |
| --- | --- | --- |
| OS core (V7/V10 kernel, userland, boot) | Substantial with stored guest evidence; not re-verified on this commit | `docs/TESTING.md` matrix at `e161830`, e2e 29/29 on a fresh `develop` image 2026-12-28 |
| Desktop (UDE, ReUnix Desktop 1.0, KDE 1.1.2, MATE) | Working in guest runs for UDE, ReUnix Desktop 1.0 and KDE 1.1.2. MATE on SVR4.2 is PARTIAL: marco, mate-settings-daemon, GSettings/appearance, dbus session and the HYBRID U* apps pass fresh guest suites; `sysv-mate-session` autostart and caja are open (2026-12-31) | e2e TSV checks, `docs/SVR4_GTK3_CHAIN.md` status, `docs/SVR4_MATE_PORT.md` snapshot |
| Compatibility (POSIX subset) | 137/137 on a project-authored subset; not certification | `docs/evidence/posix-conformance/results.json` |
| Security | PARTIAL (kernel guards, accounts, session lock; open items in `docs/SECURITY_AUDIT.md`) | `docs/SECURITY_AUDIT.md`, host `reunix-auth`/`reunix-pwhash` RE-VERIFIED |
| Certification readiness | 0 of 4 mandatory areas; not certified | `docs/TRUE_UNIX_CONFORMANCE_SCORECARD.md` |

## D. Corrections made by this audit (issue #578)

| File | Previous claim | Correction |
| --- | --- | --- |
| `docs/IMPLEMENTATION_STATUS.md` | Dated 2026-12-25 at baseline `8e442b4`: "tests out of 16", UDE "NOT PRESENT", provenance failing | Rewritten for `0affae33`: 45 host tests, UDE and both System V flavors present with stored guest evidence, provenance passing; old baseline noted as superseded |
| `docs/ISSUE_MAP.md` | "Audit date 2026-12-25" presented as current reality (#62/#61 NOT STARTED, lock screen NOT PRESENT) | Marked as a historical snapshot at `8e442b4` and given a current-status table pointing at this document |
| `docs/RELEASE_PROCESS.md` | Releases cut from `master`; gate expects "out of 38" tests | `develop` is the integration/default branch; gate expects all 45 host tests |
| `docs/BUILDING.md` | "ctest: 100% tests passed out of 16" from 0.0.4-alpha | Current recorded result at `0affae33`: 45/45 |
| `docs/TESTING.md` | Status matrix shown as current state; manifest implied 44 entries | Matrix explicitly labelled historical (`e161830`, 2026-12-25); manifest now 92 suites; host CTest 52 |
| `docs/screenshots/README.md` | "keeps three full-frame ... entries" | README Showcase has two entries (ReUnix Original, ReUnix Modern with two flavors) |
| `docs/DESKTOP_COMPLETENESS_AUDIT.md` | Baseline measurements at `72c827b` presented without a supersession note | Superseded banner added at the top; body left intact as historical evidence |
| `docs/MASTER_REPOSITORY_AUDIT.md` | Historical topology audit at 2026-12-25 | Superseded banner added at the top |
| `docs/V10_USERLAND_PROVENANCE.md` | "No verbatim V10 source files were copied; the snapshot is not redistributed" | Updated: 41 V10 command sources are vendored verbatim under `vendor/research-unix-v10/v10/cmd` since `v0.2.0-v10`; the full snapshot still stays out of the repo |
| `docs/SVR4_GTK3_CHAIN.md` | GTK 3.24.38 "compile blocked ... not run" | Updated header status: full GTK 3 toolkit still not compiled, but the standalone GTK 3.24.38 demo links and runs fullscreen on the ReUnix X11 server (PR #569), with text missing glyphs (no fonts) |
| `docs/evidence/e2e/report.md` | Cited `v10-e2e.log`, `svr4-desktop-e2e.log` which are not in the repo | Points to the tracked `*.checks.tsv` and `report.json` that actually exist |
| `docs/CAPABILITY_EVIDENCE.md` | New | This mapping and its consistency test `tests/tools/test_doc_evidence.sh` |

## E. Known gaps that remain (not fixed by documentation)

1. **Full networking validation is missing.** `networking-ne2000` last recorded a
   FAIL (wrong `ifconfig` octets, no ICMP/TCP/UDP traffic); only loopback and the
   e2e ping have stored PASS evidence. Full TCP interoperability must not be
   claimed until the suite passes and its log is stored.
2. **Guest matrix not re-run on `2ad831e4`.** The complete 90-suite matrix and
   the 66 QEMU suites need a fresh `sh tools/verify-all.sh` on this commit
   with the V7/x86 materials kit.
3. **The e2e runs are harness-driven single-session runs** (one driver per OS);
   they exercise real guest UI but are not independent test suites.
4. **GTK 3 has no fonts in the guest** (missing-glyph boxes) and the full
   toolkit still fails to compile against the public Xlib subset.
5. **MATE on AT&T SVR4.2 is partial.** Verified on `150f2841` in the guest:
   marco, mate-settings-daemon/XSETTINGS, GSettings/appearance, the TLI dbus
   session bus and the HYBRID U* apps. Open: `sysv-mate-session` autostart
   liveness/timing (`11 PASS / 13 FAIL`), caja aborting on the missing
   `image-missing` icon, the appearance test's own mate-panel racing the
   session-autostarted panel, and mate-control-center/pluma/mate-terminal not
   built yet. See `docs/SVR4_MATE_PORT.md`.
6. **No raw log is committed** for the GTK 3 fullscreen run (harness exists,
   log lives under untracked `build-x86`).
7. **No SUS/UNIX certification**; the POSIX suite is project-authored.
