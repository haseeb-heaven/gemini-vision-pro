# ReUnix testing guide

ReUnix verification is driven by one machine-readable manifest
([tests/suites.manifest](../tests/suites.manifest)) and two entry points:

- `sh tests/run-tests.sh [selector ...]` — manifest-driven runner for the host,
  QEMU, build, System V and coverage suites.
- `sh tools/verify-all.sh` — full pipeline: clean build, host tests, coverage,
  provenance, kernel build, image build, boot test, every QEMU suite and the
  System V track checks, with logs and a report under
  `tests/reports/verify-<sha>/`.
- `sh tests/coverage.sh` — LLVM source-based host coverage measurement and
  report generation (`tests/reports/coverage-<sha>.txt` and `.json`).

Status vocabulary: `PASS FAIL SKIP UNSUPPORTED BLOCKED NOT_RUN`.
A suite is `PASS` only when its command exits 0, its declared marker strings
are present in the combined output, and it did not print `SKIP`. `BLOCKED`
means a prerequisite is missing (missing image, QEMU, sysroot package, media),
or the suite itself exited 2 to report the same. `SKIP` means the body did not
run (for example `tools/test-boot.sh` when QEMU is absent) and is never counted
as `PASS`. `run-tests.sh` and `verify-all.sh` exit non-zero when any suite
`FAIL`s; `BLOCKED`/`SKIP` do not fail the exit status but are always reported.

## Suite manifest (`tests/suites.manifest`)

Pipe-separated, one suite per line, `#` comments allowed:

```text
id|facet|tier|timeout_s|command|markers|requires
```

| Field | Meaning |
| --- | --- |
| `id` | unique suite id used in reports and `--select` |
| `facet` | system facet for summary grouping: `host`, `build`, `boot`, `kernel`, `memory`, `process`, `filesystem`, `drivers`, `networking`, `security`, `auth`, `userland`, `desktop`, `sysv`, `provenance`, `coverage` |
| `tier` | `host`, `coverage`, `meta` (build phase), `qemu`, `sysv` |
| `timeout_s` | hard bound enforced by the runner with `timeout` (scaled by `--timeout-scale`) |
| `command` | shell command run from the repo root; placeholders `@ROOT@`, `@BUILD_DIR@`, `@IMAGE@`, `@VERSION@` |
| `markers` | semicolon-separated substrings that must appear in stdout+stderr on exit 0 |
| `requires` | semicolon-separated prerequisites checked first: `qemu`, `image`, `host-tools`, `materials`, `clang`, `ld.lld`, `od`, `readelf`, `bash`, `timeout`, `sysv-svr4-disk`, `sysv-unixware-disk`. Out-of-tree desktop images are deliberately not tokens: those suites invoke `tools/sysv/check-media.sh` and exit 2 with their own `BLOCKED` reason, so the report never shows a bare `missing prerequisite: <token>` |

Runner selectors: `host`, `qemu`, `meta`, `sysv`, `coverage`, `all`
(host+meta+qemu+sysv), any facet name, or any suite id. Common options:
`--build-dir DIR`, `--no-build`, `--report-dir DIR`, `--results FILE`,
`--manifest FILE`, `--timeout-scale N`, `--list`.

Command exit codes map to status as follows: `0` → PASS (after marker/SKIP
checks), `2` → BLOCKED, `124` (runner timeout) → FAIL, any other non-zero →
FAIL. Each suite's raw log is written to `<report-dir>/<id>.log`.

`sh tests/check-manifest.sh` validates the manifest (7 fields per line, unique
ids, and every `tests/*/run-qemu-*.sh` script registered). It runs as the
`host-manifest-check` suite. The manifest registers 87 entries, including the
seven QEMU scripts that were previously missing (`kernel-x11-w2`,
`kernel-w6-ude`, `kernel-v10-userland`, `kernel-marco`, `w3-gio`, `w3-glib`,
`w3-zlib`), and `host-inputs-manifest` validates the pinned input inventory.

## Full pipeline (`tools/verify-all.sh`)

```sh
export REUNIX_MATERIALS=/path/to/reunix-materials   # V7/x86 baseline kit + hd0.img
sh tools/verify-all.sh
```

Phases, in order:

1. **clean** — removes `build/`, `build-cov/`, `build-make/`, `build-x86/`
   (skip with `--no-clean`).
2. **host** — `host-build` (CMake configure + build), `host-ctest` (all CTest
   targets), `host-make-test`, `host-provenance` (`tools/verify-provenance.sh`)
   and `host-manifest-check`.
3. **coverage** — `tests/coverage.sh` (see below).
4. **build** — `meta-kernel-build` (`tools/build-kernel.sh`) and
   `meta-image-build` (`tools/build-reunix-image.sh`).
5. **boot** — `boot-test` (`tools/test-boot.sh`), then every QEMU suite in the
   manifest (kernel, networking, memory, process, filesystem, drivers,
   security, auth, userland, desktop/X11).
6. **sysv** — System V track checks.

Outputs in `tests/reports/verify-<sha>/`:

- `header.txt` — mandatory report header: commit sha, branch, toolchain
  (compiler/cmake/ld.lld), target arch, QEMU version, QEMU config, test
  command, start/finish timestamps, exit code, report output path, artifact
  sha256 + image size, totals.
- `summary.md` — header, facet summary table, per-suite result table, coverage
  headline, log locations, final exit code.
- `results.tsv` — `status id facet tier seconds detail` for every suite.
- `logs/<id>.log` — raw output for each suite.

The pipeline prints the totals and every FAIL/BLOCKED line, and exits non-zero
on any FAIL. `--no-clean`, `--build-dir DIR`, `--report-dir DIR`,
`--manifest FILE`, `--no-sysv` are supported.

## Coverage measurement (`tests/coverage.sh`)

```sh
sh tests/coverage.sh                 # configure build-cov, build, run CTest, report
sh tests/coverage.sh --no-build      # reuse an already-built coverage tree
```

The script configures `build-cov` with `-DREUNIX_ENABLE_COVERAGE=ON` (adds
`-fprofile-instr-generate -fcoverage-mapping`), builds every host tool/test,
runs the full CTest suite with `LLVM_PROFILE_FILE`, merges profiles with
`llvm-profdata`, and reports with `llvm-cov` across every instrumented binary
(`-object` for each). The CMake `coverage` target delegates to the same script
(`cmake --build build-cov --target coverage`).

Instrumented scope: host-side C code that executes on the host — CTest test
binaries and the host tools they invoke (`src/tools`, `src/svr4`,
`src/desktop`, `system-monitor`, `gui/ude` host adapter, `os/user/v7_auth.c`,
host-built userland commands, V10 curses subset). `tests/` and `vendor/` are
excluded from the product-code headline but shown in the full table.

Reports:

- `tests/reports/coverage-<sha>.txt` — product-code headline, per-file table,
  full table, uncovered functions list, and the documented list of code that
  host coverage cannot measure (kernel/guest-only paths, historical and
  third-party code).
- `tests/reports/coverage-<sha>.json` — totals (product and all host code) and
  per-file percentages for agent consumption.
- `tests/reports/coverage-<sha>-ctest.log` — CTest output for the coverage run.

The target is 100% line/branch coverage for host-testable modules where
sensible. Anything that cannot reach 100% is recorded rather than gamed:
kernel and guest-only paths run in QEMU and are covered by the QEMU matrix,
not by the host profile; historical sources (`kernel/`, `userland/`, `utils/`,
`shell/`) and `vendor/` are not instrumented; host-conditional platform
branches may remain uncovered on one host.

## Historical status matrix (2026-12-25, develop e161830 + verification pipeline)

> **Not current (issue #578, 2026-12-27).** This matrix records one complete
> `verify-all.sh` run at commit `e161830` on 2026-12-25 and is kept as evidence.
> Since then the manifest has grown to **74 suites** and the host CTest suite to
> **49 tests** (re-run at `2ad831e4` on 2026-12-28: `100% tests passed out of
> 49`). The complete matrix has not been re-run on `2ad831e4`; current
> per-capability status is in [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md)
> and [CAPABILITY_EVIDENCE.md](CAPABILITY_EVIDENCE.md).

<!-- STATUS_MATRIX_START -->
Measured by `sh tools/verify-all.sh` on 2026-12-25 against commit
`e161830` (branch `feat/verification-pipeline`, 39 min, artifact image sha256
`d6b34ec9...`), before merging develop's later networking PR. Full report:
`tests/reports/verify-e1618303eb1c3b6ddb5af97273b51bea51cd72ae/summary.md`.

After merging develop (which added `tests/networking/run-qemu-net-*.sh` and a
host network-stack CTest test) the manifest holds **46 entries** and host CTest
holds **41 tests**. Targeted run on the merged tree: `networking-inbound`
PASS (58 s), `networking-ne2000` FAIL (ifconfig reports wrong address octets,
no ICMP/TCP/UDP traffic). Filed as an issue; the clean 44-suite run below did
not include these two suites.

| Facet | PASS | FAIL | SKIP | UNSUPPORTED | BLOCKED | NOT_RUN |
| --- | --- | --- | --- | --- | --- | --- |
| host | 4 | 0 | 0 | 0 | 0 | 0 |
| provenance | 1 | 0 | 0 | 0 | 0 | 0 |
| coverage | 1 | 0 | 0 | 0 | 0 | 0 |
| build | 2 | 0 | 0 | 0 | 0 | 0 |
| boot | 1 | 0 | 0 | 0 | 0 | 0 |
| kernel | 13 | 1 | 0 | 0 | 0 | 0 |
| userland | 2 | 0 | 0 | 0 | 0 | 0 |
| desktop | 1 | 0 | 0 | 0 | 0 | 0 |
| networking | 2 | 0 | 0 | 0 | 0 | 0 |
| memory | 1 | 0 | 0 | 0 | 0 | 0 |
| process | 1 | 0 | 0 | 0 | 0 | 0 |
| filesystem | 1 | 0 | 0 | 0 | 0 | 0 |
| drivers | 7 | 0 | 0 | 0 | 0 | 0 |
| security | 2 | 0 | 0 | 0 | 0 | 0 |
| auth | 1 | 0 | 0 | 0 | 0 | 0 |
| sysv | 3 | 0 | 0 | 0 | 0 | 0 |
| **TOTAL** | 43 | 1 | 0 | 0 | 0 | 0 |

- `host` = 5 suites: build, CTest (40 host tests at the time of the run), make test, provenance, manifest check.
- One FAIL: `kernel-dbus` timed out internally after `DBUS_OWNER_REG_OK`
  (a targeted retry of the same suite passed in 90 s). See Known failures.
- Coverage (host, product code excluding tests/ and vendor/): regions 61.43%,
  functions 84.72%, lines 62.05%, branches 47.46%; 275 of 990 tracked functions
  are uncovered. Full table: `tests/reports/coverage-e1618303eb1c3b6ddb5af97273b51bea51cd72ae.txt`.
- Docs and handoff: `docs/TESTING.md`, `tests/suites.manifest`.

| App / module | Previous | Now |
| --- | --- | --- |
| host CTest tests | 38 | 40 (`reunix-pwhash`, `umonitor-monitor` added) |
| host product line coverage | 60.55% | 62.05% |
| host product function coverage | 83.40% | 84.72% |
| uncovered tracked functions | 285 | 275 |

### Per-suite results (full run)

| Suite | Facet | Status | Seconds | Coverage / notes |
| --- | --- | --- | --- | --- |
| host-build | host | PASS | 6 | cmake configure + build |
| host-ctest | host | PASS | 21 | 40/40 CTest tests |
| host-make-test | host | PASS | 2 | vendor manifest via Makefile |
| host-provenance | provenance | PASS | 0 | historical trees verified |
| host-manifest-check | host | PASS | 0 | 44 suites, all QEMU scripts registered |
| host-coverage | coverage | PASS | 25 | reports written |
| meta-kernel-build | build | PASS | 5 | `build-x86/unix`, `unix.elf` |
| meta-image-build | build | PASS | 17 | 152,764,416-byte image |
| boot-test | boot | PASS | 21 | serial boot to shell markers |
| kernel-dbus | kernel | FAIL | 91 | intermittent timeout after `DBUS_OWNER_REG_OK`; retry PASS |
| kernel-dlopen | kernel | PASS | 90 | |
| kernel-elf32 | kernel | PASS | 91 | |
| kernel-glib-cairo | kernel | PASS | 94 | |
| kernel-gtk3 | kernel | PASS | 94 | |
| kernel-kcore | kernel | PASS | 76 | |
| kernel-libdbus | kernel | PASS | 94 | |
| kernel-mmap | kernel | PASS | 91 | |
| kernel-os-services | kernel | PASS | 91 | |
| kernel-panic | kernel | PASS | 31 | NMI panic path |
| kernel-poll | kernel | PASS | 90 | (previously reported hang did not reproduce) |
| kernel-ptinterp | kernel | PASS | 92 | |
| kernel-pty | kernel | PASS | 90 | |
| kernel-thread | kernel | PASS | 91 | |
| kernel-sysroot-posix | userland | PASS | 94 | |
| kernel-x11-fb | desktop | PASS | 94 | |
| networking-af-inet | networking | PASS | 93 | |
| networking-af-unix | networking | PASS | 90 | |
| memory-matrix | memory | PASS | 111 | 16M..4096M |
| process-model | process | PASS | 16 | 7 cases |
| filesystem-suite | filesystem | PASS | 51 | acceptance + fsck recovery |
| drivers-console | drivers | PASS | 12 | |
| drivers-disk | drivers | PASS | 12 | |
| drivers-fb | drivers | PASS | 19 | |
| drivers-kbd | drivers | PASS | 16 | |
| drivers-mouse | drivers | PASS | 35 | |
| drivers-pty | drivers | PASS | 11 | |
| drivers-rtc | drivers | PASS | 2 | |
| security-kernel-guard | security | PASS | 90 | |
| security-acceptance | security | PASS | 122 | |
| auth-acceptance | auth | PASS | 130 | |
| userland-qemu | userland | PASS | 47 | |
| sysv-track-tooling | sysv | PASS | 0 | scripts + evidence |
| sysv-unixware-media | sysv | PASS | 2 | local media present |
| sysv-svr4v21-media | sysv | PASS | 0 | local media present |
<!-- STATUS_MATRIX_END -->

## Test inventory

### Host CTest suite

`ctest --test-dir build --output-on-failure` runs the registered host tests:
vendor provenance/checksums, `elf2aout` and `v7fs_tool` host tools, System V
models (`svr4-elf/vm/ipc`), desktop registry, UDE host suite (`ude-*` and
`reunix-version`), `system-monitor` backends, V10 curses subset, ReUnix auth
(PBKDF2/shadow accounts), ReUnix allocator/memory discovery invariants, host
account/command scripts, `reunix-info`, and `docs-evidence-consistency`
(`tests/tools/test_doc_evidence.sh`), which fails when the README showcase,
the conformance scorecard, the e2e report or `CAPABILITY_EVIDENCE.md` drift from
the stored evidence they cite.

### QEMU suites (in `tests/suites.manifest`)

Each QEMU script injects its guest binary into the image, boots headless
(`-display none -serial stdio -monitor none`) and prints `PASS <name>` only
after its own assertions succeed; the manifest additionally checks that marker.
Key facets:

| Facet | Suites | Notes |
| --- | --- | --- |
| boot | `boot-test` | serial login/shell markers from `tests/boot/expected-markers.txt` |
| kernel | 17 suites in `tests/kernel/` | ELF32/a.out loading, dlopen/PT_INTERP, mmap, thread/futex, poll, PTYs, sockets, kernel-core guard, panic path, security guard, package/service tools, sysroot, X11 |
| networking | `networking-af-inet`, `networking-af-unix` | kernel AF_INET loopback and AF_UNIX sockets |
| memory | `memory-matrix` | boot at 16/32/128/512/1024/4096 MB, check detected/reserved/usable accounting |
| process | `process-model` | fork/wait, pipes, signals, exec, resources, table, stack |
| filesystem | `filesystem-suite` | scripted V7 filesystem acceptance with fsck recovery |
| drivers | 7 `drivers-*` suites | console, disk, framebuffer, keyboard, mouse, PTY, RTC |
| security | `security-kernel-guard`, `security-acceptance` | privilege, path traversal, device permissions, accounts |
| auth | `auth-acceptance` | getty/login/logout, shadow protection, permissions |
| userland | `userland-qemu`, `kernel-sysroot-posix`, `kernel-v10-userland` | shell, V7/V10 commands, libc, a.out/ELF32, dev tools |
| desktop | `kernel-x11-fb`, `kernel-x11-w2`, `kernel-w6-ude`, `w3-zlib`, `ude-snake`, plus environment-blocked `kernel-marco`, `w3-gio`, `w3-glib` | Xorg framebuffer + libX11, X11 wire/WM, UDE guest, optional marco/W3 suites |
| sysv | `sysv-track-tooling`, `sysv-scripts-parse`, plus environment-blocked `sysv-unixware-media`, `sysv-svr4v21-media`, `sysv-mate-session`, `sysv-mate-hybrid`, `sysv-marco-wm`, `sysv-dbus-session`, `sysv-glib-mainloop`, `sysv-mate-dbus-tli`, `sysv-gdbus-probe`; `sysv-e2e-att-tools`, `sysv-e2e-kde`, `sysv-e2e-xfce` run only in the guarded e2e job | script syntax/evidence, local media presence, real KDE 1.1.2 / Xfce 3.8 / AT&T tool / MATE / GLib / GDBus e2e runs |

The System V track (`tools/sysv/`) is isolated from the V7 image and pipeline;
its checks verify tooling syntax, stage-3 evidence, and out-of-tree media
presence, reporting `BLOCKED` when media is absent.

### System V desktop end-to-end suites

New in `tests/sysv/` (registered in `tests/suites.manifest`):

| Suite | Script | Checks | Evidence |
| --- | --- | --- | --- |
| `sysv-scripts-parse` | `tests/sysv/run-sysv-script-check.sh` | `bash -n` on every `tools/sysv/**/*.sh` and `tests/sysv/*.sh` | manifest log |
| `sysv-e2e-att-tools` | `tests/sysv/run-e2e-att-tools.sh` | boots a fresh copy, logs in over telnet, runs `ed`, `vi`/`ex`, `sed`, `awk`, `sh`, `tar`, `cpio`, `compress`/`uncompress` on real files | `docs/evidence/sysv-e2e/att-tools-e2e.txt` |
| `sysv-e2e-kde` | `tests/sysv/run-e2e-kde.sh` | boots a fresh copy of the Stage 4 KDE 1.1.2 image, builds the HYBRID C11 apps in-guest from `tools/sysv/hybrid/`, starts X :0 + `kwm`/`kpanel`/`kfm`/`krootwm`, asserts the processes, `reunix-ed` rewriting a file through `/usr/bin/ed`, `reunix-fm` mapping its real `ls -la` window, and non-blank/not-login screenshots | `docs/evidence/sysv-e2e/kde112-e2e.txt`, `docs/evidence/sysv-e2e/kde112-e2e-session.png` |
| `sysv-e2e-xfce` | `tests/sysv/run-e2e-xfce.sh` | boots a fresh copy of the Stage 6 Xfce 3.8.18 image, starts X :0 + `xfwm`/`xfce`/`xftree`/`xterm`, asserts the processes, `xfwm -version` 3.8.18, GTK/GLib 1.2.10, an X client shell command and non-blank/not-login screenshots | `docs/evidence/sysv-e2e/xfce38-e2e.txt`, `docs/evidence/sysv-e2e/xfce38-e2e-session.png` |

The QEMU suites copy the source image to a fresh working copy under
`~/.capy/work/sysv/e2e/` (never modifying the source images) and use private ports: KDE monitor 4485 /
telnet 25523, Xfce 4495 / 25533, AT&T tools 4505 / 25543 (override with the
`E2E_*_MON_PORT` and `E2E_*_TELNET_PORT` env vars; source images with
`REUNIX_SYSV_E2E_KDE_IMAGE`, `REUNIX_SYSV_E2E_XFCE_IMAGE`,
`REUNIX_SYSV_E2E_TOOLS_IMAGE`). They exit 2 (`BLOCKED`) when the out-of-tree
UnixWare image is absent, which is expected on machines without the media.
`sysv-e2e-kde` asks `tools/sysv/check-media.sh kde112` for its Stage 4 KDE
1.1.2 image first, so a machine without the image reports
`BLOCKED sysv-e2e-kde: missing <image>` rather than a manifest prerequisite
failure, and a machine with the image runs the full end-to-end suite. Each
session kills the stock `xdm`/X server and starts X :0 itself (twice, in case
`xdm` respawns), traps `HUP`, and keeps the telnet connection open until the
final screendump. Run one suite with `sh tests/run-tests.sh sysv-e2e-kde` or
directly with `bash tests/sysv/run-e2e-kde.sh`.

### Downloaded release-asset end-to-end verification

The three published release images are verified end-to-end on the downloaded
GitHub release assets, not local builds. Download from the tag, check
`SHA256SUMS`, then run the matching runner with the image path overridden:

```sh
gh release download v0.2.2-v10 -R haseeb-heaven/ReUnix --pattern '*.img' --pattern SHA256SUMS
shasum -a 256 -c SHA256SUMS
REUNIX_E2E_V10_IMAGE=/path/to/reunix-v10-0.2.2-x86.img bash tests/e2e/run-e2e-v10.sh

# System V images need the LEMU QEMU fork (REUNIX_E2E_LEMU_QEMU)
REUNIX_E2E_SVR4_DESKTOP_IMAGE=/path/to/reunix-sysv-desktop-1.0.img bash tests/e2e/run-e2e-sysv-desktop.sh
REUNIX_E2E_KDE112_IMAGE=/path/to/reunix-sysv-kde112.img bash tests/e2e/run-e2e-kde.sh
```

Each runner verifies the image SHA-256 against the published release digest
before booting (`REUNIX_E2E_REQUIRE_RELEASE_SHA=1` is the default). Results and
screenshots land in `docs/evidence/e2e/` and are summarised in
`docs/evidence/releases/YYYY-MM-DD.md`. The System V desktop and KDE runners
wait up to 240 s for the desktop because a loaded host slows the guest boot.

## Known failures and gaps

- `kernel-dbus` (`tests/kernel/run-qemu-dbus-test.sh`): intermittent timeout
  under host load after printing `DBUS_OWNER_REG_OK` (likely in the client
  poll/NameHasOwner loop). It was reported as `FAIL` in the clean full run and
  passed on a targeted retry. `kernel-poll` passed in this run; the earlier
  reported hang did not reproduce. Tracked as GitHub issue #88 with the log.
- Sysroot-dependent QEMU suites (`kernel-glib-cairo`, `kernel-gtk3`,
  `kernel-libdbus`, `kernel-x11-fb`) need the True Unix sysroot with the
  corresponding dependency libraries; when a package is missing the suite
  exits 2 and is reported `BLOCKED`.
- The desktop UDE guest path has host coverage but no separate QEMU acceptance
  script beyond `kernel-x11-fb` and the image boot test.
- `filesystem-suite` currently FAILs on develop at `rmdir refuses non-empty
  directory` because the guest reports `rmdir /tmp/fsp/dir1: error` instead of
  `not empty` (log: `docs/evidence/ci-verification/qemu-check/logs/filesystem-suite.log`).
  CI keeps this failure visible rather than weakening the test.
- `kernel-marco`, `w3-gio` and `w3-glib` report `BLOCKED` when their
  out-of-tree build products are absent. CI lists them explicitly as
  environment-blocked and never counts them as PASS; `w3-zlib` builds its
  pinned dependency and runs.
- `kernel-marco` is registered in `tests/environment-blocked.txt` with its
  reason: it requires an out-of-tree V7 dynamic marco build that this
  repository does not produce. The in-tree MATE marco is a static SVR4 binary
  (its `lcall $0x7,$0` syscall gate is absent from the V7 kernel) and exceeds
  the V7 filesystem double-indirect file size limit. The gate reports it as
  `ENVIRONMENT_BLOCKED` rather than counting it as PASS; V7 window-manager
  coverage stays with the S4 suites.
- `sysv-unixware-media`, `sysv-svr4v21-media`, `sysv-mate-session`, `sysv-mate-hybrid`,
  `sysv-marco-wm`, `sysv-dbus-session`, `sysv-glib-mainloop`,
  `sysv-mate-dbus-tli` and `sysv-gdbus-probe` depend on out-of-tree licensed
  UnixWare 1.0 / SVR4.0 v2.1 media. The hosted System V job lists them as
  environment-blocked; on a machine with the media present the runner executes
  them and a `FAIL` still fails the gate.
- `tests/common/test_utrash.c` remains unwired (stale `ude/` headers); it is
  reported as `NOT_RUN`/excluded, not counted as a pass.
- Host coverage is not 100%; the uncovered-function list in
  `tests/reports/coverage-<sha>.txt` is the backlog, and kernel-only code is
  intentionally outside host coverage.

## CI verification (`.github/workflows/ci.yml`, issue #571)

CI tests the checked-out commit (never stale release assets) and runs on every
pull request, push to `master`/`develop`, a daily schedule and manual dispatch.
Separate jobs and uploaded artifacts make failures diagnosable:

| Job | What it runs | Artifact |
| --- | --- | --- |
| `host` | `host` tier: configure, build, CTest, `make test`, provenance and manifest checks; `sh tests/check-manifest.sh`; input manifest check | `ci-host-reports` (reports, logs, commit SHA) |
| `inputs` | Pinned input manifest validation, download/stage of permitted V7/x86 inputs and SHA-256 verification | `ci-inputs-report` |
| `kernel-image-iso-build` | Host tools, 32-bit plain C kernel, image and ISO plus artifact hashes | `ci-build-report` |
| `reproducible-build` | `sh tools/verify-clean-clone-build.sh`: two clean clones, host tests, full image/ISO build, QEMU boot, hash comparison | `ci-reproducibility-evidence` |
| `qemu-boot-kernel` | `boot-test` and the `kernel` facet in QEMU | `ci-qemu-boot-kernel-reports` |
| `qemu-userland-conformance` | `userland` facet and `tools/verify-conformance.sh` (POSIX/SUS probes, regression gate against committed baseline) | `ci-qemu-userland-conformance-reports` |
| `qemu-filesystem-memory-process` | `filesystem`, `memory`, `process` facets | `ci-qemu-fs-memory-process-reports` |
| `qemu-network-drivers-security` | `networking`, `drivers`, `security`, `auth` facets | `ci-qemu-network-drivers-security-reports` |
| `qemu-desktop` | `desktop` facet (`kernel-x11-fb`, `kernel-x11-w2`, `kernel-w6-ude`, `ude-snake`) | `ci-qemu-desktop-reports` |
| `sysv-static` | System V tooling syntax/evidence checks; media-dependent suites explicitly reported `ENVIRONMENT_BLOCKED` | `ci-sysv-static-reports` |
| `sysv-e2e-media` | Real UnixWare licensed-media end-to-end suites, only when `REUNIX_SYSV_MEDIA=1` and a self-hosted runner (`REUNIX_SYSV_RUNNER`) with local media is configured; skipped on hosted runners | `ci-sysv-e2e-reports` |

`tools/verify-ci-suites.sh` wraps the manifest runner and fails closed unless
every selected required suite is `PASS`. `SKIP`, `UNSUPPORTED`, `BLOCKED` and
missing results fail the gate. Only suites named with
`--environment-blocked` may report `ENVIRONMENT_BLOCKED`; they are shown
explicitly in the report and are never counted as `PASS`. `kernel-marco` and
the W3 GLib suites need separate out-of-tree build products and are
listed as environment-blocked in the desktop job; `w3-zlib` builds its pinned
dependency and runs. System V licensed-media suites (`sysv-unixware-media`,
`sysv-svr4v21-media`, `sysv-mate-session`, `sysv-mate-hybrid`, `sysv-marco-wm`,
`sysv-dbus-session`, `sysv-glib-mainloop`, `sysv-mate-dbus-tli`,
`sysv-gdbus-probe`) are
environment-blocked on hosted runners; the static System V checks still run,
and a machine with the media executes them, with a non-PASS result failing the
gate.

`tools/verify-conformance.sh` runs the conformance probe suite in QEMU and
fails on any regression versus `docs/evidence/posix-conformance/results.json`.
It prints the real PASS/FAIL/UNSUPPORTED/NOT_RUN counts; the committed baseline
currently has 117 PASS and 11 FAIL, and the gate never reports those 11 as
passing.

For a full local run with QEMU and pinned inputs:

```sh
sh tools/fetch-reunix-inputs.sh --scope image
sh tools/verify-inputs.sh --scope image
sh tools/verify-all.sh
```

`tools/verify-all.sh` no longer searches `$HOME/Documents/...`; it uses
`REUNIX_MATERIALS`, defaulting to `./reunix-materials`, and directs the user to
`tools/fetch-reunix-inputs.sh` if the pinned inputs are missing. A
coverage-only run can still use `sh tests/coverage.sh`.

## Mandatory report header

Every recorded test run (baseline, CI log, PR evidence) must start with this
header. `tools/verify-all.sh` emits it as `header.txt`/`summary.md`.

```text
commit sha:      <full 40-char git sha>
branch:          <branch name>
toolchain:       <compiler + version; cmake + version; linker>
target arch:     <host arch> / <guest target arch>
qemu version:    <qemu-system-i386 --version, or "not installed">
qemu config:     <exact QEMU command line, or "n/a">
test command:    <exact command(s) run>
exit code:       <exit code of each command>
output:          <path to raw log or inline result>
artifact sha256: <sha256 of disk image/artifact, or "n/a">
```
