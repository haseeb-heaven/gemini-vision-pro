# ReUnix performance and reliability baselines

- **Image:** ReUnix Original `v0.2.0-v10` (Research Unix V7 / V10 track, IA-32)
- **Baseline image SHA-256:** `41bdcc8e606354476fed79c784ad8f67bc5bc5a0df78ee310de723106b082b2d`
  (built from `develop` at `53fc890` with the two-line build fix and the
  `REUNIX_ACTION` trace marker noted below)
- **Date:** 2026-12-26 (Asia/Kolkata)
- **Host:** macOS arm64 (Haseeb's MacBook Pro), QEMU 11.2.0 (`qemu-system-i386`)
- **Method / reproduction:** `sh tests/perf/run-perf-baseline.sh` runs everything
  below and writes the raw logs to `docs/evidence/perf/` (`metrics.json` is the
  machine-readable copy). The driver is `tests/perf/perf_driver.py`.

## Guest configuration (used for every number below)

```text
qemu-system-i386 -M pc -m 32M -rtc base=utc \
  -drive file=<copy of release image>,format=raw,media=disk \
  -vga std -display none -serial stdio -monitor none -nic none \
  -qmp unix:<private workdir>/qmp.sock,server,nowait
```

- 32 MiB guest RAM, 31,684 KiB usable to the kernel (`mem = 31684 KiB`), 1280x720x32 framebuffer.
- The image copy boots with a serial profile that runs the same account setup and
  `/etc/update` + `sync` as the release `/.profile`, then starts `/usr/bin/ude`
  with its markers on `/dev/sr0` and a root shell on the serial line.
- Keyboard input and screenshots use a private QMP unix socket in a scratch
  directory; no TCP ports are opened.
- Host load during the baseline was 7.3–10.5 (8-core machine shared with other
  agents' QEMU VMs). One of the three baseline boots hit a transient host stall;
  the median and the full range are reported. Paired before/after improvement
  runs were taken back-to-back under the same load.

## Baseline results

| Area | Metric | Measured value | Evidence |
|---|---|---:|---|
| Cold boot | QEMU launch → kernel `REUNIX_INIT_OK` | 179 ms median (161–1433 ms) | `boot-run{1,2,3}-serial.log` |
| Cold boot | Profile setup (mount, accounts, `/etc/update`, `sync`) | 485 ms median (410–1715 ms) | `boot-run{1,2,3}-serial.log` |
| Cold boot | UDE spawn → `REUNIX_UDE_READY` (login screen) | 1517 ms median (1169–4314 ms) | `boot-run{1,2,3}-serial.log` |
| Cold boot | QEMU launch → UDE login screen ready | **2418 ms median** (1925–8485 ms, n=3) | `boot-run{1,2,3}-serial.log` |
| Login | Injected `root`/password submit → `REUNIX_SESSION_LOGIN` | **199 ms median** (126–309 ms, n=3) | `boot-run{1,2,3}-serial.log` |
| Login | First keystroke → session ready (includes typing both fields) | 415 ms median (323–537 ms, n=3) | `boot-run{1,2,3}-serial.log` |
| Desktop | Idle memory after login (no apps opened by the harness) | 4180 KiB allocated, 27504 KiB free of 31684 KiB usable (13.2%) | `boot-run{1,2,3}-serial.log` |
| Desktop | Idle CPU (8 s window, `vmstat` tick deltas) | **88.3% idle / 11.7% busy** median (busy 6.8–14.1%) | `boot-run{1,2,3}-serial.log` |
| Apps | Shortcut → UDE `REUNIX_ACTION` completion marker | Terminal 61 ms · Files 79 ms · Editor 176 ms · Settings 24 ms · Snake 25 ms (action handler <1 ms) | `session-serial.log` |
| Files | Create 300 empty files in `/tmp/perf300` via guest shell | 1093 ms (3.6 ms/file) | `session-serial.log` |
| Files | List 300 files (`ls` through the shell) | 151 ms, 300 entries returned | `session-serial.log` |
| Files | Remove 300 files (`300 × /bin/rm -f`) | 2597 ms (8.7 ms/file) | `session-serial.log` |
| Windows | Overview toggle input → `REUNIX_ACTION` marker | **24.0 ms median** (5 samples: 24.4, 24.0, 23.7, 145.4, 23.6) | `session-serial.log` |
| Windows | Input → screendump frame change (coarse QMP capture, includes dump time) | 201 ms (confirmation only) | `session-serial.log` |
| Stability | 5 minute soak: 196 Overview-toggle/pointer cycles, 11 `vmstat` samples | 0 crashes; desktop responsive after soak (23.5 ms toggle) | `session-serial.log` |
| Memory leak | 300 s soak: allocated KiB from first to last sample | **0 KiB delta** (4220 → 4220 KiB; free 27464 → 27464 KiB) | `session-serial.log` |
| Process leak | 300 s soak: kernel process table count | **0 processes delta** (8 → 8 total, 1 runnable) | `session-serial.log` |
| Services | Killed daemon → `usvc` restart marker on a `restart=always` service | 60.4 ms (kill command → `USVC_RESTART runner attempt=1`) | `service-recovery-serial.log` |
| Services | Repeatedly failing daemon (`max=2`, `delay=100`) | 2 restarts then `USVC_GAVE_UP … restarts=2 last_status=7`; state `USVC_FAILED flaky status=7 restarts=2` | `service-recovery-serial.log` |

### Method notes

- **Cold boot/login** are host-timestamped serial markers relative to QEMU
  launch (`time.monotonic()` when each serial line arrives). Kernel timestamps
  from boot through `REUNIX_INIT_OK` are the kernel's own serial mirror.
- **Idle memory/CPU** come from two `/usr/bin/vmstat` calls 8 s apart after
  login with no desktop interaction. CPU percentages are computed from the
  kernel's cumulative `user`/`sys`/`idle` tick deltas (60 Hz V7 clock).
- **Application launch** uses the global keyboard shortcut (Ctrl+Alt+T/F/E/S/G)
  to the UDE `REUNIX_ACTION action=<id> ok=<0|1> ms=<handler ms>` trace line
  emitted when the action handler finishes. The handler time itself was <1 ms;
  the reported number includes QMP key injection, guest scheduling and the
  serial line. The marker is the only code change for observability.
- **Window responsiveness** is the same input→marker measure for the Overview
  action (Ctrl+Alt+O); one QMP screendump sequence additionally confirmed that
  the frame visibly changes (the capture round-trip dominates that number).
- **File operations** run in the serial shell on `/tmp/perf300`; `/perf_mk300`
  and `/perf_rm300` are generated scripts of 300 individual create/remove lines
  so the measurement is not skewed by shell arithmetic.
- **Soak** ran for 300.6 s: every ~1.5 s the harness toggled Overview, moved
  the pointer, and confirmed the QEMU process was alive; every 30 s it sampled
  `vmstat` and checked the count of 300 files.
- **Service recovery** runs in a second boot with a shell profile and an
  `/etc/usvc.conf` defining `runner` (`restart=always`, `delay=100`) and
  `flaky` (`max=2`, `delay=100`, exits with status 7). `runner` is killed from
  the shell while `usvc supervise` polls; `flaky` is supervised until give-up.

## Measured improvement: single-frame UDE boot splash

The baseline UDE startup (`ude_spawn → REUNIX_UDE_READY`) took 1.17–1.52 s and
the boot splash was still drawing **five full-screen gradient frames plus five
full 1280x720 framebuffer blits** (`step = 0..4` in `os/user/ude_main.c`) with
zero delay between them, so the intermediate frames were never visible.
`run_boot_splash` now renders the final splash once, followed by the same
recovery-key check.

Paired back-to-back A/B (alternating before/after images on the same host
load; full logs in `docs/evidence/perf/splash-ab/`, `splash-ab.json`):

| Metric | Before (5 splash frames) | After (1 splash frame) | Difference |
|---|---:|---:|---:|
| UDE spawn → `REUNIX_UDE_READY` (median of 4 paired boots) | 1181.4 ms | **1128.2 ms** | −53.2 ms (−4.5%) |
| QEMU launch → `REUNIX_UDE_READY` (median of 4 paired boots) | 2181.1 ms | **1942.3 ms** | −238.8 ms (−11.0%) |
| SHA-256 of image | `41bdcc8e…` | `3484da6a2c4b74611dbcbe1a157b2fc85dce04a2147c0eac0b179b1b069ccbfb` | — |

The change is visual-equivalence only (the boot splash still shows the same
final frame and "Press any key for recovery shell…" prompt).

## Branch and build notes

The baseline image was built from `develop` at `53fc890`, which still carried a
duplicate `V7_SYSCALL v7_sync, 36` stub (left by an earlier V10 userland merge)
that broke `tools/build-ude.sh`; the stub was fixed locally for the evidence
build and later removed upstream by the W6 merge. This PR is rebased on
`develop` `2b8f7fd` (W6 GUI app suite included) and its rebuilt image
(`tools/build-reunix-image.sh`) passes `tools/test-boot.sh --no-build` and the
44 host CTest tests. The numbers above remain the recorded measurements from
the `53fc890`-based image hash listed at the top.

## Raw evidence layout

```text
docs/evidence/perf/
  metrics.json                    machine-readable baseline numbers + QEMU flags
  host-load-before.txt/.after     uptime/load around the baseline run
  boot-run1..3-serial.log         timestamped cold boot + login + idle samples
  session-serial.log              timestamped file ops, app launches, 300 s soak
  service-recovery-serial.log     timestamped usvc restart/give-up run
  splash-ab/
    before-run1..4-serial.log     paired A/B before images
    after-run1..4-serial.log      paired A/B after images
    splash-ab.json                paired A/B summary
```
