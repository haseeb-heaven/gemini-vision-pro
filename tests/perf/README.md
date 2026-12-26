# ReUnix performance and reliability baselines

`run-perf-baseline.sh` measures the ReUnix Original image (`v0.2.0-v10`, V7/V10
track) in QEMU and writes the raw serial logs and `metrics.json` to
`docs/evidence/perf/`.

```sh
sh tests/perf/run-perf-baseline.sh
```

The driver (`perf_driver.py`) copies the release image, installs a serial
profile that starts `/usr/bin/ude` and a root shell on `/dev/sr0`, boots
`qemu-system-i386 -M pc -m 32M -rtc base=utc -vga std -display none
-serial stdio -monitor none -nic none`, and timestamps every serial line from
QEMU launch. Keyboard input and screendumps go over a private QMP unix socket
inside the scratch directory; no TCP ports are used.

Measured items:

- cold boot: QEMU launch to kernel markers (`REUNIX_INIT_OK`), profile setup,
  UDE spawn and `REUNIX_UDE_READY` (login screen)
- login: injected `root` / password keystrokes to `REUNIX_SESSION_LOGIN`
- idle memory and CPU: two `/usr/bin/vmstat` samples 8 s apart after login
- application launch: global shortcut to the UDE `REUNIX_ACTION` trace marker
  for Terminal, Files, Editor, Settings and Snake
- file operations: create 300 files, list them and remove them through the
  guest shell (`/tmp/perf300`)
- window responsiveness: Overview shortcut to `REUNIX_ACTION`, plus one
  end-to-end screendump change confirmation
- long-running session: 5 minute soak toggling Overview and moving the pointer
  while sampling `vmstat` every 30 s (memory, process count, liveness)
- failed service recovery: `/usr/bin/usvc` restart of a killed daemon and
  restart exhaustion (give-up) of a repeatedly failing daemon

Each run prints the exact QEMU command line and the guest RAM size into
`metrics.json` and the serial logs contain every marker used above.
