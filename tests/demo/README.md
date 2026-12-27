# ReUnix decisive end-to-end demo

`run-decisive-demo.sh` boots the released **ReUnix Original** image
(`v0.2.0-v10`, `reunix-v10-0.2.0-x86.img`) in QEMU and drives one reproducible
demo through the real guest:

1. **Clean boot** — untouched fresh copy, serial boot log, boot-to-ready time
   (first `REUNIX_FB_OK` after kernel init).
2. **Filesystem** — mkdir tree, write/append/read/copy/delete, `stat` sizes and
   modes, 4096-byte pattern fill + FNV-1a checksum (matched against a host C11
   helper), `df` and `/etc/mount`.
3. **Processes** — background jobs with `$!` and `kill`, `ps` listings, fork
   exit status 42 via `wait`, `setpgid` process group via ReUnix syscall 65
   (raw stub in `guest/pgrp.s`, because the authentic V7 libc predates it),
   signal delivery (SIGTERM=15).
4. **Networking** — QEMU `ne2k_isa` (NE2000 ISA, `0x300`/IRQ 9) under QEMU
   user-net: `ifconfig`, ICMP `ping` to 10.0.2.2, TCP and UDP guest → host
   (`tests/networking/host_endpoint.c`), and TCP host → guest via
   `hostfwd`.
5. **Compile and run an app** — `/bin/cc` inside the guest builds
   `guest/demo_app.c`, runs it, checks its output and exit codes 0 and 7.
   A strict C11 syntax probe is run to record that the on-image V7 `cc`
   rejects C11-only constructs (UNSUPPORTED line, no gcc/clang on the image).
6. **Permissions** — root-owned files/dirs, `su reunix` (uid 1000) denial
   checks for root-only files, `/etc/shadow`, `/root`, chmod/chown refusals,
   owner chmod success, and a real setuid-root probe executing as uid 1000 and
   reading `/etc/shadow`.
7. **Sustained stability** — a 10-minute soak (configurable) with a loop
   compiling `demo_app.c` every 30 s, a background shell loop, and the UDE
   desktop process (`/usr/bin/ude`) running; `vmstat` and `ps` sampled every
   60 s.

Every check emits one machine-checkable line:

```text
PASS <id> <detail>
FAIL <id> <detail>
UNSUPPORTED <id> <detail>
```

Guest raw results (`DEMO_RESULT ...`), serial logs and host endpoint logs are
written to `docs/evidence/decisive-demo/`.

## Usage

```sh
# default: downloads v0.2.0-v10 into ~/.capy/work/reun-62 if absent, 600 s soak
tests/demo/run-decisive-demo.sh

# explicit image / shorter soak / custom evidence directory
tests/demo/run-decisive-demo.sh --image ~/.capy/work/reun-62/reunix-v10.img \
    --soak-seconds 60 --evidence-dir /tmp/demo-evidence
```

Requires `qemu-system-i386` (QEMU 11.2.0 used for the committed evidence),
a host C compiler (`cc`), and the repo host tool `build/v7fs_tool` (built
automatically with CMake if missing). Ports `24620` (TCP), `24621` (UDP) and
`24622` (inbound hostfwd) are used; override with `DEMO_TCP_PORT`,
`DEMO_UDP_PORT`, `DEMO_IN_PORT`.

The released image is never modified in place: the clean-boot step uses an
untouched copy, and the remaining steps boot a fresh copy with only a serial
runner `/.profile` and the guest sources in `guest/` injected (same method as
`tools/test-boot.sh` and `tests/conformance`).

See `docs/evidence/decisive-demo/REPORT.md` for the recorded results.
