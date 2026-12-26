# ReUnix decisive end-to-end demo — recorded results

Committed evidence for `tests/demo/run-decisive-demo.sh`, run end to end
against the released **ReUnix Original** image `v0.2.0-v10`
(`reunix-v10-0.2.0-x86.img`, SHA-256
`c183b75714006fad68eb77ec2e3dbe265f29b8ddad81432bc360aa05642d037f`).

- Host: macOS arm64 (Apple Silicon), QEMU 11.2.0, `qemu-system-i386`.
- Command: `tests/demo/run-decisive-demo.sh --image ~/.capy/work/reun-62/reunix-v10.img --soak-seconds 600`
- Run date (UTC): 2026-12-26, from `run-meta.txt` (final refreshed run at 23:19Z).
- Matrix: **PASS 51 · FAIL 0 · UNSUPPORTED 1** (see `results.txt` and
  `demo-serial.log` for the raw guest serial output; `clean-boot-serial.log`,
  `host-tcp-server.log`, `host-udp-server.log`, `host-tcp-client.log`, and
  `soak-samples.tsv` hold the supporting raw logs).

The clean-boot step boots an untouched copy of the released image. The
remaining steps boot a fresh copy with only a serial-runner `/.profile` and
the guest sources from `tests/demo/guest/` injected through `build/v7fs_tool`
(the same mechanism as `tools/test-boot.sh` and `tests/conformance`); no
released binary, kernel, or configuration file is changed.

## 1. Clean boot

| Check | Result |
|---|---|
| `clean.boot` | PASS — `REUNIX_RTC_OK`, `REUNIX_ROOTFS_OK`, `REUNIX_INIT_OK`, `REUNIX_FB_OK`; boot-to-ready 1494 ms in the committed run (repeated runs of the same runner measured 1494–5325 ms depending on host load); VM still alive after readiness |

## 2. Filesystem

| Check | Result |
|---|---|
| `fs.mkdir`, `fs.mkdir_tree` | PASS — `/tmp/demo/a/b` created |
| `fs.write`, `fs.copy_readback`, `fs.delete` | PASS — two-line file written, read back equal with `cmp`, removed |
| `fs.stat_size` | PASS — `size=51` bytes on `/tmp/demo/a/b/hello.txt` |
| `fs.stat_mode` | PASS — `chmod 640` observed as mode `640` |
| `fs.checksum` | PASS — 4096-byte pattern file (`i % 251`), guest FNV-1a `893128677` == host C11 expected `893128677` |
| `fs.df` | PASS — `df` reports `/dev/hd0a` (root) and `/dev/hd0e` (`/usr`) |
| `fs.mount` | PASS — `/etc/mount` reports `hd0e on /usr` |

## 3. Processes

| Check | Result |
|---|---|
| `proc.start_bg`, `proc.kill_bg` | PASS — background `sleep 120 &` with pid 47 appears in `ps`, `kill` returns 0 |
| `proc.exit_status` | PASS — fork child exit code 42 observed by `wait` |
| `proc.setpgid` | PASS — `setpgid(0, pid)` via ReUnix syscall 65 puts the process in its own group (`pgrp=57`); raw stub in `tests/demo/guest/pgrp.s` because the authentic V7 libc has no stub |
| `proc.signal_kill` | PASS — SIGTERM (15) terminates the child; wait status signal 15 |

## 4. Networking

| Check | Result |
|---|---|
| `net.ifconfig` | PASS — `ne0` is UP: QEMU `ne2k_isa` (NE2000 ISA, iobase 0x300, IRQ 9), inet 10.0.2.15/24, gateway 10.0.2.2 |
| `net.ifconfig_set` | PASS — `ifconfig 10.0.2.15 255.255.255.0 10.0.2.2` |
| `net.ping` | PASS — ICMP echo to the QEMU slirp gateway 10.0.2.2 received 2/2 replies in this run (the old note that slirp does not answer does not apply to QEMU 11.2.0 here) |
| `net.tcp_guest_to_host` | PASS — guest `nettest tcpclient 10.0.2.2:24620` exchanged PING/PONG with `host_endpoint` |
| `net.udp_guest_to_host` | PASS — guest `nettest udpclient 10.0.2.2:24621` exchanged PING/PONG |
| `net.tcp_host_to_guest` | PASS — host client → `127.0.0.1:24622` (QEMU `hostfwd`) → guest `nettest tcpserver` exchanged PING/PONG |

ARP, routing and `netstat` output were also captured in `demo-serial.log`
(`REUNIX_ARP_OK`, `REUNIX_ROUTE_OK`, `REUNIX_NETSTAT_OK`).

## 5. Compile and run an app

| Check | Result |
|---|---|
| `compile.probe_cc` | PASS — in-guest `/bin/cc` compiled `v7_probe.c` + `pgrp.s` |
| `compile.app_cc` | PASS — in-guest `/bin/cc` compiled `tests/demo/guest/demo_app.c` to `/tmp/demo_app` |
| `run.app_output` | PASS — `DEMO_APP result=871683`, exit 0 |
| `run.app_exit_code` | PASS — failure mode returned exit code 7 |
| `compile.c11_mode` | **UNSUPPORTED** — the on-image compiler is the authentic V7 `/bin/cc` (pre-ANSI C dialect); no `gcc`/`clang` exists on the image, and `/bin/cc` rejects C11-only syntax (`for (int i = ...)` → `type_identifier not expected`). The demo application uses the C89/K&R subset accepted by that compiler; strict C11 compilation inside the guest is therefore not supported by this image. |

## 6. Permissions

| Check | Result |
|---|---|
| `perm.root_identity` | PASS — root uid=0, can read `/etc/shadow` |
| `perm.shadow_mode`, `perm.root_dir_mode`, `perm.user_dir_owner`, `perm.root_only_file` | PASS — `/etc/shadow` 0600 root, `/root` 0700 root, `/home/reunix` 0700 reunix(1000), `/tmp/root_only.txt` 0600 root |
| `perm.own_write`, `perm.chmod_own` | PASS — `reunix` (uid 1000) writes and chmods its own file |
| `perm.read_root_only_file`, `perm.read_shadow`, `perm.read_root_dir`, `perm.write_root_only_file`, `perm.chmod_root_file`, `perm.chown_root_file` | PASS — all denied (non-zero status) as `reunix` |
| `perm.passwd_setuid`, `perm.setuid_binary` | PASS — `/bin/passwd` and the demo `/setuid_probe` are mode 4755 root |
| `perm.setuid_chmod` | PASS — the guest probe applied mode 4755 to `/setuid_probe` |
| `perm.setuid_effective`, `perm.setuid_probe` | PASS — running `/setuid_probe uid` as uid 1000 reads root-only `/etc/shadow` (`uid=1000 gid=1000 shadow_read=1`), proving setuid-root elevation works |

## 7. Sustained stability (10-minute soak)

| Check | Result |
|---|---|
| `soak.completed` | PASS — 10/10 samples over 600 s |
| `soak.no_crash` | PASS — no panic/trap in serial or QEMU logs; VM alive at end |
| `soak.memory_trend` | PASS — free memory 125708 KiB → 125708 KiB (delta 0), minimum 125708 KiB |
| `soak.process_trend` | PASS — process count 7 → 7 across all samples |
| `soak.desktop_app` | PASS — `/usr/bin/ude` observed in `ps` in all 10 samples |
| `soak.compile_loop` | PASS — 20 in-guest `/bin/cc` compiles, 0 failures |

Load during the soak: in-guest `cc` compiling `demo_app.c` every 30 s, a
background shell loop, and the UDE desktop process; `vmstat` and `ps` sampled
every 60 s (`soak-samples.tsv`).

## Notes / limitations observed

- The on-image compiler is V7 `cc`, not a C11 compiler; strictly C11 syntax
  is UNSUPPORTED inside the guest (recorded above). The demo application is
  written so it also compiles as valid C11 on a modern host compiler.
- Process-group syscalls (64/65) exist in the ReUnix IA-32 kernel but the
  authentic V7 C library has no stubs; the probe links a tiny assembly stub
  (`tests/demo/guest/pgrp.s`) to exercise them.
- ICMP ping to the QEMU slirp gateway worked in this QEMU 11.2.0 run.
- Everything above was executed inside the real QEMU guest; no values in this
  report are estimated.
