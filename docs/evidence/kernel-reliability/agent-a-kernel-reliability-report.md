# Agent A kernel reliability report (completion campaign)

Target: ReUnix 32-bit x86 (IA-32) V7/V10 track, plain C.

This report covers the follow-up kernel, memory and filesystem reliability
campaign on branch `feature/agent-a-kernel-reliability` based on `develop`
commit `67217fb9`.

## Environment and artifacts

- Image: `build-x86/reunix-v10-0.2.2-x86.img`, SHA-256
  `0e3c70b2679b6e3b6fd035d8cdf2cd19cac86dacf77cb11a5b7d0d0b3e092fd9`.
- Kernel `/unix` (`build-x86/unix`), SHA-256
  `4598075a9741267a96b542a93f86dfafe34c42ccdb79afdf9340c6cf0f16a500`.
- QEMU: `qemu-system-i386 -M pc -m 64M -rtc base=utc -drive
  file=<image copy>,format=raw,media=disk -nic none -vga std -display none
  -serial file:<log> -monitor none`.
- Host: macOS arm64 build host, Apple clang; guest code is 32-bit i386.
- Host build and tests: `cmake -S . -B build && cmake --build build` and
  `ctest --test-dir build --output-on-failure` -> 49/49 passed.

## Defects found and fixed

### A1 — Directory entry pointing at a free inode resolved as a valid file

- Where: `os/kernel/sys/nami.c`, `os/kernel/sys/sys4.c`.
- Impact: a corrupt directory entry whose `d_ino` is inside the i-list but
  whose inode has `di_mode == 0` was accepted by `iget()` and returned as a
  zero-mode inode. `stat()` succeeded on it and `unlink()` could decrement its
  link count, reach the free-inode path and corrupt inode reuse.
- Fix: `namei()` now rejects a resolved inode with mode 0 as `ENOENT`;
  `unlink()` rejects a target inode with mode 0 as `ENOENT` before touching
  its link count.
- Regression test: `corrupt` mode - `stat`, `open` and `unlink` of
  `/tmp/cfree` (entry injected with `v7fs_corrupt_tool freeino`) all fail
  cleanly.

### A2 — Torn directory inode size accepted by lookup and unlink

- Where: `os/kernel/sys/nami.c`, `os/kernel/sys/sys4.c`,
  `src/tools/v7fs_tool.c`.
- Impact: a directory whose `di_size` was not a multiple of
  `sizeof(struct direct)` or was negative was used directly as the loop bound
  in directory search, `reunix_dir_nonempty()` and related helpers, allowing
  partial entries or attacker-controlled loop limits.
- Fix: path resolution validates directory inode sizes before searching or
  returning the directory, returning `EIO` for a torn size; directory unlink
  applies the same check before scanning the directory. `v7fs_tool check` now
  reports `directory <ino> has invalid size`.
- Regression test: `corrupt` mode - `stat("/tmp/csize")` and
  `open("/tmp/csize/inside")` are rejected after the directory size is set to
  17 bytes; host ASan/UBSan `check` and `ls` runs cover the same corruption.

### A3 — Superblock `s_fsize` larger than the device

- Where: `os/kernel/sys/sys3.c`.
- Impact: `smount()` accepted a superblock whose `s_fsize` exceeded the
  underlying hard-disk partition. `badblock()` then considered out-of-device
  blocks valid until the driver rejected individual I/O requests.
- Fix: before mounting a hard-disk filesystem, `smount()` reads the unit's MBR
  partition table and rejects the superblock with `EINVAL` when `s_fsize`
  exceeds the partition size. Truncated-image I/O errors are still surfaced
  per read as before.
- Regression test: `corrupt` mode - `/usr` superblock injected with
  `v7fs_corrupt_tool badsb e huge` fails to mount, the kernel logs
  `bad super block size on dev 0/60`, and the root filesystem stays usable;
  `v7fs_tool check` also rejects the corrupted `/usr` superblock.

### A4 — Missing syscall argument bounds on `lseek` and `kill`

- Where: `os/kernel/sys/sys2.c`, `os/kernel/sys/sys4.c`.
- Impact: `lseek()` silently treated any out-of-range `whence` as `SEEK_SET`,
  and `kill()` reported success for signal numbers that `psignal()` silently
  discarded.
- Fix: `lseek()` returns `EINVAL` for `whence` outside 0..2; `kill()` returns
  `EINVAL` for `signo` outside 0..`NSIG-1`.
- Regression test: `syscalls` mode (`lseek bad whence`, `lseek negative
  whence`, `kill invalid signal`, `kill negative signal`).

### A5 — Syscall fuzz test masked failures and probed assigned calls

- Where: `tests/kernel/reliability_probe.c`.
- Impact: the "invalid syscall numbers" loop scanned 75..127 even though
  syscalls 75..77 are assigned (`sys_rtcall`, `setgroups`, `getgroups`), so
  syscall 77 legitimately returned 0 and printed `FAIL`. The function never
  incremented `failures`, so the suite still reported OK while containing a
  FAIL line.
- Fix: the loop now scans the unassigned range 78..127 and records a failure
  when any call does not return an error.

### A6 — Longer soak and concurrent worker coverage

- Where: `tests/kernel/reliability_probe.c`,
  `tests/kernel/run-qemu-reliability-test.sh`.
- Added a `soak` mode: 300 create/write/read/unlink cycles, 150
  fork/exit/wait cycles, 80 mmap/munmap cycles, and six concurrent filesystem
  workers at 50 cycles each. `corrupt` and `soak` are now part of the default
  QEMU reliability run.
- Added process lifecycle probes for `kill(pid, 0)` on self and `ESRCH` for a
  missing pid.

## Test results

- QEMU reliability suite (`syscalls process memory filesys corrupt soak`):
  **91 PASS, 0 FAIL**, summary in
  [logs/agent-a-qemu-summary.txt](logs/agent-a-qemu-summary.txt); per-mode
  serial logs in [logs/agent-a-qemu-*.txt](logs/).
  - `syscalls`: invalid pointers, descriptors, descriptor exhaustion,
    mmap/munmap/mprotect bounds, negative read offsets, bad `lseek`/`kill`
    arguments and unassigned syscalls 78..127.
  - `process`: 80-child reap loop, signal-0 lifecycle probes, multi-zombie
    reaping, process-table exhaustion (`RELIABILITY_SPAWNED=147`, `EAGAIN`),
    kill/reap recovery.
  - `memory`: mmap/munmap cycles, slot limit, exhaustion -> `ENOMEM`,
    recovery, `mprotect` fault, fork isolation, break cycles.
  - `filesys`: 120-cycle loop, 4 concurrent workers, inode exhaustion
    (`RELIABILITY_INODES_CREATED=1748`, `ENOSPC`), disk-full handling
    (`RELIABILITY_FILL_WRITTEN=2228224`, `ENOSPC`).
  - `corrupt`: out-of-range inode, zeroed dir block, free-inode entry, torn
    directory size, oversized `/usr` superblock and recovery checks.
  - `soak`: 300-cycle filesystem loop, 150 fork/exit cycles, 80 mmap cycles,
    6 x 50 concurrent filesystem cycles.
  - `v7fs_tool check` reports `errors=0` on both partitions after every
    non-corrupt mode.
- Host reliability tests: **26 PASS, 0 FAIL**
  ([logs/agent-a-host-reliability.txt](logs/agent-a-host-reliability.txt)),
  including disk-full consistency and ASan/UBSan checks for the new
  directory-size, free-inode and oversized-superblock corruptions.
- `tests/process/run-qemu-process-stress-tests.sh`: **PASS process-stress**.
- `tests/filesystem/run-qemu-fs-tests.sh`: **FS TESTS PASSED** (all sessions,
  including truncated-image `EIO`, in
  [logs/agent-a-fs-suite.txt](logs/agent-a-fs-suite.txt)).
- `sh tools/verify-provenance.sh`: **Provenance OK** (1265 historical files).
- `ctest --test-dir build --output-on-failure`: **49/49 passed**.

## Still open

- One transient `v7fs_tool check` block-accounting mismatch (two blocks absent
  from the root free list) was observed in one `filesys` run while the host
  was heavily loaded; five consecutive `filesys` re-runs and the final full
  reliability run passed clean. It did not reproduce with an idle host, and no
  kernel allocation code was changed in this campaign.
- Untouched unrelated open items from the campaign brief remain: issue #573
  (MATE blocked), issue #578 (stale loopback-only wording in six docs),
  issue #486 (certification readiness), missing MATE libraries, GTK/Xlib
  gaps, and unverified SVR4/KDE behaviour on downloaded release assets.
