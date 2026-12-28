# Kernel reliability and fault tests (issue #577)

These tests exercise the ReUnix IA-32 kernel boundary under sustained load and
fault injection. They are plain C guest binaries run in QEMU, plus host-side
tests for the V7 filesystem tooling.

## Guest tests

Script: `tests/kernel/run-qemu-reliability-test.sh`

The script builds `tests/kernel/reliability_probe.c` with
`tests/kernel/reliability_sys.S` against the V7 userland objects, installs it
into a temporary copy of the ReUnix image, boots each requested mode, and runs
`v7fs_tool check` on both filesystems after the guest syncs. It prints one
`PASS`/`FAIL` line per check and never treats SKIP as PASS.

Modes:

- `syscalls` — raw `int $0x30` calls for unassigned syscall numbers 79
  through 127, invalid user pointers on path and result arguments, invalid descriptors,
  descriptor-table exhaustion, bad mmap/munmap/mprotect arguments, negative
  read offsets, invalid `lseek` whence values, out-of-range signal numbers,
  impossible `break` sizes, pipe `POLLHUP`, AF_UNIX `SOCK_DGRAM` socketpair,
  signal handler argument delivery, PTY termios and foreground-pgrp ioctls,
  and `waitpid()` with `WNOHANG`.
- `process` — 80 fork/exit/wait reap cycles, multi-zombie reaping, signal-0
  existence probes, negative process-group `kill()`, process-table exhaustion (paused children until `fork`
  reports `EAGAIN`), killing and reaping all children, and recovery after the
  table drains.
- `memory` — 40 rounds of six mmap/munmap allocations with touch checks,
  the 8-slot per-process mmap limit, physical/virtual memory exhaustion
  returning `ENOMEM`, recovery after unmapping, a read-only mprotect fault
  delivering `SIGSEG`, private mmap copy isolation across fork, and
  `break` grow/shrink cycles.
- `filesys` — 120 create/write/read/unlink cycles, four concurrent child
  workers (25 cycles each), inode exhaustion returning `ENOSPC` with reuse
  after unlink, disk-full write handling with partial-file readability and
  space reuse.
- `corrupt` — boots an image prepared on the host with
  `tests/kernel/v7fs_corrupt_tool.c` to contain a directory entry with an
  out-of-range inode number, a directory whose first block pointer is zeroed,
  a directory entry pointing at a free inode, a directory with a torn inode
  size, and a `/usr` superblock whose `s_fsize` exceeds the device size;
  verifies all are rejected, the oversized mount fails, and the root
  filesystem remains usable. This mode is run as a separate QEMU boot because
  the image is intentionally corrupt before boot.
- `soak` — longer mixed run: 300 create/write/read/unlink cycles, 150
  fork/exit/wait cycles, 80 mmap/munmap cycles, and six concurrent filesystem
  workers (50 cycles each).

Example:

```sh
cmake -S . -B build && cmake --build build
REUNIX_MATERIALS=/path/to/reunix-materials ./tools/build-reunix-image.sh
./tests/kernel/run-qemu-reliability-test.sh \
    --modes "syscalls process memory filesys corrupt" --keep-logs
```

The QEMU configuration is recorded in `docs/evidence/kernel-reliability/`
along with the serial logs for each mode.

## Host tests

Script: `tests/kernel/run-host-reliability-tests.sh`

- Verifies that a disk-full `v7fs_tool put` (new file, failed overwrite of a
  small file, and a successful overwrite of a near-full file with a tiny one)
  leaves the image structurally consistent according to `v7fs_tool check`.
- Rebuilds `src/tools/v7fs_tool.c` with
  `-fsanitize=address,undefined` and runs `check`, `ls` and `cat` against
  clean and corrupted images (bad directory inode number, zeroed directory
  block pointer, out-of-range data block, corrupt superblock counts/geometry/
  free-list entry). Any sanitizer diagnostic or signal is a failure.

`tests/kernel/v7fs_corrupt_tool.c` is the test-only host helper used to inject
those corruptions into temporary image copies.

## Regression coverage

- `syscalls` catches the NULL-handler panic for unassigned syscall numbers and
  guards the syscall table boundary.
- `corrupt` catches `iget()` accepting inode numbers outside the i-list,
  directory entries resolving to free inodes, torn directory inode sizes, and
  a mounted superblock whose block count exceeds the device.
- the host script catches `v7fs_tool put` leaving on-disk superblock, free
  list and directory state inconsistent when allocation fails, and sanitizer
  checks cover the new directory-size, free-inode and oversized-superblock
  corruptions.
