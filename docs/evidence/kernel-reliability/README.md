# Kernel reliability evidence (issue #577)

Target: ReUnix 32-bit x86 (IA-32) V7/V10 track, plain C.

This directory records the issue #577 stress and fault-testing work for the
kernel, memory, filesystem and process model.

## Environment and artifacts

- Repository: `haseeb-heaven/ReUnix`, base branch `develop`, base commit
  `0affae33f649714ff8e06803c3d10d8203b3d3ec`.
- Tested code commit: `c6fa39c4` (kernel, `v7fs_tool` and test changes);
  follow-up commits add only evidence logs and this report.
- Pull request: haseeb-heaven/ReUnix#587.
- Image used: `build-x86/reunix-v10-0.2.1-x86.img`,
  SHA-256 `8fd5ec65fbffa5ccee50b15d618bef7e37c45e951ff3d3fb8bdd5fa6d3eade60`.
- Kernel `/unix` in the image and `build-x86/unix`:
  SHA-256 `b48e7d1e0dd8dede68551a8224909e00b8380641290b4821bc7b081619b892ec`.
- QEMU: `qemu-system-i386 -M pc -m 64M -rtc base=utc -drive
  file=<image copy>,format=raw,media=disk -nic none -vga std -display none
  -serial file:<log> -monitor none`.
- Host: macOS arm64 build host, Apple clang; guest code is 32-bit i386.
- Build and host tests: `cmake -S . -B build && cmake --build build` then
  `ctest --test-dir build --output-on-failure` -> 44/44 passed.

## Defects found and fixed

### D1 — Unassigned syscall numbers panic the kernel

- Where: `os/kernel/sys/sysent.c`, `os/kernel/sys/trap.c`.
- Impact: ring-3 code could execute any syscall number 75..127; those
  `sysent[128]` slots were zero-initialised, so `trap()` called a NULL
  function pointer, produced a kernel-mode page fault at EIP 0 and panicked
  the whole machine (`panic: trap`). Reproduced in the baseline build by the
  `syscalls` probe.
- Fix: filled every slot in the 128-entry table (unassigned slots use
  `nosys`) and added a NULL-handler guard in `trap()` that returns `EINVAL`.
- Regression test: `tests/kernel/run-qemu-reliability-test.sh --modes syscalls`
  (`PASS invalid syscall numbers 75..127 return an error`).

### D2 — Corrupt directory entries bypass the i-list bounds

- Where: `os/kernel/sys/iget.c` (`iget()`).
- Impact: a directory entry whose `d_ino` was larger than the filesystem
  i-list made `iget()` compute an out-of-i-list block number and read an
  arbitrary data block as `struct dinode`. The corrupt entry was accepted by
  `open()` and `stat()` with attacker-controlled inode metadata; a corrupted
  filesystem could expose unrelated blocks as files. Reproduced by the
  `corrupt` probe on the baseline kernel (`FAIL corrupt directory inode
  number accepted`).
- Fix: `iget()` now rejects inode numbers below 1 or above
  `(s_isize - 2) * INOPB` with `ENOENT`.
- Regression test: `tests/kernel/run-qemu-reliability-test.sh --modes corrupt`
  (`PASS corrupt directory inode number rejected by open` / `stat`).
- Related corrupt-directory observation (already safe, covered by test): a
  directory whose first block pointer is zeroed is rejected by `open()` with
  an error instead of crashing (`PASS corrupt directory block pointer rejected
  by open`).

### D3 — `v7fs_tool put` corrupts the image when allocation fails

- Where: `src/tools/v7fs_tool.c` (`cmd_put()`).
- Impact: with the root filesystem full, `v7fs_tool put` of a new file had
  already written a directory entry and destroyed free-list chain blocks
  before exiting on `out of disk blocks`. The on-disk superblock, free list,
  directory and inode then disagreed: `v7fs_tool check` reported
  `directory ... entry references invalid inode` and a block accounting
  mismatch. A failed overwrite also left inconsistent old and new blocks.
- Fix:
  - Preflight the free-block requirement (including indirect and directory
    blocks) before modifying the image; include the old file's blocks when
    overwriting.
  - Allocate and write new blocks while tracking every allocated block; roll
    them back and flush a consistent superblock on failure.
  - Defer adding the new directory entry until the blocks are allocated.
  - For overwrites, free the old blocks before reusing their space; on
    failure write a zero-length inode and flush so the image stays
    structurally valid.
- Regression tests: `tests/kernel/run-host-reliability-tests.sh` (disk-full
  new-file put, failed overwrite preserving data, near-full overwrite with a
  tiny file, all followed by `v7fs_tool check`). Also ASan/UBSan-instrumented
  `v7fs_tool check/ls/cat` runs on clean and corrupted images (20 checks).

## Test results

- QEMU reliability probe suite (`syscalls process memory filesys corrupt`):
  **73 PASS, 0 FAIL**; raw summary in
  [logs/qemu-reliability-summary.txt](logs/qemu-reliability-summary.txt),
  per-mode serial logs in `logs/qemu-*.txt`.
  - `syscalls`: 38 checks; invalid syscall numbers 75..127 return an error;
    bad pointers, descriptors, fd-table exhaustion, mmap/munmap/mprotect
    argument validation.
  - `process`: 80-child fork/exit/wait reap loop, multi-zombie reaping,
    process-table exhaustion at 147 spawned children returning `EAGAIN`,
    kill/reap recovery.
  - `memory`: 40x6 mmap/munmap cycle stress, 8-slot limit, physical/virtual
    exhaustion -> `ENOMEM`, recovery, `mprotect` read-only write fault ->
    `SIGSEG`, fork copy isolation, break grow/shrink loop.
  - `filesys`: 120 create/write/read/unlink cycles, 4 concurrent children x
    25 cycles, inode exhaustion at 1751 files -> `ENOSPC` with reuse after
    unlink, disk-full write -> `ENOSPC` at 2,301,952 bytes with readable
    partial file and reusable space after unlink.
  - `corrupt`: out-of-range directory inode number and zeroed directory block
    pointer rejected; normal filesystem use still works.
  - `v7fs_tool check` reported `errors=0` on both partitions after every
    non-corrupt QEMU mode.
- Host reliability tests: **20 PASS, 0 FAIL**
  ([logs/host-reliability.txt](logs/host-reliability.txt)).
- Existing QEMU checks on the updated image:
  - `tools/test-boot.sh --no-build`: PASS.
  - `tests/kernel/run-qemu-mmap-test.sh`: PASS.
  - `tests/kernel/run-qemu-security-tests.sh`: PASS.
  - `tests/process/run-qemu-process-tests.sh`: 7/7 PASS.
  - `tests/filesystem/run-qemu-fs-tests.sh`: structural, persistence,
    accounting and `icheck`/`dcheck` checks passed; one unrelated failure
    `rmdir refuses non-empty directory` because the installed userland
    `rmdir` prints `/tmp/fsp/dir1: error` instead of the historical
    "not empty" text. The failure is in userland message wording, not in the
    kernel changes here, and is not counted as PASS.

## Still open / limitations

- A `write()` that hits `ENOSPC` after partially writing a block returns -1
  while the already-written bytes remain in the file (historical V7 return
  semantics); the test accepts the file size within one chunk of the
  successful-write total.
- No tests were added to the shared `tests/suites.manifest` or root
  `CMakeLists.txt`; the scripts are self-contained under `tests/kernel/` and
  documented in `tests/kernel/RELIABILITY.md`.

## Commands

```sh
cmake -S . -B build && cmake --build build
ctest --test-dir build --output-on-failure
./tools/build-kernel.sh
./tests/kernel/run-host-reliability-tests.sh
./tests/kernel/run-qemu-reliability-test.sh \
    --modes "syscalls process memory filesys corrupt" --keep-logs
```