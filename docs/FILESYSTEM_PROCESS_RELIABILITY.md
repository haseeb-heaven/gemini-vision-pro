# Filesystem and process reliability evidence (issue #577, Agent A2)

Stress and fault-injection work for the Research Unix V7 filesystem and the
32-bit x86 process model. This document records the tests added, the defects
they exposed, the fixes, and the command output that proves the result.

## Provenance of this run

| Item | Value |
| --- | --- |
| Branch | `feature/issue-577-a2-fs-process` (off `origin/develop` `0affae33`) |
| Code commit | `28b55b858ca7a42229790df6cb433ca04b774e36` |
| Kernel binary | `build-x86/unix` sha256 `587cab54d150af9ac784cfb0d57b850dc2c19df2988037896c8069f359a1ed69` |
| Image | `build-x86/reunix-v10-0.2.1-x86.img` (built by `tools/build-reunix-image.sh` at `VERSION` `0.2.1-v10`, fixed kernel installed) |
| Image sha256 | `2b7612b058c3ec8c7b303fa6d6732189ceb62fc0624f24d0cf908cfc2bae8a7a` |
| Host | macOS arm64 (Darwin 27.2.0), QEMU emulator 11.2.0 |
| Guest memory | 1024 MiB (filesystem suites), 32 MiB (process suites) |

QEMU configuration used by the filesystem runners:

```sh
qemu-system-i386 -M pc -m 1024M -rtc base=utc \
  -drive file=<temp copy>.img,format=raw,media=disk \
  -vga std -display none -serial stdio -monitor none
```

Process runners use `-M pc -m 32M -rtc base=utc -nic none -vga std
-display none -serial file:<log> -monitor none`.

Always re-run the runners against an image rebuilt with the current
`tools/build-reunix-image.sh` so the recorded image sha matches the sources.

## Commands and results

Host (not guest) verification:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build --parallel          # exit 0
ctest --test-dir build --output-on-failure   # 44/44 passed (8.58 s)
sh tools/verify-provenance.sh           # Provenance OK: 1265 historical files verified
```

QEMU guest suites (run sequentially on the rebuilt image):

```sh
sh tests/filesystem/run-qemu-fs-tests.sh              # FS TESTS PASSED
sh tests/process/run-qemu-process-tests.sh            # PASS process-* (7 cases)
sh tests/filesystem/run-qemu-fs-stress-tests.sh       # FS STRESS TESTS PASSED
sh tests/process/run-qemu-process-stress-tests.sh     # PASS process-stress
```

Guest filesystem stress log summary (`build-x86/fs-stress-tests/`):

- `session1-stress.log` — churn (120 create/write/read/unlink cycles over
  three directories, multi-block files, sync points), concurrent race
  (6 workers doing create/write/reopen-read/unlink/link over shared names),
  rename race (4 workers link+unlink; exactly one name survives with intact
  content), directory growth (480 entries across 15 directory blocks, lookup,
  unlink, reuse), and inode exhaustion (`ENOSPC` at the i-list limit, links
  still work, cleanup and reuse recover). `icheck` reports
  `missing 0`, `dcheck` reports no inconsistencies, and host `v7fs_tool check`
  is clean on partitions `a` and `e`.
- `session2-dircorrupt.log` — one `/usr` directory entry's `d_ino` patched to
  `0xFFFF` (past the `/usr` i-list of 50008 inodes): `cat` returns error, `rm`
  fails cleanly (`nonexistent`), the kernel stays responsive, `fsck -y
  /dev/hd0e` reports `I OUT OF RANGE I=65535` and repairs (`FILE SYSTEM WAS
  MODIFIED`), after which `/usr` mounts and is usable.
- `session3-superblock.log` — `/usr` superblock `s_isize` patched to `0xFF00`
  (larger than the real i-list; `s_fsize` unchanged): the boot-time and
  explicit mounts print `bad super block on dev 0/60` and fail with
  `mount: Invalid argument`; `/usr/bin` stays hidden; no panic; root stays
  usable.
- `session4-powerloss-{1,2}.log` — QEMU is SIGKILLed mid-`fsstress churn` on
  `/usr/tmp/fst` twice; after each interruption the recovery boot repairs
  `/usr` with `fsck -y /dev/hd0e`, the synced root victim file still reads
  `payload-abc123`, and `/usr` is writable again. Host `v7fs_tool check` is
  clean after both rounds.

Guest process stress log summary (`build-x86/process-stress-logs/`):

- 120 fork+exec+wait iterations against `/bin/pstexec` (exit code 7) with no
  process-slot leak, and 40 failed-exec lifecycles (ENOENT leaves the caller
  alive).
- Orphan reparenting to init (`ppid == 1`) and init reaping the reparented
  zombie; zombie child left behind by an exiting parent reparented and reaped.
- Signal storm: 8 workers × 15 rounds of handler-delivered `SIGINT`, each
  worker re-arming before signalling readiness, then 10 paused children killed
  by default-action `SIGTERM`; all statuses verified.
- 3 rounds of complete process-table exhaustion (`fork` fails `EAGAIN`),
  SIGKILL of every child, reaping, and table count restored to baseline.
- 12 children each managing 4 grandchildren (48 concurrent forks) with exit
  status checks.
- Signal masks: a blocked SIGINT stays pending and runs after unblocking;
  blocking every signal via `sigprocmask` does not stop `SIGKILL`
  (`STRESS SIGKILL unblockable ok`).

New suites are registered in `tests/suites.manifest` as `filesystem-stress`
and `process-stress`.

## Defects found, fixed and regression-tested

### 1. Out-of-range directory entry inode numbers reach `iget()`

- **Impact:** a corrupt directory entry whose `d_ino` lies past the i-list
  (`itod(ino) >= s_isize`) was resolved by `namei()` and passed to `iget()`.
  `iget()` reads `itod(ino)` as an inode block, so a path lookup could read
  data blocks as `struct dinode`, and `unlink()`/`iupdat()` would rewrite that
  data block with a fabricated inode (silent filesystem data corruption).
- **Evidence before fix:** with `d_ino = 0xFFFF`, `rm` on the entry succeeded,
  and `fsck` then reported `I OUT OF RANGE I=65535 NAME=/tmp/fst/probe` plus
  an unrelated inode becoming unreferenced.
- **Fix:** `os/kernel/sys/nami.c` — `namei_ino_valid()` checks
  `ino >= ROOTINO` and `itod(ino) < s_isize` (from `getfs(dev)`). A matching
  corrupt entry returns `ENOENT`; a non-matching one is skipped like an empty
  slot.
- **Regression test:** `tests/filesystem/run-qemu-fs-stress-tests.sh`
  session 2 (corrupt directory entry) — cat error, clean `rm` failure, fsck
  repair, `/usr` usable again.

### 2. Mount accepts a corrupt superblock

- **Impact:** `smount()` copied the on-disk superblock to the mount table
  without checking `B_ERROR`, `s_isize`, `s_fsize` or the free-list counts.
  With `s_isize = 0xFF00` (> real i-list), the kernel mounted `/usr` and
  `alloc()`/`ialloc()` walked out-of-range blocks, spamming
  `bad block on dev 0/60` / `no space` on the console and making the
  filesystem unusable instead of rejecting the mount.
- **Evidence before fix:** a pre-fix kernel built from `origin/develop`
  accepted the corrupted `/usr` and printed repeated `bad block on dev 0/60`
  and `no space on dev 0/60` after a create attempt.
- **Fix:** `os/kernel/sys/sys3.c` — check `bp->b_flags & B_ERROR` (returning
  `EIO`) and new `superblock_valid()` validating `s_isize > SUPERB+1`,
  `s_isize < s_fsize`, `s_fsize` bounds, derived inode count <= 65535,
  `0 <= s_nfree <= NICFREE`, `0 <= s_ninode <= NICINOD`; invalid mounts print
  `bad super block on dev <major>/<minor>` and fail with `EINVAL`.
- **Regression test:** `tests/filesystem/run-qemu-fs-stress-tests.sh`
  session 3 (corrupt `/usr` superblock) — mount rejected, `/usr/bin` hidden,
  no panic, root usable.

### 3. `sigprocmask` could block `SIGKILL`

- **Impact:** the ReUnix POSIX signal mask applied to every signal in
  `issig()`. A process that called `sigprocmask(SIG_SETMASK, ~0)` became
  unkillable: `kill(pid, SIGKILL)` stayed pending forever, breaking the V7
  guarantee that signal 9 is uncatchable and unblockable.
- **Evidence before fix:** `STRESS SIGKILL unblockable` failed — the masked
  child survived `SIGKILL` and exited through its own timeout (`exit 71`).
- **Fix:** `os/kernel/sys/sig.c` masks the `SIGKILL` bit out of the applied
  mask in `issig()`, and `os/kernel/reunix/posix_ext.c` clears the `SIGKILL`
  bit when storing `u_sigmask`, so `oldset` never reports it blocked either.
- **Regression test:** `tests/process/run-qemu-process-stress-tests.sh`
  `test_sigmask()` — blocked SIGINT semantics plus SIGKILL termination status.

## Test harness fixes included

- `tests/filesystem/run-qemu-fs-tests.sh` and
  `tests/process/run-qemu-process-tests.sh` now resolve the built image name
  (`reunix-<artifact>-x86.img`, e.g. `reunix-v10-0.2.1-x86.img`) with the old
  `reunix-<version>-x86.img` fallback, matching `tools/build-reunix-image.sh`.
- The filesystem suite accepts the V10 `rmdir` error wording (`name: error`)
  in addition to the V7 `not empty` message; `/usr/bin/rmdir` (V10) is first
  in `PATH` on the image.

## What is still not covered / known limits

- Data integrity still relies on V7's lack of checksums: a corrupted data
  block is returned as-is (documented in the existing filesystem suite).
- A corrupt directory inode size (i_size past the allocated blocks) and a
  directory entry pointing at an *allocated-but-free* inode were not turned
  into automated tests in this pass.
- The superblock check validates internal consistency, not that `s_fsize`
  fits the underlying device/partition geometry.
- `tests/run-tests.sh` still expects the non-artifact image name for the
  `@IMAGE@` placeholder; runners invoked through it work only when the image
  matches its `VERSION_NUM` scheme. The two filesystem/process runners above
  work standalone with the artifact name.
- Process tests ran with the default 32 MiB guest; the filesystem stress suite
  used 1024 MiB. No multi-hour soak was attempted here (covered separately by
  the broader issue #577 work).
