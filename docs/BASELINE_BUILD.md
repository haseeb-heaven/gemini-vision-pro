# Baseline build evidence

## Clean-clone reproducible build (2026-12-27, issues #571/#572)

Verified on macOS arm64 (Homebrew Clang 23.1.8, LLD 23.1.8, CMake 4.5.1,
QEMU 11.2.0, xorriso 1.5.8.pl02) from a clean clone of commit
`b8d13166ef3a4f0aa869f81c25ffc5be621c717c` with pinned inputs fetched by
`tools/fetch-reunix-inputs.sh` into a fresh materials directory (25 MB of
pinned V7/x86 archives; no pre-existing `reunix-materials`, no `~/.capy`
materials, no developer-local paths):

```sh
sh tools/fetch-reunix-inputs.sh --materials /path/to/materials --scope image
sh tools/verify-clean-clone-build.sh --materials /path/to/materials \
    --report-dir docs/evidence/reproducible-build
```

Two independent clean clones at different paths produced byte-identical
artifacts:

| Artifact | SHA-256 |
| --- | --- |
| `build-x86/unix` (32-bit plain C kernel, a.out) | `c4f33d3c50fbee419d9bedb629cd2dfcdd6fec60068747274dca7926b5610250` |
| `build-x86/unix.elf` | `549501bc90c802b769999a4fb45a8deb66d50822a1df177de2cb0728fc3e3b1f` |
| `reunix-v10-0.2.1-x86.img` (152,764,416 bytes after rebuild) | `56b91da330b443af75d8b6f2c9edf51314246dd39e42ee00b5860f9ba2d3677d` |
| `reunix-v10-0.2.1-x86.iso` | `d0113aa94b7f77826a0cc14d66369cd8f5249416fa81a7acd0711d9c07c49cc9` |

Host CMake configure/build and all 44 CTests passed in the first clean clone;
provenance (`tools/verify-provenance.sh`) and manifest (`tests/check-manifest.sh`)
checks passed in both. The generated image booted in QEMU to the serial shell
markers (`PASS test-boot`). The ISO contains the identical image and the
extracted image booted in QEMU; direct CD boot is UNSUPPORTED because the
IA-32 kernel root device is ATA `hd0` with no CD-ROM driver.

Inventory, pinned URLs/revisions/SHA-256 values and remaining reproducibility
limits are in [REPRODUCIBLE_BUILD.md](REPRODUCIBLE_BUILD.md). Full logs and
hashes: [docs/evidence/reproducible-build/](evidence/reproducible-build/).
CI runs the same comparison in the `reproducible-build` job.

## Current ReUnix bootstrap

Passed on the development host on 2026-12-08:

```sh
cmake -S . -B build
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

```text
-- ReUnix version 0.0.2-alpha (image reunix-0.0.2-x86.iso)
100% tests passed out of 11
```

The same suite runs under plain `make`:

```sh
make -j4
make test
```

```text
PASS all
PASS vendor
```

Coverage is opt-in and uses LLVM source-based instrumentation:

```sh
cmake -S . -B build-cov -DREUNIX_ENABLE_COVERAGE=ON
cmake --build build-cov --target coverage
# or, from the repo root (writes tests/reports/coverage-<sha>.txt|json):
sh tests/coverage.sh
```

## Original V7/x86 source

The V7/x86 `usr/bin/buildall` script is designed to run inside the V7 environment. It expects the historical `ar`, `as`, `cc`, `ld`, `sh`, filesystem layout, and installed `/usr` tree, so it cannot be run as a normal host build script without first booting the V7 image or reconstructing its original cross-build toolchain.

The original source is now imported at the repository root in `kernel/`, `userland/`, `utils/`, and `shell/`, and checked by `vendor-v7-sources`. Building it still requires the native V7 environment; the import itself is verified, not compiled.

## C11 modernization probe

The untouched historical `usr/src/cmd/echo.c` was checked with Clang C11. It fails for the expected historical reasons: K&R `main(argc, argv)` syntax, implicit `int`, old V7 stdio declarations, and implicit `exit`. No historical file was modified. The downstream modernization task may convert only signatures and declarations first, then re-run behavior tests against the original V7 executable.

This is the required order:

1. Preserve and checksum the original source.
2. Build/boot the original V7/x86 baseline in its native environment.
3. Create a downstream C11 copy or patch.
4. Modernize signatures and declarations mechanically.
5. Compare command behavior and record any change in `HISTORICAL_CHANGES.md`.

