# Building ReUnix images and tools

Verified on macOS arm64 (Apple Silicon, 8 cores, 8 GB RAM) on 2026-12-25.
The IA-32 kernel and V7 userland use Clang cross-compilation to
`i386-unknown-none-elf`; no x86-64 or non-x86 targets are involved.

## Host prerequisites

Versions actually used for the verified build:

| Tool | Verified version | Used by |
| --- | --- | --- |
| macOS | 27.2.1 (26B131), arm64 | host platform |
| Clang | Homebrew clang 23.1.8 (`/opt/homebrew/opt/llvm/bin/clang`) | kernel, V7 userland, host tools |
| ld.lld | Homebrew LLD 23.1.8 (`/opt/homebrew/bin/ld.lld`) | kernel and userland links |
| CMake | 4.5.1 | host tools and CTest |
| make | host make | `Makefile` convenience targets |
| QEMU | 11.2.0 (`qemu-system-i386`) | boot tests |
| xorriso | 1.5.8.pl02 | optional ISO packaging |
| NASM | 2.16.01 | present, but not invoked by the kernel/userland/image path |
| mtools | present | not invoked by the verified image path |

Install missing tools with Homebrew, for example:

```sh
brew install llvm lld cmake qemu xorriso
```

## Required local baseline materials

The bootable image is built on top of the ignored local `reunix-materials`
kit (572 MB). It is not stored in git and no script downloads it. The two
files used by `tools/build-reunix-image.sh` are:

```text
reunix-materials/extracted/v7x86-vm/v7x86-0.8a-vm/hd0.img
  sha256 f2aee043d6847008b00330cc72e168ff8e59ada5e2ddfa50808708c0ff7793df
reunix-materials/extracted/v7x86-source/source-tree/boot
  sha256 3a3a3b1c2687dbbd38687c410eb63fc48b9f709d3201c07efd02ebf2310001c8
```

Point the build at the kit either with a directory/symlink at the repository
root (`reunix-materials/`) or with an environment variable:

```sh
export REUNIX_MATERIALS=/absolute/path/to/reunix-materials
./tools/verify-materials.sh
```

Upstream provenance for these two files (from `docs/MATERIALS_MANIFEST.md`):

| Upstream archive | URL | SHA-256 |
| --- | --- | --- |
| `v7x86-0.8a-vm.zip` | <https://www.nordier.com/v7x86/releases/v7x86-0.8a-vm.zip> | `2813bdab1def102a268576c681313cefc423b5b0db45926d34ce3ae7c29c7b43` |
| `v7x86-0.8a-all.tar.xz` | <https://www.nordier.com/v7x86/v7x86-0.8a-all.tar.xz> | `05236c3635af5cdf1e70bc97b466964fa727e434dd4b80b97d3d85aae84329a7` |

`hd0.img` is extracted from `v7x86-0.8a-vm/hd0.img` in the VM zip; `boot` is
the top-level `boot` file inside `releases/v7x86-0.8a.tar.bz2` nested in the
all-source archive. Both archive hashes were re-verified locally and the
extracted files match the derived SHA-256 values listed above.
`docs/MATERIALS_MANIFEST.md` records the archive hashes but does not list
individual extracted-file hashes; the derived hashes are recorded here and
checked by `tools/verify-materials.sh`.

To obtain missing files from the documented upstream archives:

```sh
./tools/verify-materials.sh --fetch
```

The fetch path requires `curl`, `unzip`, and `tar` with `xz`/`bzip2` support.
The archive download itself was not exercised in the verified run (the local
archives were already present); the checksum-verified extraction path was
tested from local copies of those archives.

The source tree, kernel build, V7 userland build, host tools, and CTest suite
do not need these materials; only the bootable image and boot test do.

## Verified clean build

From a clean checkout with the prerequisites above:

```sh
export REUNIX_MATERIALS=/absolute/path/to/reunix-materials
cmake -S . -B build
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./tools/build-kernel.sh
./tools/build-reunix-image.sh
```

Recorded results on the verified host (host-only steps re-run at `0affae33` on
2026-12-27 for issue #578; the kernel and image steps were last run for the
current image by the release threads):

```text
cmake configure: version 0.2.1-v10
cmake --build build --parallel: exit 0
ctest: 100% tests passed out of 45
sh tools/verify-provenance.sh: Provenance OK: 377 TUHS V7 + 888 V7/x86 = 1265 historical files verified.
./tools/build-kernel.sh: exit 0 (last recorded in docs/evidence/reunix-original-v10.md)
./tools/build-reunix-image.sh: exit 0 (same)
```

Historical artifacts from the 0.0.4-alpha verified run (kept for reference; not
the current release):

| Artifact | Size | SHA-256 |
| --- | --- | --- |
| `build-x86/unix` | 65,024 bytes | `0a73701c2ee113a18c5186d68543764b7bd47a31295ecb9f543ba8a42ebd0d54` |
| `build-x86/reunix-0.0.4-x86.img` | 152,764,416 bytes | `daac30f6a5accbdaee94b32bb96e34dc6f9a1af918a5d2b37d5dd74c733b31ed` |

The image script configures CMake itself if `build/CMakeCache.txt` is
missing, so `./tools/build-reunix-image.sh` also works on a fresh checkout.
`make x86-image` invokes the same script; `make` / `make test` cover the host
vendor tests and `reunix-info`.

## Determinism

The kernel and full image builds were repeated from clean output
directories three times. Both produced the recorded SHA-256 values every
time (`unix` and the 146 MB disk image matched byte for byte).

Caveats that prevent cross-host bit-for-bit determinism:

- The host timezone offset is written to `/etc/reunix_tz` in the image via
  `date +%z`, so a different host timezone changes the image bytes.
- The baseline `hd0.img` and `boot` loader come from the local
  `reunix-materials` kit and are inputs to the image hash.

## Build script inventory

| Script / target | What it builds | Host prerequisites |
| --- | --- | --- |
| `CMakeLists.txt` + `cmake --build build` | Host tools `reunix-info`, `elf2aout`, `v7fs_tool`, user command tests, system monitor, CTest suite | CMake, C11 host compiler |
| `CMake` `v7-userland` target | Invokes `tools/build-v7-userland.sh` | CMake-built `build/elf2aout`, Clang, ld.lld |
| `Makefile` `all` / `test` | Host `vendor-tests` and `reunix-info` in `build-make/` | Clang, make |
| `Makefile` `x86-image`, `x86-iso`, `run-x86` | Wrappers around the image, ISO and QEMU script paths | see those scripts |
| `tools/build-kernel.sh` | C11 V7/x86 kernel: `os/kernel/{conf,sys,dev,reunix}` -> `build-x86/unix.elf` -> a.out `build-x86/unix` | Clang (i386 target), ld.lld, `build/elf2aout` |
| `tools/build-v7-userland.sh` | IA-32 V7 userland binaries in `build-x86/` (`clear`, `uname`, test binaries, `libutest.so`, `ld.so.1`, `Xorg`, ~30 V7 commands) | Clang (i386 target), ld.lld, `build/elf2aout` |
| `tools/build-reunix-image.sh` | Complete 146 MB bootable raw disk image with baseline userland, new `/unix`, `/boot`, device nodes, configs and `/bin` utilities; verifies `/unix`, `/boot`, `/dev/console`, `/bin/sh`, `/bin/uname` | Local `reunix-materials`, CMake host tools, kernel + userland script |
| `tools/build-reunix-iso.sh` | El Torito ISO wrapping the disk image (`build-x86/reunix-<ver>-x86.iso`); verified exit 0, ISO not booted | `xorriso` |
| `tools/run-qemu.sh` | QEMU launcher with `normal`, `headless`, `debug` profiles and serial log path | `qemu-system-i386`, built image |
| `tools/test-boot.sh` | Scripted headless boot test using `tests/boot/`; writes `build-x86/boot-test.log` | `qemu-system-i386`, built image |
| `tools/build-trueunix-sysroot.sh` | Cross sysroot + POSIX/SVR4/X11/GTK shim libraries under `build-x86/sysroot` (MATE track; not run in this bring-up) | Clang, ld.lld, llvm-ar |
| `tools/build-mate-upstream.sh` | Builds upstream MATE modules from `reunix-materials/third_party/mate` into the sysroot (not run in this bring-up) | `pkg-config`, fetched MATE sources |
| `tools/fetch-mate-upstream.sh`, `fetch-openindiana-mate.sh`, `fetch-v10-source.sh` | Only scripts that require network access (`git clone` from GitHub/OpenIndiana/historical sources) | network + git |
| `tools/verify-provenance.sh` | Verifies historical manifests with `shasum`/`sha256sum`; prunes downstream `userland/v10` like the C provenance test; offline | SHA-256 tool |
| `tools/verify-materials.sh` | Verifies checksums of the local `reunix-materials` archives and extracted `hd0.img`/`boot`; `--fetch` downloads and extracts from the documented Nordier URLs | SHA-256 tool; `curl`, `unzip`, `tar` for `--fetch` |

## Known limitations

- The image cannot be produced without the local ignored `reunix-materials`
  kit, so an unprovisioned CI runner can only verify the host build, CTest,
  provenance and kernel build.
- `tools/build-reunix-iso.sh` completed, but the ISO was not boot-tested.
- The MATE/sysroot scripts and fetch scripts were inventoried, not rebuilt
  during this bring-up.
- Kernel and userland compilation still emit historical K&R/compiler
  warnings; they are not fatal and were left untouched.
