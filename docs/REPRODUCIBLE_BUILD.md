# Reproducible builds and pinned inputs (issue #572)

This document records every external input used by the ReUnix build, how each
input is pinned, how it is fetched or supplied, and what is still not
reproducible. The machine-readable source of truth is
[`tools/inputs.manifest`](../tools/inputs.manifest); the verification is
implemented by `tools/verify-inputs.sh` and the fetch/stage step by
`tools/fetch-reunix-inputs.sh`.

## Inputs to the bootable image build

`tools/build-reunix-image.sh` builds the IA-32 (32-bit) plain C kernel, the V7
userland, UDE and the bootable disk image. Its inputs are:

| Input | Source | Pin | SHA-256 | License / redistribution |
| --- | --- | --- | --- | --- |
| V7/x86 reference VM archive | <https://www.nordier.com/v7x86/releases/v7x86-0.8a-vm.zip> | `v7x86-0.8a-vm` | `2813bdab1def102a268576c681313cefc423b5b0db45926d34ce3ae7c29c7b43` | Caldera V7/V7x86 permissive notice + Nordier distribution; redistribution permitted with notices, archives are fetched, not committed |
| V7/x86 all-source archive | <https://www.nordier.com/v7x86/v7x86-0.8a-all.tar.xz> | `v7x86-0.8a-all` | `05236c3635af5cdf1e70bc97b466964fa727e434dd4b80b97d3d85aae84329a7` | same as above |
| `hd0.img` baseline root disk | extracted from `v7x86-0.8a-vm.zip` member `v7x86-0.8a-vm/hd0.img` | `v7x86-0.8a` | `f2aee043d6847008b00330cc72e168ff8e59ada5e2ddfa50808708c0ff7793df` | same as above |
| `boot` loader binary | extracted from `v7x86-0.8a-all.tar.xz` member `v7x86-0.8a-all/releases/v7x86-0.8a.tar.bz2!boot` | `v7x86-0.8a` | `3a3a3b1c2687dbbd38687c410eb63fc48b9f709d3201c07efd02ebf2310001c8` | same as above |
| Kernel and userland sources | repository tree (`os/kernel`, `os/user`, `userland`, `gui`, `vendor/research-unix-v10/v10/cmd`) | git commit under test | verified by `tools/verify-provenance.sh` | ReUnix project code and preserved upstream notices |
| Host tools | Clang targeting `i386-unknown-none-elf`, `ld.lld`, CMake, `build/elf2aout`, `build/v7fs_tool`, `build/reunix-pwhash` | built from the same commit | locally rebuilt | repository code and installed host packages |

The kernel build has no external inputs: `tools/build-kernel.sh` compiles
`os/kernel/{conf,sys,dev,reunix}` and `include/` with Clang and links with
`ld.lld`. `tools/build-reunix-iso.sh` only needs the generated disk image and
`xorriso`; it fixes ISO timestamps to a deterministic `SOURCE_DATE_EPOCH`
(default `2026-01-01T00:00:00Z`).

## Inputs to the System V track

The System V track is documented separately and uses restricted historical
material. The manifest records every restricted input so a clean clone never
silently depends on it:

| Input | Source | Pin | SHA-256 | Status |
| --- | --- | --- | --- | --- |
| USL SVR4.2 source | <https://github.com/haseeb-heaven/usl-svr42> | `fe51183e3855ff974c1d0ecd38b8e9e00896ca36` | n/a (git commit) | AT&T/USL proprietary, no repository license; restricted, not redistributed |
| UnixWare 1.0 LEMU kit | <https://files.42718.net/mirror/tenox/os/unixware/virt/unixware10x86-lemu.tar.lz> | `unixware10x86-lemu` | `8ea39ed5fea30f0d9e3669fd9da95947c952114cbddf95813330ff721f2d6aab` | UnixWare 1.0 proprietary; restricted, user-supplied only |
| `unixware10.qcow2` inside kit | member `unixware10x86-lemu/unixware10.qcow2` | `unixware10` | `fb44eabfb88eabdc245b761e25c6856ddb24b6ed35d75abf7db4e84cd34afc36` | restricted |
| SVR4.0 v2.1 base floppies 01-10 | <https://archive.org/download/att-unix-sysv-386-r4.0v2.1/RawImages/> | per-file versioned names | all ten hashes in `tools/inputs.manifest` | AT&T proprietary; restricted |
| System V stage fetch archives | GCC 2.95.3, binutils 2.9.1, Qt 1.44/2.3.1/3.3.8, X11R5 MIT/contrib, KDE 1.1.2/2.2.2/3.5.10, GLib/GTK 1.2.10, libXpm 3.5.10, Xfce 3.8.18, FreeType 2.1.10 | versioned URLs in `tools/sysv/stage*-fetch.sh` | pinned SHA-256 in those scripts; `tools/verify-inputs.sh` fails if a download path has no 64-hex pin | mixed GPL/LGPL/X11/Qt licenses; fetched by the System V host scripts only, never committed |

`tools/fetch-reunix-inputs.sh` refuses to download any entry whose
redistribution class is not `permitted-with-notices`. `tools/verify-inputs.sh`
fails if an image input is restricted, has no immutable URL, revision or
SHA-256, or if any build script contains a developer-local absolute path.
System V media remains needed only for the System V end-to-end suites, which
report `BLOCKED` (never `PASS`) when the licensed media is absent.

## Clean-clone build and reproducibility

From a fresh clone of the commit under test:

```sh
sh tools/fetch-reunix-inputs.sh --scope image
sh tools/verify-inputs.sh --scope image
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build --parallel
ctest --test-dir build --output-on-failure
sh tools/build-kernel.sh
sh tools/build-reunix-image.sh
sh tools/build-reunix-iso.sh
```

The dedicated clean-clone comparison builds the committed `HEAD` twice in two
separate clones at different paths and compares the SHA-256 of `unix`,
`unix.elf`, the disk image and the ISO:

```sh
sh tools/verify-clean-clone-build.sh --report-dir docs/evidence/reproducible-build
```

The script also boots the generated disk image in QEMU and verifies that the
ISO contains the identical bootable image and boots that extracted image.
Evidence from the latest local run is committed under
[`docs/evidence/reproducible-build/`](evidence/reproducible-build/):
`header.txt`, `report.md`, `hashes-a.txt`, `hashes-b.txt` and raw logs under
`logs/`. The run at commit `b8d13166` produced matching hashes in both clones:

| Artifact | SHA-256 |
| --- | --- |
| `build-x86/unix` | `c4f33d3c50fbee419d9bedb629cd2dfcdd6fec60068747274dca7926b5610250` |
| `build-x86/unix.elf` | `549501bc90c802b769999a4fb45a8deb66d50822a1df177de2cb0728fc3e3b1f` |
| `reunix-v10-0.2.1-x86.img` | `56b91da330b443af75d8b6f2c9edf51314246dd39e42ee00b5860f9ba2d3677d` |
| `reunix-v10-0.2.1-x86.iso` | `d0113aa94b7f77826a0cc14d66369cd8f5249416fa81a7acd0711d9c07c49cc9` |

The first clone also passed 44/44 host CTests, provenance and manifest checks;
the image booted in QEMU (`PASS test-boot`) and the ISO payload booted after
extraction. Raw `ctest` output is in `logs/clean-a.log`.

### Reproducibility result and remaining limits

- Same commit + same inputs + same host toolchain/architecture: the two clean
  clones produce byte-identical `unix`, `unix.elf`, IMG and ISO. The generated
  guest timezone is fixed to UTC (offset `0`) so host timezone no longer
  changes image bytes, and the ISO uses fixed volume/file dates.
- Different compiler versions or host architectures are **not** expected to
  match bit-for-bit: linker layout, compiler code generation and system
  headers vary. CI records the exact toolchain in each report header.
- Host packages installed by CI (`clang`, `lld`, `cmake`, `qemu`) are not
  version-locked in the workflow; they are environment inputs, not pinned
  download inputs.
- The ISO is an ISO-9660 archive carrier with an El Torito hard-disk boot
  entry. The 32-bit kernel mounts its root from ATA `hd0` and has no CD-ROM
  root driver, so booting the ISO directly stops at `panic: iinit`. The suite
  therefore verifies the ISO contents and boots the extracted disk image (the
  same way release artifacts are used). Direct ISO boot is UNSUPPORTED.
- System V source and licensed UnixWare/SVR4 media cannot be rebuilt
  reproducibly from public inputs until their rights are resolved; they are
  recorded as restricted and never redistributed.
- The external Research Unix V10 reference snapshot is not redistributed; the
  43 tracked V10 userland sources under `vendor/research-unix-v10/` are the
  build inputs.
- Out-of-tree optional guest suites (`kernel-marco`, `w3-gio`, `w3-glib`)
  require separate build workflows or upstream libraries that are not part of
  the image build; they report `BLOCKED` and are explicitly listed as
  environment-blocked in CI rather than counted as passing. `w3-zlib` builds
  its pinned zlib dependency itself and runs.
