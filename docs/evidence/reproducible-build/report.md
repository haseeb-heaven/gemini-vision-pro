# ReUnix clean-clone reproducibility report

```text
commit sha:        b8d13166ef3a4f0aa869f81c25ffc5be621c717c
branch:            feature/issue-571-572-ci-reproducible-builds
host:              Darwin arm64
toolchain:         Homebrew clang version 23.1.8; Homebrew LLD 23.1.8 (compatible with GNU linkers); cmake version 4.5.1
qemu:              QEMU emulator version 11.2.0
xorriso:           GNU xorriso 1.5.8.pl02 : RockRidge filesystem manipulator, libburnia project.
environment:       LC_ALL=C TZ=UTC SOURCE_DATE_EPOCH=1767225600
materials:         /Users/haseeb-mir/.capy/work/agentf-inputs
clean builds:      clone-a=/var/folders/q0/rj0k1xgn28x14thfz4gnbm5c0000gn/T//reunix-repro.O1mbih/clone-a clone-b=/var/folders/q0/rj0k1xgn28x14thfz4gnbm5c0000gn/T//reunix-repro.O1mbih/clone-b
reproducibility:   PASS
qemu boot (IMG):   PASS
ISO payload boot:  PASS_EXTRACTED_IMG (ISO-9660 archive carrier; direct CD boot is UNSUPPORTED: IA-32 kernel root is ATA hd0)
command:           sh tools/verify-clean-clone-build.sh
```

## Artifact hashes (clean clone A)

```text
c4f33d3c50fbee419d9bedb629cd2dfcdd6fec60068747274dca7926b5610250  build-x86/unix
549501bc90c802b769999a4fb45a8deb66d50822a1df177de2cb0728fc3e3b1f  build-x86/unix.elf
56b91da330b443af75d8b6f2c9edf51314246dd39e42ee00b5860f9ba2d3677d  reunix-v10-0.2.1-x86.img
d0113aa94b7f77826a0cc14d66369cd8f5249416fa81a7acd0711d9c07c49cc9  reunix-v10-0.2.1-x86.iso
```

## Clean clone B comparison

```text
c4f33d3c50fbee419d9bedb629cd2dfcdd6fec60068747274dca7926b5610250  build-x86/unix
549501bc90c802b769999a4fb45a8deb66d50822a1df177de2cb0728fc3e3b1f  build-x86/unix.elf
56b91da330b443af75d8b6f2c9edf51314246dd39e42ee00b5860f9ba2d3677d  reunix-v10-0.2.1-x86.img
d0113aa94b7f77826a0cc14d66369cd8f5249416fa81a7acd0711d9c07c49cc9  reunix-v10-0.2.1-x86.iso
```

Result: **PASS**

Image size: 152764416 bytes

Logs: `logs/`
