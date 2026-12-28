# C compiler on the ReUnix Original target

Status: **no standards-conforming (ISO C) compiler runs on the target yet**.
This document records what was actually tested in the ReUnix Original IA-32
guest, and exactly what blocks the remaining work. No claim of C Language V2
(SUS) conformance is made.

## What is verified in the guest

Evidence: `docs/evidence/posix-conformance/compiler-probe.txt` (captured from
the ReUnix Original guest over QEMU serial with `/bin/cc`, `/bin/as` and
`/bin/ld` from the V7/x86 image).

| Check | Result |
| --- | --- |
| `/bin/cc`, `/bin/as`, `/bin/ld` present | yes (original Research Unix V7 `/bin/cc` from the V7/x86 image) |
| K&R C program compiled and executed | yes (`int main() { return 0; }` compiles and exits 0) |
| ISO C `const` qualifier | no — `identifier const undefined`, `type_identifier not expected` |
| ISO C header `<stdint.h>` | no — `cannot open include file "stdint.h"` |
| Cross-compiled conformance probes | yes — built on the host with `clang` + the `i386-trueunix-cc` sysroot, executed in the guest |

The conformance suite therefore compiles on the host, not on the guest. The
guest's own compiler is the historical K&R C V7 compiler and cannot compile
the C11 conformance probes.

## Why the current image does not meet C Language V2

1. **Compiler language level.** V7 `/bin/cc` predates ISO C: no prototypes,
   `const`/`volatile`, function prototypes, `//` comments, standard
   preprocessor features, or ISO library headers.
2. **No ISO C library on the guest.** The guest has the historical V7
   `/usr/include` only. The ISO C headers (`stdint.h`, `locale.h`,
   `langinfo.h`, `time.h` with POSIX timers, etc.) exist in the host-side
   cross sysroot (`build-x86/sysroot/usr/include`) and are not installed on the
   target image. The ReUnix C library itself is a freestanding subset.
3. **No ISO compiler binary for IA-32 in the image.** GCC and Clang are used
   on the host as cross-compilers; neither runs on the target, and both are
   far beyond the plain-C constraint (GCC requires a C++ bootstrap; Clang is
   C++).
4. **Object/loader path.** Guest binaries are V7 a.out (magic 0407) produced
   by the cross linker and `elf2aout`. A self-hosted compiler must either emit
   V7 a.out directly or emit an ELF32 image in the layout the kernel accepts,
   and must link against the guest libraries without a host linker.

## What a plain-C route would need

A small ISO C compiler written in plain C is the realistic route, but it is a
project in its own right, not a single-change port:

- **TinyCC (TCC)** is plain C and has an i386 code generator, but it expects a
  POSIX libc (its runtime needs `mmap`, signals, `stat`, `stdio`, string and
  memory routines, its own headers) and produces ELF objects; the ReUnix guest
  still lacks the full ISO C headers and library surface, and TCC's target
  assumptions (`i386-linux` syscall ABI, ELF loader, dynamic linking) do not
  match the V7/x86 syscall ABI and a.out image.
- **chibicc** is C11 and compact, but generates x86-64 assembly only and needs
  a full libc; an i386 code generator would have to be written.
- **lcc** is C89-capable portable C with an x86 backend, but C89 is below the
  ISO C99/C11 baseline for SUS C Language V2, and it still needs the ISO
  headers, preprocessor and a complete libc.
- **A new ReUnix plain-C compiler** would need a C99/C11 parser, i386 code
  generation, the V7 a.out object format (or a compatible ELF path), a
  preprocessor, and an ISO C library on the guest. The compiler could be
  cross-compiled on the host with `i386-trueunix-cc` once written.

## Blockers, stated exactly

- Guest `/bin/cc` is K&R V7 C, not ISO C.
- Guest `/usr/include` has V7 headers, not ISO C headers (verified:
  `<stdint.h>` cannot be opened).
- No ISO C library (or validated subset thereof) is installed on the target.
- No ISO C compiler binary for IA-32 exists in the image; the sysroot build is
  host-side only.
- No validator (CVSA/Plum Hall) or official C Language V2 test campaign has
  been run.

Until those are addressed, the ReUnix Original C Language V2 requirement is
**not demonstrated**.
