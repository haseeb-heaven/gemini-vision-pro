# ReUnix fuzz and adversarial test suites

Built for issue #574. All code is plain C targeting 32-bit x86.

## Host fuzzers (CMake / CTest, ASan + UBSan)

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build --parallel
ctest --test-dir build --output-on-failure -R fuzz
```

| Target | Source | Scope |
|---|---|---|
| `fuzz-net-stack` | `tests/fuzz/net_fuzz.c` | Portable Ethernet/ARP/IPv4/ICMP/UDP/TCP stack, including listener backlog exhaustion. |
| `fuzz-svr4-elf` | `tests/fuzz/svr4_elf_fuzz.c` | `src/svr4/svr4_elf.c` ELF32 parser. |
| `fuzz-svr4-ipc` | `tests/fuzz/svr4_ipc_fuzz.c` | `src/svr4/svr4_ipc.c` local IPC table. |

## Guest adversarial suite (QEMU)

```sh
sh tests/security/fuzz/run-qemu-fuzz-tests.sh
```

Builds `tests/security/fuzz/fuzz_guest.c` with `syscall_raw.S` as a static
IA-32 guest binary, installs it into a private copy of the image, boots QEMU
with a serial shell, and requires `FUZZ GUEST PASSED`, no `FAIL` lines, and no
kernel panic. It covers raw syscall argument faults, filesystem path/name
handling, malformed ELF/a.out images, socket/IPC parsing, and a randomized
safe-syscall loop.

See [FINDINGS.md](FINDINGS.md) for each defect, its impact, fix, and
regression test, and `evidence/` for captured logs.
