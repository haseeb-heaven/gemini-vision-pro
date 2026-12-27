# Issue #574 fuzzing and adversarial findings

Branch: `feature/issue-574-fuzz-adversarial` (Agent D2).
All fixes are plain C in the 32-bit x86 ReUnix kernel; each has a regression
test that fails or panics the touched area before the fix and passes after it.

## Harnesses

| Harness | Location | What it fuzzes |
|---|---|---|
| `fuzz-net-stack` | `tests/fuzz/net_fuzz.c` | Deterministic seeded frame fuzzer (60,000 iterations) over `net_core.c` / `net_tcp.c`: Ethernet, ARP, IPv4, ICMP, UDP, TCP headers and options; hostile API lengths; TCP backlog flooding; invariant checks. Built with ASan+UBSan through CTest. |
| `fuzz-svr4-elf` | `tests/fuzz/svr4_elf_fuzz.c` | 200,000 randomized and structured ELF32 images into `reunix_elf32_parse()`. ASan+UBSan. |
| `fuzz-svr4-ipc` | `tests/fuzz/svr4_ipc_fuzz.c` | 200,000 randomized socket-table operations with hostile fds, paths, NULL and oversized buffers. ASan+UBSan. |
| `fuzz_guest` | `tests/security/fuzz/fuzz_guest.c` + `syscall_raw.S` | Runs inside the real ReUnix guest over QEMU: raw syscall argument fuzz, filesystem path/name handling, malformed ELF and a.out exec, socket/IPC argument fuzz, network address parsing, 2,500-call randomized safe-syscall loop from a forked child. |

Runner:

```sh
sh tests/security/fuzz/run-qemu-fuzz-tests.sh
```

## Findings and fixes

| # | Area | Impact | Fix | Regression test |
|---|---|---|---|---|
| F1 | `os/kernel/reunix/net_core.c` `arp_request()` | Stack out-of-bounds read: `zero[4]` was passed as a 6-byte Ethernet address to `arp_send()`, reading 2 bytes past the local array on every ARP request (detected by ASan in `fuzz-net-stack`). | Declare `net_u8 zero[6]`. | `fuzz-net-stack` (ASan aborts on the old code). |
| F2 | `os/kernel/sys/sys3.c` `fstat()` | Kernel panic: `fstat()` on a socket descriptor dereferenced `fp->f_inode == NULL` (`stat1()` → `bread(0, …)` → `panic: no fs`). Any local user could crash the kernel with one syscall. | Return `EBADF` when `fp->f_inode` is NULL. | Guest `fstat on socket`; crash evidence in `evidence/null-inode-panic.txt`. |
| F3 | `os/kernel/sys/sys2.c` `seek()` | Kernel NULL dereference: `lseek(fd, …, SEEK_END)` on a socket read `fp->f_inode->i_size`. | Treat `FSOCK` like `FPIPE|FMP` and return `ESPIPE`. | Guest `lseek on socket`. |
| F4 | `os/kernel/dev/tty.c` `ioctl()` | Kernel NULL dereference: `ioctl()` on a socket read `fp->f_inode->i_mode`. | Check `ip == NULL` and return `ENOTTY`. | Guest `ioctl on socket`. |
| F5 | `os/kernel/reunix/posix_ext.c` `sys_fcntl()` | Kernel NULL dereference: `F_GETLK`/`F_SETLK`/`F_SETLKW` on a socket used `fp->f_inode`. | Check `fp->f_inode == NULL` and return `EBADF`. | Guest `fcntl lock on socket`, `fcntl getlk on socket`. |
| F6 | `os/kernel/sys/nami.c` `namei_core()` | Empty pathname resolved to the current directory (`open("")`, `stat("")`, `chdir("")` succeeded) instead of `ENOENT`; inconsistent lookup semantics and a path-confusion hazard. | Return `ENOENT` for an empty path after releasing the cwd reference; `/` still resolves to root. | Guest `open empty path` (plus `stat`/`chdir` in probe). |
| F7 | `os/kernel/sys/sys1.c` `load_elf32()` | ELF loader accepted `PT_LOAD` / `PT_INTERP` whose `p_offset + p_filesz` lay past EOF and executed a zero-filled segment, and did not validate interpreter segment file bounds. Malformed images were loaded rather than rejected with `ENOEXEC`. | Require every loadable and interpreter segment range to lie inside `ip->i_size`, and `filesz <= memsz` for the interpreter too. | Guest `exec ELF load offset past EOF`, `exec ELF interp …`, plus existing ELF guest tests. |
| F8 | `os/kernel/reunix/net_tcp.c` listener SYN handling | Resource leak / DoS: SYNs beyond the 4-entry accept queue still allocated a TCP PCB and sent SYN-ACK, but the child was never queued or freed, permanently consuming one of 16 PCBs. | Drop the SYN when `accept_count >= 4` instead of allocating a child. | `fuzz-net-stack` `test_tcp_accept_backlog()` (12 SYNs → at most 5 PCBs in use; previously 13). |
| F9 | `os/kernel/sys/sys_socket.c` `op_socketpair()` | Resource leak: when the `out_fds` copyout faulted, both allocated sockets remained open internally, exhausting the 32-socket table after 16 failed calls. | Release both sockets and clear the fd slots on copyout failure. | Guest `socketpair slot table intact after copyout failures` (40 failing calls then a valid pair). |
| F10 | `os/kernel/sys/sys_socket.c` `NETCONF` / `NETROUTE` | Unprivileged users could rewrite the host IP configuration, add routes, or add ARP state through `socketcall` with no `suser()` gate. | Require UID 0 for `NETCONF` set and `NETROUTE` add; report `EPERM` otherwise. | Guest `unprivileged netconf/netroute rejected`. |

## Verification

Captured logs live in `tests/fuzz/evidence/`:

- `fuzz-suite.txt` — host fuzzers plus the 123-check guest suite.
- `validation.txt` — full host build/CTest (`47/47`) and provenance check.
- `null-inode-panic.txt` — serial output before and after the F2–F5 fixes.

Commands:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build --parallel
ctest --test-dir build --output-on-failure
sh tests/security/fuzz/run-qemu-fuzz-tests.sh
sh tests/kernel/run-qemu-security-tests.sh   # requires image; PASS
sh tools/verify-provenance.sh
```

Results:

- `ctest`: `100% tests passed out of 47` (includes `fuzz-net-stack`, `fuzz-svr4-elf`, `fuzz-svr4-ipc`).
- `run-qemu-fuzz-tests.sh`: `PASS kernel-fuzz-guest` (all guest PASS lines, no `FAIL`, no panic).
- `run-qemu-security-tests.sh`: `PASS kernel-security-guard`.
- `verify-provenance.sh`: `Provenance OK: 377 TUHS V7 + 888 V7/x86 = 1265 historical files verified.`

## Known limitations / still open

- V7/XENIX-style 14-character filename truncation is preserved (documented by the guest check `15-char component truncates to V7 14-char name`); changing it would alter the on-disk V7 format.
- Network fuzzing uses the portable host stack; the NE2000 driver ring buffer (`net_ne2k.c`) is hardware-driven and only exercised indirectly in QEMU.
- `poll()` with `nfds == 0` and a negative timeout still sleeps indefinitely as in POSIX; no test blocks on it.
- Supplementary groups, graphical login, and password lifecycle are tracked by Agent D on the same issue.
