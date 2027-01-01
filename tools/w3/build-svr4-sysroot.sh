#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Build the AT&T SVR4.2 (UnixWare 1.0) variant of the ReUnix C11 cross sysroot:
# a copy of the standard sysroot whose libc.a uses the SVR4 syscall backend
# (os/user/svr4/s4_syscalls.S) and whose linker script is the SVR4 ELF layout
# (os/user/svr4/svr4.ld).  Point the cross tools at it with
#   REUNIX_SYSROOT=$ROOT/build-x86/sysroot-s4
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
sh "$ROOT/tools/build-trueunix-sysroot.sh" > /dev/null
SYSROOT="$ROOT/build-x86/sysroot"
S4="$ROOT/build-x86/sysroot-s4"
AR_BIN="${AR:-llvm-ar}"
command -v "$AR_BIN" >/dev/null 2>&1 || AR_BIN=ar

rm -rf "$S4"
cp -R "$SYSROOT" "$S4"
cp "$ROOT/os/user/svr4/svr4.ld" "$S4/usr/lib/linker.ld"
clang -target i386-unknown-none-elf -march=i486 -m32 -c "$ROOT/os/user/svr4/s4_syscalls.S" -o "$S4/usr/lib/s4_syscalls.o" 2>/dev/null
clang -target i386-unknown-none-elf -march=i386 -m32 -std=c11 -Os -ffreestanding -fno-builtin -fno-stack-protector -fno-pic -fno-pie -nostdinc -Wall -Wextra -I"$S4/usr/include" -I"$ROOT/os/user/include" -I"$ROOT/include" -c "$ROOT/os/user/svr4/s4_tli_sockets.c" -o "$S4/usr/lib/s4_tli_sockets.o"
clang -target i386-unknown-none-elf -march=i386 -m32 -std=c11 -Os -ffreestanding -fno-builtin -fno-stack-protector -fno-pic -fno-pie -nostdinc -Wall -Wextra -I"$S4/usr/include" -I"$ROOT/os/user/include" -I"$ROOT/include" -c "$ROOT/os/user/svr4/s4_mmap.c" -o "$S4/usr/lib/s4_mmap.o"
clang -target i386-unknown-none-elf -march=i386 -m32 -std=c11 -Os -ffreestanding -fno-builtin -fno-stack-protector -fno-pic -fno-pie -nostdinc -Wall -Wextra -DREUNIX_SVR4 -I"$S4/usr/include" -I"$ROOT/os/user/include" -I"$ROOT/include" -c "$ROOT/os/user/posix_shim.c" -o "$S4/usr/lib/s4_posix_shim.o"
clang -target i386-unknown-none-elf -march=i386 -m32 -std=c11 -Os -ffreestanding -fno-builtin -fno-stack-protector -fno-pic -fno-pie -nostdinc -Wall -Wextra -DREUNIX_SVR4 -I"$S4/usr/include" -I"$ROOT/os/user/include" -I"$ROOT/include" -c "$ROOT/os/user/v7_realtime.c" -o "$S4/usr/lib/s4_realtime.o"
clang -target i386-unknown-none-elf -march=i386 -m32 -std=c11 -Os -ffreestanding -fno-builtin -fno-stack-protector -fno-pic -fno-pie -nostdinc -Wall -Wextra -DREUNIX_SVR4 -I"$S4/usr/include" -I"$ROOT/os/user/include" -I"$ROOT/include" -c "$ROOT/os/user/v7_libc.c" -o "$S4/usr/lib/s4_v7_libc.o"
clang -target i386-unknown-none-elf -march=i386 -m32 -std=c11 -Os -ffreestanding -fno-builtin -fno-stack-protector -fno-pic -fno-pie -nostdinc -Wall -Wextra -DREUNIX_SVR4 -I"$S4/usr/include" -I"$ROOT/os/user/include" -I"$ROOT/include" -c "$ROOT/os/user/svr4/s4_crash.c" -o "$S4/usr/lib/s4_crash.o"
"$AR_BIN" d "$S4/usr/lib/libc.a" v7_syscalls.o posix_shim.o v7_realtime.o v7_libc.o
"$AR_BIN" rcs "$S4/usr/lib/libc.a" "$S4/usr/lib/s4_syscalls.o" "$S4/usr/lib/s4_tli_sockets.o" "$S4/usr/lib/s4_mmap.o" "$S4/usr/lib/s4_posix_shim.o" "$S4/usr/lib/s4_realtime.o" "$S4/usr/lib/s4_v7_libc.o" "$S4/usr/lib/s4_crash.o"
echo "Built ReUnix SVR4.2 IA-32 sysroot: $S4"
