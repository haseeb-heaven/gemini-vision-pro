#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Cross-build the W3 SVR4.2 (AT&T System V Release 4.2 / UnixWare 1.0) ABI probe:
# the ReUnix C11 userland linked against the SVR4 syscall backend
# (os/user/svr4/s4_syscalls.S) with the SVR4 ELF layout (os/user/svr4/svr4.ld).
#
# usage: tools/w3/build-svr4-probe.sh [output-elf] [output-dir-for-tftp]
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="${1:-$ROOT/build-x86/svr4/probe}"
TFTP_DIR="${2:-}"

sh "$ROOT/tools/build-trueunix-sysroot.sh" > /dev/null
SYSROOT="${REUNIX_SYSROOT:-$ROOT/build-x86/sysroot}"
OBJ=$(mktemp -d)
trap 'rm -rf "$OBJ"' EXIT
CFLAGS="-target i386-unknown-none-elf -march=i486 -m32 -ffreestanding -fno-builtin -fno-stack-protector -fno-pic -fno-pie -nostdinc -I$SYSROOT/usr/include -I$ROOT/os/user/include"

clang $CFLAGS -c "$ROOT/os/user/v7_crt0.S" -o "$OBJ/crt0.o"
clang $CFLAGS -c "$ROOT/os/user/svr4/s4_syscalls.S" -o "$OBJ/s4_syscalls.o"
clang $CFLAGS -std=c11 -Os -c "$ROOT/os/user/v7_libc.c" -o "$OBJ/v7_libc.o"
clang $CFLAGS -std=c11 -Os -c "$ROOT/os/user/v7_locale.c" -o "$OBJ/v7_locale.o"
clang $CFLAGS -std=c11 -Os -c "$ROOT/os/user/posix_shim.c" -o "$OBJ/posix_shim.o"
clang $CFLAGS -std=c11 -Os -c "$ROOT/os/user/v7_dl.c" -o "$OBJ/v7_dl.o"
clang $CFLAGS -std=c11 -Os -c "$ROOT/os/user/v7_pthread.c" -o "$OBJ/v7_pthread.o"
clang $CFLAGS -std=c11 -Os -c "$ROOT/os/user/cmd_w3_s4_probe.c" -o "$OBJ/probe.o"

mkdir -p "$(dirname "$OUT")"
ld.lld -m elf_i386 -z norelro -T "$ROOT/os/user/svr4/svr4.ld" -o "$OUT" \
    "$OBJ/crt0.o" "$OBJ/probe.o" "$OBJ/v7_libc.o" "$OBJ/v7_locale.o" "$OBJ/posix_shim.o" \
    "$OBJ/v7_dl.o" "$OBJ/v7_pthread.o" "$OBJ/s4_syscalls.o"
echo "built $OUT"
if [ -n "$TFTP_DIR" ]; then
    mkdir -p "$TFTP_DIR"
    cp "$OUT" "$TFTP_DIR/probe"
    echo "staged $TFTP_DIR/probe"
fi
