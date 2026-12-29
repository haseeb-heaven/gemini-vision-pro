#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Build the S4 (AT&T SVR4.2 / UnixWare 1.0) X11 server, wire-protocol client
# and TLI socket probes against the S4 sysroot, and optionally stage them for
# guest TFTP runs.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="${REUNIX_SVR4_OUT:-$ROOT/build-x86/svr4}"
TFTP_DIR="${1:-}"

sh "$ROOT/tools/w3/build-svr4-sysroot.sh" > /dev/null
SYSROOT="$ROOT/build-x86/sysroot-s4"
OBJ=$(mktemp -d)
trap 'rm -rf "$OBJ"' EXIT

CFLAGS="-target i386-unknown-none-elf -march=i486 -m32 -ffreestanding -fno-builtin -fno-stack-protector -fno-pic -fno-pie -nostdinc -DREUNIX_SVR4 -I$SYSROOT/usr/include -I$ROOT/os/user/include -I$ROOT/os/user -I$ROOT/include"
LIBS="$SYSROOT/usr/lib/libpthread.a $SYSROOT/usr/lib/libdl.a $SYSROOT/usr/lib/libc.a"

clang $CFLAGS -c "$ROOT/os/user/v7_crt0.S" -o "$OBJ/crt0.o"
for unit in x11_server x11_wm x11_draw cmd_xorg cmd_x11wire cmd_w3_s4sockd cmd_w3_s4sockc; do
    clang $CFLAGS -std=c11 -Os -c "$ROOT/os/user/$unit.c" -o "$OBJ/$unit.o" 2>/dev/null || \
        clang $CFLAGS -std=c11 -Os -c "$ROOT/os/user/$unit.c" -o "$OBJ/$unit.o"
done
clang $CFLAGS -std=c11 -Os -c "$ROOT/os/user/svr4/s4_vbe_present.c" -o "$OBJ/s4_vbe_present.o"
clang $CFLAGS -std=c11 -Os -c "$ROOT/os/user/svr4/s4_ps2_input.c" -o "$OBJ/s4_ps2_input.o"
clang $CFLAGS -std=c11 -Os -c "$ROOT/tests/sysv/x11-surface-probe.c" -o "$OBJ/x11surface.o"
clang $CFLAGS -std=c11 -Os -c "$ROOT/tests/sysv/marco-wm-probe.c" -o "$OBJ/marcoprobe.o"
clang $CFLAGS -std=c11 -Os -c "$ROOT/tests/sysv/catbig.c" -o "$OBJ/catbig.o"
clang $CFLAGS -c "$ROOT/os/user/svr4/s4_vbe_sysi86.S" -o "$OBJ/s4_vbe_sysi86.o"

build_one() {
    name="$1"; shift
    ld.lld -m elf_i386 -z norelro -T "$ROOT/os/user/svr4/svr4.ld" \
        -o "$OUT/$name" "$OBJ/crt0.o" "$@" $LIBS
}

mkdir -p "$OUT"
build_one Xorg "$OBJ/cmd_xorg.o" "$OBJ/x11_server.o" "$OBJ/x11_wm.o" "$OBJ/x11_draw.o" \
    "$OBJ/s4_vbe_present.o" "$OBJ/s4_ps2_input.o" "$OBJ/s4_vbe_sysi86.o"
build_one x11wire "$OBJ/cmd_x11wire.o"
build_one x11surface "$OBJ/x11surface.o" "$SYSROOT/usr/lib/libX11.a"
build_one marco-wm-probe "$OBJ/marcoprobe.o" "$SYSROOT/usr/lib/libX11.a"
build_one catbig "$OBJ/catbig.o"
build_one w3s4sockd "$OBJ/cmd_w3_s4sockd.o"
build_one w3s4sockc "$OBJ/cmd_w3_s4sockc.o"

if [ -n "$TFTP_DIR" ]; then
    mkdir -p "$TFTP_DIR"
    for f in Xorg x11wire x11surface marco-wm-probe catbig w3s4sockd w3s4sockc; do
        cp "$OUT/$f" "$TFTP_DIR/$f"
    done
fi
echo "built S4 Xorg, x11wire and TLI socket probes in $OUT"
