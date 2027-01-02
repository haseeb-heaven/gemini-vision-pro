#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Normal-boot guest input test (AT&T UnixWare 1.0 / SVR4.2, 32-bit x86):
# drive the shipped MATE desktop image through QEMU monitor PS/2 input and
# prove the pointer moves, a click opens a menu, focus follows a click and
# typed keys arrive in the focused window.
set -eu

ROOT=$(unset CDPATH; cd -- "$(dirname -- "$0")/../.." && pwd)
WORK="${REUNIX_MATE_INPUT_WORK:-$ROOT/build-x86/svr4/guest-mate-input}"
IMAGE="${REUNIX_MATE_INPUT_IMAGE:-$ROOT/build-x86/svr4/guest-mate-normal-boot/reunix-sysv-mate-1.0.img}"
SHOT="${REUNIX_MATE_INPUT_SHOT:-$WORK/mate-input.png}"
TFTP="${REUNIX_MATE_INPUT_TFTP:-$WORK/tftp}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4795}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26715}"
SYSROOT="${REUNIX_SYSROOT:-$ROOT/build-x86/sysroot-s4}"

mkdir -p "$WORK" "$TFTP"
if [ ! -f "$IMAGE" ]; then
    echo "== building ReUnix MATE 1.0 image"
    REUNIX_MATE_IMAGE_OUT="$(dirname "$IMAGE")" \
    REUNIX_MATE_MON_PORT=4796 REUNIX_MATE_TELNET_PORT=26716 \
        sh "$ROOT/tools/sysv/mate/build-mate-image.sh" --no-iso >&2 || {
        echo "FAIL image build failed" >&2
        exit 1
    }
fi

if [ ! -f "$ROOT/build-x86/svr4/x11-input-probe" ]; then
    sh "$ROOT/tools/w3/build-svr4-x11.sh" >/dev/null 2>&1
    CC="clang"
    CFLAGS="-target i386-unknown-none-elf -march=i486 -m32 -ffreestanding -fno-builtin -fno-stack-protector -fno-pic -fno-pie -nostdinc -DREUNIX_SVR4 -I$SYSROOT/usr/include -I$ROOT/os/user/include -I$ROOT/os/user -I$ROOT/include"
    LIBS="$SYSROOT/usr/lib/libpthread.a $SYSROOT/usr/lib/libdl.a $SYSROOT/usr/lib/libc.a"
    OBJ=$(mktemp -d)
    $CC $CFLAGS -c "$ROOT/os/user/v7_crt0.S" -o "$OBJ/crt0.o"
    $CC $CFLAGS -std=c11 -Os -c "$ROOT/tests/sysv/x11-input-probe.c" -o "$OBJ/probe.o" 2>/dev/null
    ld.lld -m elf_i386 -z norelro -T "$ROOT/os/user/svr4/svr4.ld" \
        -o "$ROOT/build-x86/svr4/x11-input-probe" "$OBJ/crt0.o" "$OBJ/probe.o" \
        "$SYSROOT/usr/lib/libX11.a" $LIBS
    rm -rf "$OBJ"
fi
cp "$ROOT/build-x86/svr4/x11-input-probe" "$TFTP/x11-input-probe"

python3 "$ROOT/tests/sysv/mate-boot-input-probe.py" \
    --image "$IMAGE" --work "$WORK" --tftp "$TFTP" --shot "$SHOT" \
    --mon-port "$MON_PORT" --telnet-port "$TELNET_PORT"
