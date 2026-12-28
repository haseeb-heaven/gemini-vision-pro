#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Build the integrated Research Unix V10 userland commands for the IA-32
# ReUnix kernel. The pristine upstream sources live in vendor/research-unix-v10/
# (fetched from the pinned snapshot by tools/fetch-v10-source.sh) and are
# compiled unmodified with the V7-era C runtime.

set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT="$ROOT/build-x86"
OBJ="$OUT/v10-obj"
SRC="$ROOT/vendor/research-unix-v10/v10/cmd"
ELF2AOUT="$ROOT/build/elf2aout"

if [ ! -x "$ELF2AOUT" ]; then
    echo "Missing $ELF2AOUT (build host tools first: cmake --build build)" >&2
    exit 1
fi
if [ ! -d "$SRC" ]; then
    echo "Missing vendored V10 sources: $SRC (run tools/fetch-v10-source.sh)" >&2
    exit 1
fi

CC="${CC:-clang}"
LD="${LD:-ld.lld}"
mkdir -p "$OBJ" "$OUT/v10-bin"

CFLAGS="-target i386-unknown-none-elf -march=i386 -m32 -std=gnu89 -Os -ffreestanding -fno-builtin -fno-stack-protector -fno-pic -fno-pie -nostdinc -Wno-implicit-function-declaration -Wno-implicit-int -Wno-int-conversion -Wno-incompatible-function-pointer-types -Wno-return-mismatch -Wno-deprecated-non-prototype -Wno-parentheses -DREUNIX_V7_TARGET -I$ROOT/os/user/include -I$ROOT/os/user/compat -I$ROOT/vendor/research-unix-v10/v10/include-v10"

RUNTIME_OBJS="$OBJ/runtime_crt0.o $OBJ/runtime_syscalls.o $OBJ/runtime_libc.o $OUT/sysroot-obj/v7_locale.o $OUT/sysroot-obj/v7_realtime.o $OUT/sysroot-obj/posix_shim.o $OUT/sysroot-obj/v7_posix_extra.o $OBJ/runtime_v10_shim.o $OUT/sysroot-obj/v7_dl.o $OUT/sysroot-obj/v7_pthread.o $OUT/sysroot-obj/v7_threads.o $OUT/sysroot-obj/setjmp_i386.o"
if [ ! -f "$OBJ/runtime_crt0.o" ] || [ ! -f "$OBJ/runtime_syscalls.o" ] || [ ! -f "$OBJ/runtime_libc.o" ]; then
    ${CC} -target i386-unknown-none-elf -m32 -c "$ROOT/os/user/v7_crt0.S" -o "$OBJ/runtime_crt0.o"
    ${CC} -target i386-unknown-none-elf -m32 -c "$ROOT/os/user/v7_syscalls.S" -o "$OBJ/runtime_syscalls.o"
    ${CC} ${CFLAGS} -c "$ROOT/os/user/v7_libc.c" -o "$OBJ/runtime_libc.o"
fi
if [ ! -f "$OBJ/runtime_v10_shim.o" ]; then
    ${CC} ${CFLAGS} -c "$ROOT/os/user/v10_userland_shim.c" -o "$OBJ/runtime_v10_shim.o"
fi
if [ ! -f "$OUT/sysroot-obj/v7_threads.o" ]; then
    "$ROOT/tools/build-trueunix-sysroot.sh" >/dev/null
fi
if [ ! -f "$OUT/sysroot-obj/posix_shim.o" ]; then
    "$ROOT/tools/build-trueunix-sysroot.sh" >/dev/null
fi

V10_CMDS="basename cal cat cmp col comm ctags dd echo false fgrep fold getopt head ln look mkdir mknod nice number od paste printenv printf pwd random rev rmdir sleep sync tee touch tr true tty unexpand uniq uuencode wc xargs yes"

BUILT=0
for cmd in $V10_CMDS; do
    src="$SRC/${cmd}.c"
    if [ ! -f "$src" ]; then
        echo "error: missing V10 source $src" >&2
        exit 1
    fi
    ${CC} ${CFLAGS} -c "$src" -o "$OBJ/${cmd}.o"
    ${LD} -m elf_i386 -z norelro --allow-multiple-definition -T "$ROOT/os/user/linker.ld" -o "$OBJ/${cmd}.elf" ${RUNTIME_OBJS} "$OBJ/${cmd}.o"
    "$ELF2AOUT" --magic 0407 "$OBJ/${cmd}.elf" "$OUT/v10-bin/${cmd}"
    BUILT=$((BUILT + 1))
done

echo "Built $BUILT Research Unix V10 userland commands into $OUT/v10-bin"
