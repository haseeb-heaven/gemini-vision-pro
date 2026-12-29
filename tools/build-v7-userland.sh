#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Build the V7 userland utilities installed on the ReUnix image.

set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT="$ROOT/build-x86"
OBJ="$OUT/user-obj"
CC="${CC:-clang}"
LD="${LD:-ld.lld}"
ELF2AOUT="$ROOT/build/elf2aout"

if [ ! -x "$ELF2AOUT" ]; then
    echo "Missing $ELF2AOUT (build host tools first: cmake --build build)" >&2
    exit 1
fi

mkdir -p "$OBJ"

# The POSIX sysroot headers (locale.h, langinfo.h, time.h) are needed by the
# locale and realtime library objects linked into the base runtime.
"$ROOT/tools/build-trueunix-sysroot.sh"

SYSOBJ="$OUT/sysroot-obj"

CFLAGS="-target i386-unknown-none-elf -march=i386 -m32 -std=c11 -Os -ffreestanding -fno-builtin -fno-stack-protector -fno-pic -fno-pie -nostdinc -Wall -Wextra -DREUNIX_V7_TARGET -I$ROOT/os/user/include -I$ROOT/os/user/libauth -I$ROOT/os/user/compat -I$ROOT/include"
SYSINC="$OUT/sysroot/usr/include"

${CC} -target i386-unknown-none-elf -m32 -c "$ROOT/os/user/v7_crt0.S" -o "$OBJ/v7_crt0.o"
${CC} -target i386-unknown-none-elf -m32 -c "$ROOT/os/user/v7_syscalls.S" -o "$OBJ/v7_syscalls.o"
${CC} ${CFLAGS} -c "$ROOT/os/user/v7_libc.c" -o "$OBJ/v7_libc.o"
${CC} -I"$SYSINC" ${CFLAGS} -c "$ROOT/os/user/v7_locale.c" -o "$OBJ/v7_locale.o"
${CC} -I"$SYSINC" ${CFLAGS} -c "$ROOT/os/user/v7_realtime.c" -o "$OBJ/v7_realtime.o"
${CC} ${CFLAGS} -c "$ROOT/os/user/v7_auth.c" -o "$OBJ/v7_auth.o"
RUNTIME_OBJS="$OBJ/v7_crt0.o $OBJ/v7_syscalls.o $OBJ/v7_libc.o $OBJ/v7_locale.o"
AUTH_OBJS="$RUNTIME_OBJS $OBJ/v7_auth.o"
POSIX_OBJS="$RUNTIME_OBJS $OBJ/v7_realtime.o $SYSOBJ/posix_shim.o $SYSOBJ/v7_posix_extra.o $SYSOBJ/v7_dl.o $SYSOBJ/v7_pthread.o $SYSOBJ/v7_threads.o $SYSOBJ/setjmp_i386.o"

for cmd in clear uname; do
    ${CC} ${CFLAGS} -c "$ROOT/os/user/cmd_${cmd}.c" -o "$OBJ/cmd_${cmd}.o"
    ${LD} -m elf_i386 -z norelro -T "$ROOT/os/user/linker.ld" -o "$OUT/${cmd}.elf" ${RUNTIME_OBJS} "$OBJ/cmd_${cmd}.o"
    "$ELF2AOUT" --magic 0407 "$OUT/${cmd}.elf" "$OUT/${cmd}"
done

for cmd in cut paste head tail fold expand unexpand fmt xargs dirname printenv strings seq printf id groups vmstat renice ps mk hoc cpio rmdir; do
    ${CC} ${CFLAGS} -c "$ROOT/user/commands/${cmd}.c" -o "$OBJ/cmd_${cmd}.o"
    ${LD} -m elf_i386 -z norelro -T "$ROOT/os/user/linker.ld" -o "$OUT/${cmd}.elf" ${RUNTIME_OBJS} "$OBJ/cmd_${cmd}.o"
    "$ELF2AOUT" --magic 0407 "$OUT/${cmd}.elf" "$OUT/${cmd}"
done

for cmd in useradd userdel login passwd getty logout; do
    ${CC} ${CFLAGS} -c "$ROOT/user/commands/${cmd}.c" -o "$OBJ/cmd_${cmd}.o"
    ${LD} -m elf_i386 -z norelro -T "$ROOT/os/user/linker.ld" -o "$OUT/${cmd}.elf" ${AUTH_OBJS} "$OBJ/cmd_${cmd}.o"
    "$ELF2AOUT" --magic 0407 "$OUT/${cmd}.elf" "$OUT/${cmd}"
done

${CC} ${CFLAGS} -I"$ROOT/userland/v10/include" -c "$ROOT/userland/v10/libtermlib/termlib.c" -o "$OBJ/v10_termlib.o"
${CC} ${CFLAGS} -I"$ROOT/userland/v10/include" -c "$ROOT/user/commands/tput.c" -o "$OBJ/cmd_tput.o"
${LD} -m elf_i386 -z norelro -T "$ROOT/os/user/linker.ld" -o "$OUT/tput.elf" ${RUNTIME_OBJS} "$OBJ/cmd_tput.o" "$OBJ/v10_termlib.o"
"$ELF2AOUT" --magic 0407 "$OUT/tput.elf" "$OUT/tput"

${CC} ${CFLAGS} -c "$ROOT/user/commands/compress/compress.c" -o "$OBJ/cmd_compress.o"
${LD} -m elf_i386 -z norelro -T "$ROOT/os/user/linker.ld" -o "$OUT/compress.elf" ${RUNTIME_OBJS} "$OBJ/cmd_compress.o"
"$ELF2AOUT" --magic 0407 "$OUT/compress.elf" "$OUT/compress"

${CC} ${CFLAGS} -c "$ROOT/os/user/cmd_elfhello.c" -o "$OBJ/cmd_elfhello.o"
${LD} -m elf_i386 -z norelro -T "$ROOT/os/user/linker.ld" -o "$OUT/elfhello" ${RUNTIME_OBJS} "$OBJ/cmd_elfhello.o"

${CC} ${CFLAGS} -c "$ROOT/os/user/cmd_mmaptest.c" -o "$OBJ/cmd_mmaptest.o"
${LD} -m elf_i386 -z norelro -T "$ROOT/os/user/linker.ld" -o "$OUT/mmaptest" ${RUNTIME_OBJS} "$OBJ/cmd_mmaptest.o"

${CC} ${CFLAGS} -c "$ROOT/os/user/cmd_socktest.c" -o "$OBJ/cmd_socktest.o"
${LD} -m elf_i386 -z norelro -T "$ROOT/os/user/linker.ld" -o "$OUT/socktest" ${RUNTIME_OBJS} "$OBJ/cmd_socktest.o"

${CC} ${CFLAGS} -c "$ROOT/os/user/cmd_polltest.c" -o "$OBJ/cmd_polltest.o"
${LD} -m elf_i386 -z norelro -T "$ROOT/os/user/linker.ld" -o "$OUT/polltest" ${RUNTIME_OBJS} "$OBJ/cmd_polltest.o"

${CC} ${CFLAGS} -c "$ROOT/os/user/cmd_ptytest.c" -o "$OBJ/cmd_ptytest.o"
${LD} -m elf_i386 -z norelro -T "$ROOT/os/user/linker.ld" -o "$OUT/ptytest" ${RUNTIME_OBJS} "$OBJ/cmd_ptytest.o"

${CC} ${CFLAGS} -c "$ROOT/os/user/v7_dl.c" -o "$OBJ/v7_dl.o"
${CC} -target i386-unknown-none-elf -march=i386 -m32 -std=c11 -Os -ffreestanding -fno-builtin -fno-stack-protector -fPIC -nostdinc -Wall -Wextra -I"$ROOT/os/user/include" -c "$ROOT/os/user/libutest.c" -o "$OBJ/libutest.o"
${LD} -m elf_i386 -z norelro -shared -soname libutest.so --hash-style=sysv -o "$OUT/libutest.so" "$OBJ/libutest.o"
${CC} ${CFLAGS} -c "$ROOT/os/user/cmd_dltest.c" -o "$OBJ/cmd_dltest.o"
${LD} -m elf_i386 -z norelro -T "$ROOT/os/user/linker.ld" -o "$OUT/dltest" ${RUNTIME_OBJS} "$OBJ/v7_dl.o" "$OBJ/cmd_dltest.o"

${CC} -target i386-unknown-none-elf -m32 -c "$ROOT/os/user/setjmp_i386.S" -o "$OBJ/setjmp_i386.o"
${CC} ${CFLAGS} -c "$ROOT/os/user/v7_pthread.c" -o "$OBJ/v7_pthread.o"
${CC} ${CFLAGS} -I"$ROOT/os/user/sysroot/include" -c "$ROOT/os/user/v7_threads.c" -o "$OBJ/v7_threads.o"
${CC} ${CFLAGS} -c "$ROOT/os/user/cmd_threadtest.c" -o "$OBJ/cmd_threadtest.o"
${LD} -m elf_i386 -z norelro -T "$ROOT/os/user/linker.ld" -o "$OUT/threadtest" ${RUNTIME_OBJS} "$OBJ/v7_pthread.o" "$OBJ/v7_threads.o" "$OBJ/setjmp_i386.o" "$OBJ/cmd_threadtest.o"

${CC} ${CFLAGS} -c "$ROOT/os/user/cmd_dbus_daemon.c" -o "$OBJ/cmd_dbus_daemon.o"
${LD} -m elf_i386 -z norelro -T "$ROOT/os/user/linker.ld" -o "$OUT/dbus-daemon" ${RUNTIME_OBJS} "$OBJ/cmd_dbus_daemon.o"

${CC} ${CFLAGS} -c "$ROOT/os/user/cmd_dbustest.c" -o "$OBJ/cmd_dbustest.o"
${LD} -m elf_i386 -z norelro -T "$ROOT/os/user/linker.ld" -o "$OUT/dbustest" ${RUNTIME_OBJS} "$OBJ/cmd_dbustest.o"

${CC} ${CFLAGS} -c "$ROOT/os/user/cmd_upkg.c" -o "$OBJ/cmd_upkg.o"
${LD} -m elf_i386 -z norelro -T "$ROOT/os/user/linker.ld" -o "$OUT/upkg" ${RUNTIME_OBJS} "$OBJ/cmd_upkg.o"

${CC} ${CFLAGS} -c "$ROOT/os/user/cmd_usvc.c" -o "$OBJ/cmd_usvc.o"
${LD} -m elf_i386 -z norelro -T "$ROOT/os/user/linker.ld" -o "$OUT/usvc" ${RUNTIME_OBJS} "$OBJ/cmd_usvc.o"

for cmd in ulimit audioctl w5probe devmgr poweroff lpr lpq lprm lpd syslogd logger mountmgr svctest; do
    ${CC} ${CFLAGS} -c "$ROOT/os/user/cmd_${cmd}.c" -o "$OBJ/cmd_${cmd}.o"
    ${LD} -m elf_i386 -z norelro -T "$ROOT/os/user/linker.ld" -o "$OUT/${cmd}" ${RUNTIME_OBJS} "$OBJ/cmd_${cmd}.o"
done

${CC} -target i386-unknown-none-elf -m32 -c "$ROOT/os/user/ldso_crt0.S" -o "$OBJ/ldso_crt0.o"
${CC} ${CFLAGS} -c "$ROOT/os/user/ldso.c" -o "$OBJ/ldso.o"
${LD} -m elf_i386 -z norelro -T "$ROOT/os/user/ldso.ld" -o "$OUT/ld.so.1" "$OBJ/ldso_crt0.o" "$OBJ/ldso.o" "$OBJ/v7_dl.o" "$OBJ/v7_syscalls.o" "$OBJ/v7_libc.o" "$OBJ/v7_locale.o"

${CC} ${CFLAGS} -c "$ROOT/os/user/cmd_dyntest.c" -o "$OBJ/cmd_dyntest.o"
${LD} -m elf_i386 -z norelro -T "$ROOT/os/user/linker.ld" --dynamic-linker=/usr/lib/ld.so.1 -o "$OUT/dyntest" ${RUNTIME_OBJS} "$OBJ/cmd_dyntest.o" "$OUT/libutest.so"

${CC} ${CFLAGS} -c "$ROOT/os/user/cmd_xorg.c" -o "$OBJ/cmd_xorg.o"
${CC} ${CFLAGS} -c "$ROOT/os/user/x11_server.c" -o "$OBJ/x11_server.o"
${CC} ${CFLAGS} -c "$ROOT/os/user/x11_wm.c" -o "$OBJ/x11_wm.o"
${CC} ${CFLAGS} -c "$ROOT/os/user/x11_draw.c" -o "$OBJ/x11_draw.o"
${LD} -m elf_i386 -z norelro -T "$ROOT/os/user/linker.ld" -o "$OUT/Xorg" ${POSIX_OBJS} "$OBJ/cmd_xorg.o" "$OBJ/x11_server.o" "$OBJ/x11_wm.o" "$OBJ/x11_draw.o"
${CC} ${CFLAGS} -c "$ROOT/os/user/cmd_xwatch.c" -o "$OBJ/cmd_xwatch.o"
${LD} -m elf_i386 -z norelro -T "$ROOT/os/user/linker.ld" -o "$OUT/xwatch" ${RUNTIME_OBJS} "$OBJ/cmd_xwatch.o"

# ReUnix POSIX shell installed as /bin/sh on the modern layer; the preserved
# historical V7 Bourne shell remains available as /bin/v7sh.
${CC} ${CFLAGS} -c "$ROOT/user/commands/posixsh.c" -o "$OBJ/cmd_posixsh.o"
${LD} -m elf_i386 -z norelro -T "$ROOT/os/user/linker.ld" -o "$OUT/posixsh.elf" ${RUNTIME_OBJS} "$OBJ/cmd_posixsh.o"
"$ELF2AOUT" --magic 0407 "$OUT/posixsh.elf" "$OUT/posixsh"

ls -la "$OUT/clear" "$OUT/uname" "$OUT/compress" "$OUT/elfhello" "$OUT/mmaptest" "$OUT/socktest" "$OUT/polltest" "$OUT/ptytest" "$OUT/libutest.so" "$OUT/dltest" "$OUT/threadtest" "$OUT/dbus-daemon" "$OUT/dbustest" "$OUT/upkg" "$OUT/usvc" "$OUT/ld.so.1" "$OUT/dyntest" "$OUT/Xorg" "$OUT/xwatch" "$OUT/w5probe" "$OUT/devmgr" "$OUT/audioctl" "$OUT/ulimit" "$OUT/poweroff"

# Build the networking userland tools on top of the POSIX/SVR4 sysroot.
for cmd in env locale getconf mkfifo grep od cat cp mv mkdir touch; do
    ${CC} -I"$SYSINC" ${CFLAGS} -c "$ROOT/user/commands/${cmd}.c" -o "$OBJ/cmd_${cmd}.o"
    ${LD} -m elf_i386 -z norelro -T "$ROOT/os/user/linker.ld" -o "$OUT/${cmd}.elf" ${POSIX_OBJS} "$OBJ/cmd_${cmd}.o"
    "$ELF2AOUT" --magic 0407 "$OUT/${cmd}.elf" "$OUT/${cmd}"
done
for tool in ifconfig ping netstat arp route nettest netcfg ntpdate nslookup dhclient; do
    "$OUT/sysroot/bin/i386-trueunix-cc" -I"$ROOT/os/user/include" -Wall -Wextra \
        -o "$OUT/$tool" "$ROOT/os/user/cmd_${tool}.c"
done
