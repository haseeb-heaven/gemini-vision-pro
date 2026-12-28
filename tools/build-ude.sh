#!/bin/sh
# shellcheck disable=SC2086
# ReUnix project code; not part of original Research Unix V7.
# Build the IA-32 V7/x86 UDE desktop binary -> build-x86/ude (a.out magic 0407).

set -eu

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${ROOT_DIR}/build-x86"
OBJ_DIR="${OUT_DIR}/ude-obj"

CC="${CC:-clang}"
LD="${LD:-/opt/homebrew/opt/llvm/bin/ld.lld}"
if [ ! -x "${LD}" ]; then
    LD="ld.lld"
fi

ELF2AOUT="${ROOT_DIR}/build/elf2aout"
if [ ! -x "${ELF2AOUT}" ]; then
    echo "Missing ${ELF2AOUT}. Build host tools first (cmake --build build)." >&2
    exit 1
fi

mkdir -p "${OBJ_DIR}"

CFLAGS="-target i386-unknown-none-elf -march=i386 -m32 -std=c11 -Os -ffreestanding -fno-builtin -fno-stack-protector -fno-pic -fno-pie -nostdinc -Wall -Wextra -DREUNIX_V7_TARGET -I${ROOT_DIR}/os/user/include -I${ROOT_DIR}/os/user/libauth -I${ROOT_DIR}/os/user/compat -I${ROOT_DIR}/gui/ude/include -I${ROOT_DIR}/system-monitor/include -I${ROOT_DIR}/include -I${ROOT_DIR}/userland/v10/include -I${ROOT_DIR}/vendor/third_party/nuklear -DUDE_NUKLEAR_AVAILABLE -Wno-gnu-offsetof-extensions -Wno-c23-extensions -Wno-incompatible-pointer-types-discards-qualifiers -Wno-unused-function -Wno-unused-but-set-variable -Wno-macro-redefined"

AS_SRCS="
os/user/v7_crt0.S
os/user/v7_syscalls.S
"

C_SRCS="
os/user/v7_libc.c
os/user/v7_locale.c
userland/v10/libtermlib/termlib.c
userland/v10/libcurses/curses.c
os/user/ude_main.c
os/user/v7_auth.c
gui/ude/UApps.c
gui/ude/USnake.c
gui/ude/UAppsExtra.c
gui/ude/menu.c
gui/ude/accounts.c
gui/ude/UGames.c
gui/ude/catalog.c
gui/ude/kde.c
gui/ude/compositor.c
gui/ude/cursor.c
gui/ude/desktop.c
gui/ude/devices.c
gui/ude/font.c
gui/ude/style.c
gui/ude/UEditor.c
gui/ude/fb.c
gui/ude/fileman.c
gui/ude/UFiles.c
gui/ude/settings.c
gui/ude/vi_mode.c
gui/ude/icons.c
gui/ude/input.c
gui/ude/monitor.c
gui/ude/notification.c
gui/ude/platform_v7.c
gui/ude/search.c
gui/ude/session.c
gui/ude/shortcut.c
gui/ude/terminal.c
gui/ude/UTerminal.c
gui/ude/theme.c
gui/ude/utrash.c
gui/ude/ude_nuklear.c
gui/ude/widgets.c
gui/ude/wm.c
system-monitor/core/monitor.c
system-monitor/core/sampler.c
system-monitor/core/process.c
system-monitor/core/cpu.c
system-monitor/core/memory.c
system-monitor/core/storage.c
system-monitor/core/network.c
system-monitor/core/system_info.c
system-monitor/backends/unix_kernel.c
system-monitor/backends/process_backend.c
system-monitor/backends/memory_backend.c
system-monitor/backends/storage_backend.c
system-monitor/backends/network_backend.c
system-monitor/ui/dashboard.c
system-monitor/ui/process_view.c
system-monitor/ui/cpu_view.c
system-monitor/ui/memory_view.c
system-monitor/ui/storage_view.c
system-monitor/ui/network_view.c
system-monitor/ui/graphs.c
"

OBJS=""
for src in ${AS_SRCS}; do
    obj="${OBJ_DIR}/$(echo "${src}" | tr '/' '_').o"
    ${CC} -target i386-unknown-none-elf -m32 -c "${ROOT_DIR}/${src}" -o "${obj}"
    OBJS="${OBJS} ${obj}"
done

for src in ${C_SRCS}; do
    obj="${OBJ_DIR}/$(echo "${src}" | tr '/' '_').o"
    EXTRA=""
    case "${src}" in *v7_locale.c|*v7_realtime.c) EXTRA="-I${ROOT_DIR}/os/user/sysroot/include" ;; esac
    ${CC} ${CFLAGS} ${EXTRA} -c "${ROOT_DIR}/${src}" -o "${obj}"
    OBJS="${OBJS} ${obj}"
done

${LD} -m elf_i386 -z norelro -T "${ROOT_DIR}/os/user/linker.ld" -o "${OUT_DIR}/ude.elf" ${OBJS}
"${ELF2AOUT}" --magic 0407 "${OUT_DIR}/ude.elf" "${OUT_DIR}/ude"
ls -la "${OUT_DIR}/ude"
