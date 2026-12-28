#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Scripted QEMU test for the V7 shell, V10-inspired commands, dev tools and libc.

set -eu

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
VERSION_NUM="$(sed -n '1s/-[^-]*$//p' "${ROOT_DIR}/VERSION" | tr -d '[:space:]')"
IMAGE="${ROOT_DIR}/build-x86/reunix-${VERSION_NUM}-x86.img"
V7FS="${ROOT_DIR}/build/v7fs_tool"
ELF2AOUT="${ROOT_DIR}/build/elf2aout"
OBJ_DIR="${ROOT_DIR}/build-x86/user-obj"
TIMEOUT="${REUNIX_USERLAND_QEMU_TIMEOUT:-90}"
WORK_DIR="$(mktemp -d)"

cleanup() {
    rm -rf "${WORK_DIR}"
}
trap cleanup EXIT

for tool in clang ld.lld qemu-system-i386; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "missing ${tool}" >&2
        exit 2
    fi
done
if [ ! -x "${V7FS}" ] || [ ! -x "${ELF2AOUT}" ]; then
    echo "build the host tools first: cmake -S . -B build && cmake --build build" >&2
    exit 2
fi
if [ ! -f "${IMAGE}" ]; then
    echo "build the image first: tools/build-reunix-image.sh" >&2
    exit 2
fi
if [ ! -f "${OBJ_DIR}/v7_libc.o" ]; then
    "${ROOT_DIR}/tools/build-v7-userland.sh"
fi

clang -target i386-unknown-none-elf -march=i386 -m32 -std=c11 -Os -ffreestanding \
    -fno-builtin -fno-stack-protector -fno-pic -fno-pie -nostdinc -Wall -Wextra \
    -DREUNIX_V7_TARGET -I"${ROOT_DIR}/os/user/include" -I"${ROOT_DIR}/include" \
    -c "${ROOT_DIR}/tests/userland/test_libc.c" -o "${WORK_DIR}/test_libc.o"
ld.lld -m elf_i386 -z norelro -T "${ROOT_DIR}/os/user/linker.ld" -o "${WORK_DIR}/test_libc.elf" \
    "${OBJ_DIR}/v7_crt0.o" "${OBJ_DIR}/v7_syscalls.o" \
    "${OBJ_DIR}/v7_libc.o" "${OBJ_DIR}/v7_locale.o" "${WORK_DIR}/test_libc.o"
"${ELF2AOUT}" --magic 0407 "${WORK_DIR}/test_libc.elf" "${WORK_DIR}/libc_test"

cp "${IMAGE}" "${WORK_DIR}/test.img"
"${V7FS}" put "${WORK_DIR}/test.img" a "${WORK_DIR}/libc_test" /bin/libc_test 0755
"${V7FS}" put "${WORK_DIR}/test.img" a "${ROOT_DIR}/tests/userland/guest-userland-tests.sh" \
    /utests.sh 0755
"${V7FS}" mknod "${WORK_DIR}/test.img" a /dev/sr0 020666 3 0
cat > "${WORK_DIR}/profile" <<'EOF'
PATH=/usr/bin:/bin
export PATH
HOME=/
export HOME
/etc/mount /dev/hd0e /usr >/dev/null 2>&1
exec /bin/sh /utests.sh < /dev/sr0 > /dev/sr0 2>&1
EOF
"${V7FS}" put "${WORK_DIR}/test.img" a "${WORK_DIR}/profile" /.profile 0755

LOG="${WORK_DIR}/serial.log"
timeout "${TIMEOUT}" qemu-system-i386 -M pc -m 1024 -rtc base=utc \
    -drive file="${WORK_DIR}/test.img",format=raw,media=disk \
    -nic none -vga std -display none -serial stdio -monitor none \
    > "${LOG}" 2>&1 || true

if ! grep -q "=== USERLAND_GUEST_END ===" "${LOG}"; then
    echo "FAIL userland-qemu: guest script did not finish" >&2
    tr -d '\000' < "${LOG}" | tail -40 >&2
    exit 1
fi
if grep -q "FAIL-" "${LOG}"; then
    echo "FAIL userland-qemu" >&2
    tr -d '\000' < "${LOG}" | grep "FAIL-" >&2
    tr -d '\000' < "${LOG}" | tail -20 >&2
    exit 1
fi
for marker in PASS-shell-pipeline PASS-shell-redirection PASS-shell-backquote \
    PASS-shell-exit-status PASS-shell-sh-c PASS-ed-edit PASS-v7-cp-mv-cat PASS-v7-ls \
    PASS-v7-wc PASS-v7-sort PASS-v7-grep PASS-v7-sed PASS-v7-date \
    PASS-head-n PASS-tail-n PASS-tail-c \
    PASS-cut-f PASS-xargs-i PASS-seq-w PASS-printf-flags PASS-tput-clear \
    PASS-tput-cup PASS-compress PASS-zcat-alias PASS-cpio-t PASS-mk PASS-hoc \
    PASS-strings PASS-useradd PASS-userdel PASS-libc-summary PASS-elf32-exec \
    PASS-dev-cc PASS-dev-make PASS-cat-u PASS-cp-f PASS-mv-f PASS-mkdir-p \
    PASS-mkfifo-m PASS-touch-c; do
    if ! grep -q "${marker}" "${LOG}"; then
        echo "FAIL userland-qemu: missing ${marker}" >&2
        tr -d '\000' < "${LOG}" | tail -20 >&2
        exit 1
    fi
done

echo "PASS userland-qemu"
exit 0
