#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Run the guest kernel-core regression checks in QEMU:
# exception-to-signal mapping, signal delivery, syscall errors, nofault copy
# failure handling, and byte-exact copyin/copyout for the 6-byte tty struct.

set -eu

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
VERSION_NUM="$(sed -n '1s/-[^-]*$//p' "${ROOT_DIR}/VERSION" | tr -d '[:space:]')"
IMAGE="${ROOT_DIR}/build-x86/reunix-${VERSION_NUM}-x86.img"
V7FS="${ROOT_DIR}/build/v7fs_tool"
ELF2AOUT="${ROOT_DIR}/build/elf2aout"
OBJ_DIR="${ROOT_DIR}/build-x86/user-obj"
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
if [ ! -f "${OBJ_DIR}/v7_libc.o" "${OBJ_DIR}/v7_locale.o" ]; then
    "${ROOT_DIR}/tools/build-v7-userland.sh"
fi

set -- -target i386-unknown-none-elf -march=i386 -m32 -std=c11 -Os -ffreestanding \
    -fno-builtin -fno-stack-protector -fno-pic -fno-pie -nostdinc -Wall -Wextra \
    -DREUNIX_V7_TARGET -I"${ROOT_DIR}/os/user/include" -I"${ROOT_DIR}/include"
clang "$@" -c "${ROOT_DIR}/tests/kernel/kcore_guard.c" -o "${WORK_DIR}/kcore_guard.o"
ld.lld -m elf_i386 -z norelro -T "${ROOT_DIR}/os/user/linker.ld" -o "${WORK_DIR}/kcore_guard.elf" \
    "${OBJ_DIR}/v7_crt0.o" "${OBJ_DIR}/v7_syscalls.o" \
    "${OBJ_DIR}/v7_libc.o" "${OBJ_DIR}/v7_locale.o" "${WORK_DIR}/kcore_guard.o"
"${ELF2AOUT}" --magic 0407 "${WORK_DIR}/kcore_guard.elf" "${WORK_DIR}/kcore_guard"

cp "${IMAGE}" "${WORK_DIR}/test.img"
"${V7FS}" put "${WORK_DIR}/test.img" a "${WORK_DIR}/kcore_guard" /bin/kcore_guard 0755
"${V7FS}" mknod "${WORK_DIR}/test.img" a /dev/sr0 020666 3 0
cat > "${WORK_DIR}/profile" <<'EOF'
PATH=/usr/bin:/bin
export PATH
/etc/mount /dev/hd0e /usr >/dev/null 2>&1
exec /bin/sh < /dev/sr0 > /dev/sr0 2>&1
EOF
"${V7FS}" put "${WORK_DIR}/test.img" a "${WORK_DIR}/profile" /.profile 0755

LOG="${WORK_DIR}/serial.log"
(
    sleep 12
    printf 'mkdir /tmp/t\n'
    sleep 1
    printf 'cd /tmp/t\n'
    sleep 1
    printf '/bin/kcore_guard\n'
    sleep 15
) | timeout 75 qemu-system-i386 -M pc -m 1024 -rtc base=utc \
        -drive file="${WORK_DIR}/test.img",format=raw,media=disk \
        -vga std -display none -serial stdio -monitor none > "${LOG}" 2>&1 || true

if grep -q "KCORE_GUARD_PASSED" "${LOG}" && ! grep -q "FAIL " "${LOG}" && ! grep -q "panic:" "${LOG}"; then
    echo "PASS kernel-kcore-guard"
    exit 0
fi

echo "FAIL kernel-kcore-guard" >&2
tr -d '\000' < "${LOG}" | tail -60 >&2
exit 1
