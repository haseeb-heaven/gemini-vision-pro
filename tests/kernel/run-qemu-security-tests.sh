#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Run the guest security regression checks (issue #54) in QEMU.
#
# Requires a built image (tools/build-reunix-image.sh) and the V7 runtime
# objects from tools/build-ude.sh.

set -eu

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
VERSION_STR="$(tr -d '[:space:]' < "${ROOT_DIR}/VERSION")"
VERSION_NUM="$(printf '%s' "${VERSION_STR}" | sed -n '1s/-[^-]*$//p')"
ARTIFACT_ID="${VERSION_NUM}"
case "${VERSION_STR}" in
    *-v[0-9]*) ARTIFACT_ID="${VERSION_STR##*-}-${VERSION_NUM}" ;;
esac
IMAGE="${ROOT_DIR}/build-x86/reunix-${ARTIFACT_ID}-x86.img"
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
clang "$@" -c "${ROOT_DIR}/tests/kernel/security_guard.c" -o "${WORK_DIR}/security_guard.o"
ld.lld -m elf_i386 -z norelro -T "${ROOT_DIR}/os/user/linker.ld" -o "${WORK_DIR}/security_guard.elf" \
    "${OBJ_DIR}/v7_crt0.o" "${OBJ_DIR}/v7_syscalls.o" \
    "${OBJ_DIR}/v7_libc.o" "${OBJ_DIR}/v7_locale.o" "${WORK_DIR}/security_guard.o"
"${ELF2AOUT}" --magic 0407 "${WORK_DIR}/security_guard.elf" "${WORK_DIR}/security_guard"

cp "${IMAGE}" "${WORK_DIR}/test.img"
"${V7FS}" put "${WORK_DIR}/test.img" a "${WORK_DIR}/security_guard" /bin/security_guard 0755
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
    printf 'mkdir /tmp/t1\n'
    sleep 3
    printf 'echo hi > /tmp/t1/f\n'
    sleep 3
    printf '/bin/security_guard\n'
    sleep 15
) | timeout 90 qemu-system-i386 -M pc -m 1024 -rtc base=utc \
        -drive file="${WORK_DIR}/test.img",format=raw,media=disk \
        -vga std -display none -serial stdio -monitor none > "${LOG}" 2>&1 || true

if grep -q "SECURITY TESTS PASSED" "${LOG}"; then
    echo "PASS kernel-security-guard"
    exit 0
fi

echo "FAIL kernel-security-guard" >&2
tr -d '\000' < "${LOG}" | tail -40 >&2
exit 1
