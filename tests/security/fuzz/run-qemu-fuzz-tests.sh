#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Fuzzing and adversarial regression suite for issue #574.
#
# Runs the host-side sanitizer fuzzers (network stack parser, SVR4 ELF parser,
# SVR4 local IPC table) and then boots a private copy of the ReUnix image in
# QEMU to run tests/security/fuzz/fuzz_guest.c against the live kernel.

set -eu

ROOT_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
VERSION_NUM="$(sed -n '1s/-[^-]*$//p' "${ROOT_DIR}/VERSION" | tr -d '[:space:]')"
IMAGE="${ROOT_DIR}/build-x86/reunix-v10-${VERSION_NUM}-x86.img"
V7FS="${ROOT_DIR}/build/v7fs_tool"
ELF2AOUT="${ROOT_DIR}/build/elf2aout"
OBJ_DIR="${ROOT_DIR}/build-x86/user-obj"
FUZZ_DIR="${ROOT_DIR}/tests/security/fuzz"
WORK_DIR="$(mktemp -d)"

cleanup() {
    rm -rf "${WORK_DIR}"
}
trap cleanup EXIT

for tool in clang ld.lld qemu-system-i386 timeout; do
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

HOST_FAIL=0

# 1. Host-side sanitizer fuzzers.
for fuzz in fuzz-net-stack fuzz-svr4-elf fuzz-svr4-ipc; do
    bin="${ROOT_DIR}/build/tests/fuzz/${fuzz}"
    if [ ! -x "${bin}" ]; then
        echo "missing ${bin}; run cmake --build build" >&2
        exit 2
    fi
    if ! "${bin}" > "${WORK_DIR}/${fuzz}.log" 2>&1; then
        echo "FAIL ${fuzz}" >&2
        tail -40 "${WORK_DIR}/${fuzz}.log" >&2
        HOST_FAIL=1
    else
        echo "PASS ${fuzz}: $(cat "${WORK_DIR}/${fuzz}.log")"
    fi
done
if [ "${HOST_FAIL}" -ne 0 ]; then
    exit 1
fi

# 2. Guest-side adversarial suite on a private copy of the image.
CFLAGS="-target i386-unknown-none-elf -march=i386 -m32 -std=c11 -Os -ffreestanding \
    -fno-builtin -fno-stack-protector -fno-pic -fno-pie -nostdinc -Wall -Wextra \
    -DREUNIX_V7_TARGET -I${ROOT_DIR}/os/user/include -I${ROOT_DIR}/include"
clang ${CFLAGS} -c "${FUZZ_DIR}/fuzz_guest.c" -o "${WORK_DIR}/fuzz_guest.o"
clang -target i386-unknown-none-elf -m32 -c "${FUZZ_DIR}/syscall_raw.S" \
    -o "${WORK_DIR}/syscall_raw.o"
ld.lld -m elf_i386 -z norelro -T "${ROOT_DIR}/os/user/linker.ld" \
    -o "${WORK_DIR}/fuzz_guest.elf" \
    "${OBJ_DIR}/v7_crt0.o" "${OBJ_DIR}/v7_syscalls.o" \
    "${OBJ_DIR}/v7_libc.o" "${OBJ_DIR}/v7_locale.o" "${WORK_DIR}/fuzz_guest.o" \
    "${WORK_DIR}/syscall_raw.o"
"${ELF2AOUT}" --magic 0407 "${WORK_DIR}/fuzz_guest.elf" "${WORK_DIR}/fuzz_guest"

cp "${IMAGE}" "${WORK_DIR}/test.img"
if [ -f "${ROOT_DIR}/build-x86/unix" ]; then
    "${V7FS}" put "${WORK_DIR}/test.img" a "${ROOT_DIR}/build-x86/unix" /unix 0755
fi
"${V7FS}" put "${WORK_DIR}/test.img" a "${WORK_DIR}/fuzz_guest" \
    /bin/fuzz_guest 0755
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
    printf '/bin/fuzz_guest\n'
    sleep 25
) | timeout 90 qemu-system-i386 -M pc -m 1024 -rtc base=utc \
        -drive file="${WORK_DIR}/test.img",format=raw,media=disk \
        -vga std -display none -serial stdio -monitor none > "${LOG}" 2>&1 || true

if grep -q "FUZZ GUEST PASSED" "${LOG}" && \
   ! grep -q "^FAIL " "${LOG}" && \
   ! grep -q "panic" "${LOG}"; then
    grep -E "^(PASS|FUZZ)" "${LOG}" | tail -120
    echo "PASS kernel-fuzz-guest"
    exit 0
fi

echo "FAIL kernel-fuzz-guest" >&2
tr -d '\000' < "${LOG}" | tail -80 >&2
exit 1
