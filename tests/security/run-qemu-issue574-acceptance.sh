#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Scripted QEMU acceptance run for issue #574 security hardening.
# Boots the real ReUnix image, runs the guest suite (supplementary groups,
# privilege dropping, setuid/setgid exec, IPC authorization, malformed ELF,
# filesystem names, syscall/parser fuzz) from the V7 shell over the serial
# console, and fails unless the pass marker appears with no FAIL lines.

set -eu

ROOT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)"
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

for tool in clang ld.lld qemu-system-i386 timeout; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "BLOCKED issue574-acceptance: missing ${tool}" >&2
        exit 2
    fi
done
if [ ! -x "${V7FS}" ] || [ ! -x "${ELF2AOUT}" ]; then
    echo "BLOCKED issue574-acceptance: build host tools first" >&2
    exit 2
fi
if [ ! -f "${IMAGE}" ]; then
    echo "BLOCKED issue574-acceptance: build the image first" >&2
    exit 2
fi
if [ ! -f "${OBJ_DIR}/v7_libc.o" ]; then
    "${ROOT_DIR}/tools/build-v7-userland.sh"
fi

CFLAGS="-target i386-unknown-none-elf -march=i386 -m32 -std=c11 -Os -ffreestanding \
    -fno-builtin -fno-stack-protector -fno-pic -fno-pie -nostdinc -Wall -Wextra \
    -DREUNIX_V7_TARGET -I${ROOT_DIR}/os/user/include -I${ROOT_DIR}/include"

clang -target i386-unknown-none-elf -march=i386 -m32 \
    -c "${ROOT_DIR}/tests/security/fuzz/syscall_raw.S" \
    -o "${WORK_DIR}/syscall_raw.o"

build_guest() {
    src="$1"
    name="$2"
    clang ${CFLAGS} -c "${ROOT_DIR}/tests/security/${src}" -o "${WORK_DIR}/${name}.o"
    ld.lld -m elf_i386 -T "${ROOT_DIR}/os/user/linker.ld" -o "${WORK_DIR}/${name}.elf" \
        "${OBJ_DIR}/v7_crt0.o" "${OBJ_DIR}/v7_syscalls.o" \
        "${OBJ_DIR}/v7_libc.o" "${OBJ_DIR}/v7_locale.o" \
        "${WORK_DIR}/syscall_raw.o" "${WORK_DIR}/${name}.o"
    "${ELF2AOUT}" --magic 0407 "${WORK_DIR}/${name}.elf" "${WORK_DIR}/${name}"
}

build_guest sec_issue574.c sec_issue574
build_guest sec_probe.c sec_probe

build_guest_auth() {
    src="$1"
    name="$2"
    clang ${CFLAGS} -I"${ROOT_DIR}/os/user/libauth" -c "${ROOT_DIR}/tests/auth/${src}" \
        -o "${WORK_DIR}/${name}.o"
    ld.lld -m elf_i386 -T "${ROOT_DIR}/os/user/linker.ld" -o "${WORK_DIR}/${name}.elf" \
        "${OBJ_DIR}/v7_crt0.o" "${OBJ_DIR}/v7_syscalls.o" \
        "${OBJ_DIR}/v7_libc.o" "${OBJ_DIR}/v7_locale.o" \
        "${OBJ_DIR}/v7_auth.o" "${WORK_DIR}/${name}.o"
    "${ELF2AOUT}" --magic 0407 "${WORK_DIR}/${name}.elf" "${WORK_DIR}/${name}"
}

build_guest_auth auth_parity.c auth_parity

cp "${IMAGE}" "${WORK_DIR}/test.img"
"${V7FS}" put "${WORK_DIR}/test.img" a "${WORK_DIR}/sec_issue574" /bin/sec_issue574 0755
"${V7FS}" put "${WORK_DIR}/test.img" a "${WORK_DIR}/sec_probe" /bin/sec_probe 0755
"${V7FS}" put "${WORK_DIR}/test.img" a "${WORK_DIR}/auth_parity" /bin/auth_parity 0755
"${V7FS}" mknod "${WORK_DIR}/test.img" a /dev/sr0 020666 3 0
printf '%s\n' \
    'PATH=/usr/bin:/bin' \
    'export PATH' \
    '/etc/mount /dev/hd0e /usr >/dev/null 2>&1' \
    'exec /bin/sh < /dev/sr0 > /dev/sr0 2>&1' > "${WORK_DIR}/profile"
"${V7FS}" put "${WORK_DIR}/test.img" a "${WORK_DIR}/profile" /.profile 0755

LOG="${WORK_DIR}/serial.log"
(
    sleep 12
    printf '/bin/sec_issue574\n'
    sleep 20
    printf '/bin/auth_parity\n'
    sleep 6
    printf 'echo ISSUE574_SHELL_ALIVE\n'
    sleep 3
) | timeout 125 qemu-system-i386 -M pc -m 1024 -rtc base=utc \
        -drive file="${WORK_DIR}/test.img",format=raw,media=disk \
        -vga std -display none -serial stdio -monitor none > "${LOG}" 2>&1 || true

fail_with_log() {
    [ -f "${LOG}" ] && cp "${LOG}" "${ROOT_DIR}/build-x86/issue574-security-qemu.log"
    echo "FAIL issue574-acceptance: $1" >&2
    tr -d '\000' < "${LOG}" | tail -80 >&2
    exit 1
}

if ! grep -q "ISSUE574 ACCEPTANCE PASSED" "${LOG}"; then
    fail_with_log "guest security suite did not complete"
fi
if ! grep -q "AUTH PARITY PASSED" "${LOG}"; then
    fail_with_log "guest auth parity suite did not complete"
fi
if grep -q "^FAIL " "${LOG}"; then
    fail_with_log "guest security suite reported FAIL lines"
fi
if ! grep -q "ISSUE574_SHELL_ALIVE" "${LOG}"; then
    fail_with_log "guest shell stopped responding after the suite"
fi
pass_count=$(grep -c "^PASS " "${LOG}" || true)
if [ "${pass_count}" -lt 80 ]; then
    fail_with_log "expected at least 80 PASS lines, saw ${pass_count}"
fi
cp "${LOG}" "${ROOT_DIR}/build-x86/issue574-security-qemu.log"
echo "PASS issue574-acceptance (${pass_count} PASS lines)"
exit 0
