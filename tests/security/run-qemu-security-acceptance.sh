#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Scripted QEMU security acceptance run for issue #54.
#
# Boots the real ReUnix image to a shell, creates a non-root identity with
# useradd(1), attempts protected operations from the real V7 shell through
# sec_as(1), then runs the guest acceptance binary and checks the serial log.
#
# Requires a built image (tools/build-reunix-image.sh) and the V7 runtime
# objects from tools/build-v7-userland.sh.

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

CFLAGS="-target i386-unknown-none-elf -march=i386 -m32 -std=c11 -Os -ffreestanding \
    -fno-builtin -fno-stack-protector -fno-pic -fno-pie -nostdinc -Wall -Wextra \
    -DREUNIX_V7_TARGET -I${ROOT_DIR}/os/user/include -I${ROOT_DIR}/include"

build_guest() {
    src="$1"
    name="$2"
    clang ${CFLAGS} -c "${ROOT_DIR}/tests/security/${src}" -o "${WORK_DIR}/${name}.o"
    ld.lld -m elf_i386 -z norelro -T "${ROOT_DIR}/os/user/linker.ld" -o "${WORK_DIR}/${name}.elf" \
        "${OBJ_DIR}/v7_crt0.o" "${OBJ_DIR}/v7_syscalls.o" \
        "${OBJ_DIR}/v7_libc.o" "${OBJ_DIR}/v7_locale.o" "${WORK_DIR}/${name}.o"
    "${ELF2AOUT}" --magic 0407 "${WORK_DIR}/${name}.elf" "${WORK_DIR}/${name}"
}

build_guest sec_acceptance.c sec_acceptance
build_guest sec_as.c sec_as

cp "${IMAGE}" "${WORK_DIR}/test.img"
"${V7FS}" put "${WORK_DIR}/test.img" a "${WORK_DIR}/sec_acceptance" /bin/sec_acceptance 0755
"${V7FS}" put "${WORK_DIR}/test.img" a "${WORK_DIR}/sec_as" /bin/sec_as 0755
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
    printf '/usr/bin/useradd -u 1050 -g 1000 sectest\n'
    sleep 4
    printf 'cat /etc/passwd\n'
    sleep 3
    printf "/bin/sec_as 1050 1000 /bin/sh -c 'echo HACK > /etc/passwd'\n"
    sleep 3
    printf 'cat /etc/passwd\n'
    sleep 3
    printf "/bin/sec_as 1050 1000 /bin/sh -c 'echo HACK > /bin/sh'\n"
    sleep 3
    printf '/bin/sec_as 1050 1000 /bin/cat /etc/shadow\n'
    sleep 3
    printf '/bin/sec_acceptance\n'
    sleep 30
) | timeout 120 qemu-system-i386 -M pc -m 1024 -rtc base=utc \
        -drive file="${WORK_DIR}/test.img",format=raw,media=disk \
        -vga std -display none -serial stdio -monitor none > "${LOG}" 2>&1 || true

fail_with_log() {
    echo "FAIL kernel-security-acceptance: $1" >&2
    tr -d '\000' < "${LOG}" | tail -80 >&2
    exit 1
}

if grep -q "SECURITY ACCEPTANCE PASSED" "${LOG}"; then
    if grep -q "^FAIL " "${LOG}"; then
        fail_with_log "acceptance reported FAIL lines"
    fi
    if ! grep -q "root:x:0:0" "${LOG}"; then
        fail_with_log "/etc/passwd root entry missing from shell output"
    fi
    if ! grep -q "sectest:" "${LOG}"; then
        fail_with_log "useradd did not create sectest in /etc/passwd"
    fi
    if grep -q '\$5\$' "${LOG}"; then
        fail_with_log "/etc/shadow hash leaked to non-root shell"
    fi
    echo "PASS kernel-security-acceptance"
    exit 0
fi

fail_with_log "acceptance binary did not complete"
