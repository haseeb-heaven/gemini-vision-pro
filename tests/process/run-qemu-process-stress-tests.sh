#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Build and run the process-model stress QEMU test (issue #577):
# exec/reap loops, orphan and zombie reparenting, signal storm, process
# table exhaustion cycles and a multi-level fork/exit storm.
#
# Usage: tests/process/run-qemu-process-stress-tests.sh [--image PATH]

set -eu

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
VERSION_STR="$(tr -d '[:space:]' < "${ROOT_DIR}/VERSION")"
VERSION_NUM="$(sed -n '1s/-[^-]*$//p' "${ROOT_DIR}/VERSION" | tr -d '[:space:]')"
ARTIFACT_ID="${VERSION_NUM}"
case "${VERSION_STR}" in
    *-v[0-9]*) ARTIFACT_ID="${VERSION_STR##*-}-${VERSION_NUM}" ;;
    *) ;;
esac
IMAGE="${ROOT_DIR}/build-x86/reunix-${ARTIFACT_ID}-x86.img"
if [ ! -f "${IMAGE}" ]; then
    IMAGE="${ROOT_DIR}/build-x86/reunix-${VERSION_NUM}-x86.img"
fi
while [ $# -gt 0 ]; do
    case "$1" in
        --image) IMAGE="$2"; shift 2 ;;
        -h|--help) echo "usage: $0 [--image PATH]"; exit 0 ;;
        *) echo "error: unknown option: $1" >&2; exit 2 ;;
    esac
done
V7FS="${ROOT_DIR}/build/v7fs_tool"
ELF2AOUT="${ROOT_DIR}/build/elf2aout"
OBJ_DIR="${ROOT_DIR}/build-x86/user-obj"
BIN_DIR="${ROOT_DIR}/build-x86/process-stress-tests"
MEM="${PROCESS_TEST_MEM:-32M}"
WORK_DIR="$(mktemp -d)"
KEEP_LOGS="${PROCESS_TEST_KEEP_LOGS:-0}"
CASE_LOG_DIR="${ROOT_DIR}/build-x86/process-stress-logs"

trap 'if [ "${KEEP_LOGS}" = "1" ]; then mkdir -p "${CASE_LOG_DIR}"; cp "${WORK_DIR}"/*.serial.log "${CASE_LOG_DIR}/" 2>/dev/null || true; echo "logs kept in ${CASE_LOG_DIR}"; fi; rm -rf "${WORK_DIR}"' EXIT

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
    echo "build the image first: ./tools/build-reunix-image.sh" >&2
    exit 2
fi
if [ ! -f "${OBJ_DIR}/v7_libc.o" ]; then
    "${ROOT_DIR}/tools/build-v7-userland.sh"
fi

mkdir -p "${BIN_DIR}"

clang -target i386-unknown-none-elf -m32 -c "${ROOT_DIR}/tests/process/process_test_sys.S" \
    -o "${BIN_DIR}/process_test_sys.o"

link_bin() {
    link_src="$1"
    link_name="$2"
    clang -target i386-unknown-none-elf -march=i386 -m32 -std=c11 -Os -ffreestanding \
        -fno-builtin -fno-stack-protector -fno-pic -fno-pie -nostdinc -Wall -Wextra \
        -DREUNIX_V7_TARGET -I"${ROOT_DIR}/tests/process" -I"${ROOT_DIR}/os/user/include" \
        -I"${ROOT_DIR}/include" \
        -c "${link_src}" -o "${BIN_DIR}/${link_name}.o"
    ld.lld -m elf_i386 -z norelro -T "${ROOT_DIR}/os/user/linker.ld" -o "${BIN_DIR}/${link_name}.elf" \
        "${OBJ_DIR}/v7_crt0.o" "${OBJ_DIR}/v7_syscalls.o" "${OBJ_DIR}/v7_libc.o" \
        "${OBJ_DIR}/v7_locale.o" \
        "${BIN_DIR}/process_test_sys.o" "${BIN_DIR}/${link_name}.o"
    "${ELF2AOUT}" --magic 0407 "${BIN_DIR}/${link_name}.elf" "${BIN_DIR}/${link_name}"
}

link_bin "${ROOT_DIR}/tests/process/process_stress.c" pstres
link_bin "${ROOT_DIR}/tests/process/process_stress_helper.c" pstexec

install_targets() {
    install_img="$1"
    "${V7FS}" put "${install_img}" a "${BIN_DIR}/pstres" /bin/pstres 0755
    "${V7FS}" put "${install_img}" a "${BIN_DIR}/pstexec" /bin/pstexec 0755
}

img="${WORK_DIR}/stress.img"
log="${WORK_DIR}/stress.serial.log"
limit="${PROCESS_STRESS_TIMEOUT:-90}"
t=0

cp "${IMAGE}" "${img}"
install_targets "${img}"
"${V7FS}" mknod "${img}" a /dev/sr0 020666 3 0
cat > "${WORK_DIR}/stress.profile" <<EOF
PATH=/usr/bin:/bin
export PATH
/etc/mount /dev/hd0e /usr >/dev/null 2>&1
exec /bin/pstres < /dev/sr0 > /dev/sr0 2>&1
EOF
"${V7FS}" put "${img}" a "${WORK_DIR}/stress.profile" /.profile 0755

qemu-system-i386 -M pc -m "${MEM}" -rtc base=utc \
    -drive file="${img}",format=raw,media=disk \
    -nic none -vga std -display none -serial "file:${log}" -monitor none \
    < /dev/null > "${WORK_DIR}/stress.qemu.out" 2>&1 &
qpid=$!
while kill -0 "${qpid}" 2>/dev/null; do
    if grep -q "REUNIX_PROC_STRESS_OK" "${log}" 2>/dev/null; then
        break
    fi
    if grep -q "PROCESS_TEST_FAIL" "${log}" 2>/dev/null; then
        sleep 1
        break
    fi
    if [ "${t}" -ge "${limit}" ]; then
        break
    fi
    sleep 1
    t=$((t + 1))
done
kill "${qpid}" 2>/dev/null || true
wait "${qpid}" 2>/dev/null || true

if grep -q "REUNIX_PROC_STRESS_OK" "${log}"; then
    grep -E "^STRESS " "${log}" || true
    echo "PASS process-stress"
    exit 0
fi
echo "FAIL process-stress" >&2
tr -d '\000' < "${log}" | tail -40 >&2
exit 1
