#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Run the issue #577 kernel reliability probes inside QEMU on temporary
# copies of the ReUnix IA-32 image.
#
# Usage: tests/kernel/run-qemu-reliability-test.sh [--image PATH] [--modes "syscalls process memory filesys"] [--keep-logs]

set -eu

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
VERSION_STR="$(tr -d '[:space:]' < "${ROOT_DIR}/VERSION")"
VERSION_NUM="$(printf '%s' "${VERSION_STR}" | sed -n '1s/-[^-]*$//p')"
ARTIFACT_ID="${VERSION_NUM}"
case "${VERSION_STR}" in
    *-v[0-9]*) ARTIFACT_ID="${VERSION_STR##*-}-${VERSION_NUM}" ;;
    *) ;;
esac
IMAGE="${ROOT_DIR}/build-x86/reunix-${ARTIFACT_ID}-x86.img"
V7FS="${ROOT_DIR}/build/v7fs_tool"
ELF2AOUT="${ROOT_DIR}/build/elf2aout"
OBJ_DIR="${ROOT_DIR}/build-x86/user-obj"
MEM="${RELIABILITY_MEM:-64M}"
MODES="syscalls process memory filesys corrupt soak"
KEEP_LOGS=0
MODE_TIMEOUT="${RELIABILITY_TIMEOUT:-600}"
LOG_DIR="${ROOT_DIR}/build-x86/reliability-tests"
WORK_DIR="$(mktemp -d)"

while [ $# -gt 0 ]; do
    case "$1" in
        --image) IMAGE="$2"; shift 2 ;;
        --modes) MODES="$2"; shift 2 ;;
        --mem) MEM="$2"; shift 2 ;;
        --keep-logs) KEEP_LOGS=1; shift ;;
        -h|--help)
            echo "usage: $0 [--image PATH] [--modes \"syscalls process memory filesys\"] [--mem SIZE] [--keep-logs]"
            exit 0 ;;
        *) echo "error: unknown option: $1" >&2; exit 2 ;;
    esac
done

cleanup() {
    if [ "${KEEP_LOGS}" = "1" ]; then
        mkdir -p "${LOG_DIR}"
        cp "${WORK_DIR}"/*.serial.log "${LOG_DIR}/" 2>/dev/null || true
        echo "logs kept in ${LOG_DIR}"
    fi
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
    echo "build the image first: REUNIX_MATERIALS=... ./tools/build-reunix-image.sh" >&2
    exit 2
fi
if [ ! -f "${OBJ_DIR}/v7_libc.o" ]; then
    "${ROOT_DIR}/tools/build-v7-userland.sh"
fi

CFLAGS="-target i386-unknown-none-elf -march=i386 -m32 -std=c11 -Os -ffreestanding \
  -fno-builtin -fno-stack-protector -fno-pic -fno-pie -nostdinc -Wall -Wextra \
  -DREUNIX_V7_TARGET -I${ROOT_DIR}/os/user/include -I${ROOT_DIR}/include"

clang ${CFLAGS} -c "${ROOT_DIR}/tests/kernel/reliability_probe.c" -o "${WORK_DIR}/reliability_probe.o"
clang -target i386-unknown-none-elf -m32 -c "${ROOT_DIR}/tests/kernel/reliability_sys.S" -o "${WORK_DIR}/reliability_sys.o"
ld.lld -m elf_i386 -T "${ROOT_DIR}/os/user/linker.ld" -o "${WORK_DIR}/relprobe.elf" \
    "${OBJ_DIR}/v7_crt0.o" "${OBJ_DIR}/v7_syscalls.o" "${OBJ_DIR}/v7_libc.o" \
    "${OBJ_DIR}/v7_locale.o" \
    "${WORK_DIR}/reliability_sys.o" "${WORK_DIR}/reliability_probe.o"
"${ELF2AOUT}" --magic 0407 "${WORK_DIR}/relprobe.elf" "${WORK_DIR}/relprobe"

HOST_CC="${CC:-cc}"
"${HOST_CC}" -std=c11 -Wall -Wextra -Werror \
    -o "${WORK_DIR}/v7fs_corrupt" "${ROOT_DIR}/tests/kernel/v7fs_corrupt_tool.c"

FAILED=0

run_mode() {
    mode="$1"
    img="${WORK_DIR}/${mode}.img"
    log="${WORK_DIR}/${mode}.serial.log"

    cp "${IMAGE}" "${img}"
    if ! "${V7FS}" ls "${img}" a /dev 2>/dev/null | grep -q ' sr0$'; then
        "${V7FS}" mknod "${img}" a /dev/sr0 020666 3 0
    fi
    "${V7FS}" put "${img}" a "${WORK_DIR}/relprobe" /bin/relprobe 0755
    if [ "${mode}" = "corrupt" ]; then
        printf 'bad\n' > "${WORK_DIR}/badfile"
        "${V7FS}" put "${img}" a "${WORK_DIR}/badfile" /tmp/cbad 0644
        "${V7FS}" mkdir "${img}" a /tmp/cdir 0755
        "${V7FS}" put "${img}" a "${WORK_DIR}/badfile" /tmp/cdir/inside 0644
        "${WORK_DIR}/v7fs_corrupt" badino "${img}" a /tmp cbad 60000
        "${WORK_DIR}/v7fs_corrupt" zerodir "${img}" a /tmp/cdir
        "${V7FS}" put "${img}" a "${WORK_DIR}/badfile" /tmp/cfree 0644
        "${V7FS}" mkdir "${img}" a /tmp/csize 0755
        "${V7FS}" put "${img}" a "${WORK_DIR}/badfile" /tmp/csize/inside 0644
        "${WORK_DIR}/v7fs_corrupt" freeino "${img}" a /tmp cfree
        "${WORK_DIR}/v7fs_corrupt" baddirsize "${img}" a /tmp/csize 17
        "${WORK_DIR}/v7fs_corrupt" badsb "${img}" e huge
    fi
    if [ "${mode}" = "corrupt" ]; then
        cat > "${WORK_DIR}/${mode}.profile" <<EOF
PATH=/usr/bin:/bin
export PATH
/etc/mount /dev/hd0e /usr >/dev/null 2>&1
echo \$? > /tmp/mountrc
exec /bin/relprobe ${mode} < /dev/sr0 > /dev/sr0 2>&1
EOF
    else
        cat > "${WORK_DIR}/${mode}.profile" <<EOF
PATH=/usr/bin:/bin
export PATH
/etc/mount /dev/hd0e /usr >/dev/null 2>&1
exec /bin/relprobe ${mode} < /dev/sr0 > /dev/sr0 2>&1
EOF
    fi
    "${V7FS}" put "${img}" a "${WORK_DIR}/${mode}.profile" /.profile 0755

    qemu-system-i386 -M pc -m "${MEM}" -rtc base=utc \
        -drive file="${img}",format=raw,media=disk \
        -nic none -vga std -display none -serial "file:${log}" -monitor none \
        < /dev/null > "${WORK_DIR}/${mode}.qemu.out" 2>&1 &
    qpid=$!
    ticks=0
    while kill -0 "${qpid}" 2>/dev/null; do
        if grep -q "RELIABILITY_MODE_${mode}_OK" "${log}" 2>/dev/null ||
           grep -q "RELIABILITY_MODE_${mode}_FAILED" "${log}" 2>/dev/null ||
           grep -q "panic:" "${log}" 2>/dev/null; then
            break
        fi
        sleep 1
        ticks=$((ticks + 1))
        if [ "${ticks}" -ge "${MODE_TIMEOUT}" ]; then
            break
        fi
    done
    sleep 1
    if kill -0 "${qpid}" 2>/dev/null; then
        kill "${qpid}" 2>/dev/null || true
        wait "${qpid}" 2>/dev/null || true
    fi

    echo "=== reliability mode: ${mode} ==="
    tr -d '\000' < "${log}" | grep -E "^(PASS|FAIL|RELIABILITY_)" || true
    if grep -q "RELIABILITY_MODE_${mode}_OK" "${log}" &&
       ! grep -q "panic:" "${log}"; then
        echo "PASS reliability-${mode}"
    else
        echo "FAIL reliability-${mode}"
        tr -d '\000' < "${log}" | tail -30
        FAILED=1
        rm -f "${img}"
        return
    fi

    # Host-side structural verification of both filesystems after the run.
    if [ "${mode}" = "corrupt" ]; then
        if "${V7FS}" check "${img}" a >/dev/null 2>&1; then
            echo "FAIL reliability-corrupt-not-detected"
            FAILED=1
        else
            echo "PASS reliability-corrupt-detected"
        fi
        if "${V7FS}" check "${img}" e >/dev/null 2>&1; then
            echo "FAIL reliability-corrupt-superblock-not-detected"
            FAILED=1
        else
            echo "PASS reliability-corrupt-superblock-detected"
        fi
    else
        if ! "${V7FS}" check "${img}" a; then
            echo "FAIL reliability-${mode}-fscheck-a"
            FAILED=1
        fi
        if ! "${V7FS}" check "${img}" e; then
            echo "FAIL reliability-${mode}-fscheck-e"
            FAILED=1
        fi
    fi
    rm -f "${img}"
}

for mode in ${MODES}; do
    run_mode "${mode}"
done

if [ "${FAILED}" = "0" ]; then
    echo "RELIABILITY_TESTS_PASSED"
    exit 0
fi
echo "RELIABILITY_TESTS_FAILED"
exit 1
