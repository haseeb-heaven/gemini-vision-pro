#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Host-side reliability tests for issue #577:
#   - v7fs_tool disk-full failure leaves the image consistent
#   - ASan/UBSan instrumented v7fs_tool survives corrupted filesystem images
#
# Usage: tests/kernel/run-host-reliability-tests.sh [--image PATH]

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
HOST_CC="${CC:-cc}"
WORK_DIR="$(mktemp -d)"
FAILED=0

while [ $# -gt 0 ]; do
    case "$1" in
        --image) IMAGE="$2"; shift 2 ;;
        -h|--help)
            echo "usage: $0 [--image PATH]"
            exit 0 ;;
        *) echo "error: unknown option: $1" >&2; exit 2 ;;
    esac
done

cleanup() {
    rm -rf "${WORK_DIR}"
}
trap cleanup EXIT

if [ ! -x "${V7FS}" ]; then
    echo "build the host tools first: cmake -S . -B build && cmake --build build" >&2
    exit 2
fi
if [ ! -f "${IMAGE}" ]; then
    echo "build the image first: REUNIX_MATERIALS=... ./tools/build-reunix-image.sh" >&2
    exit 2
fi

"${HOST_CC}" -std=c11 -Wall -Wextra -Werror \
    -o "${WORK_DIR}/v7fs_corrupt" "${ROOT_DIR}/tests/kernel/v7fs_corrupt_tool.c"

SAN_FLAGS="-std=c11 -Wall -Wextra -Wpedantic -Werror -g -O1 -fsanitize=address,undefined"
if ! "${HOST_CC}" ${SAN_FLAGS} -o "${WORK_DIR}/v7fs_san" "${ROOT_DIR}/src/tools/v7fs_tool.c" 2>"${WORK_DIR}/san_compile.log"; then
    echo "SKIP sanitizer compile unsupported on this toolchain"
    exit 2
fi

pass() { printf 'PASS %s\n' "$1"; }
fail() { printf 'FAIL %s\n' "$1"; FAILED=1; }

free_blocks_of() {
    "${V7FS}" check "$1" a 2>/dev/null | sed -n 's/.*free_blocks=\([0-9][0-9]*\).*/\1/p' | head -1
}

# 1. Disk-full failures must leave a structurally consistent filesystem.
DISK_IMG="${WORK_DIR}/diskfull.img"
cp "${IMAGE}" "${DISK_IMG}"
FREE="$(free_blocks_of "${DISK_IMG}")"
if [ -z "${FREE}" ] || [ "${FREE}" -lt 200 ]; then
    echo "SKIP image has too little free space (${FREE})"
    exit 2
fi

dd if=/dev/zero of="${WORK_DIR}/too_big.bin" bs=512 count=$((FREE + 100)) 2>/dev/null
dd if=/dev/zero of="${WORK_DIR}/near_full.bin" bs=512 count=$((FREE - 100)) 2>/dev/null
printf 'small-data\n' > "${WORK_DIR}/small.txt"
printf 'tiny-data\n' > "${WORK_DIR}/tiny.txt"

if "${V7FS}" put "${DISK_IMG}" a "${WORK_DIR}/too_big.bin" /tmp/too_big 0644 2>/dev/null; then
    fail "disk-full new file put should fail"
else
    pass "disk-full new file put fails"
fi
if "${V7FS}" check "${DISK_IMG}" a >/dev/null 2>&1; then
    pass "image consistent after failed new-file put"
else
    fail "image consistent after failed new-file put"
fi

if "${V7FS}" put "${DISK_IMG}" a "${WORK_DIR}/small.txt" /tmp/smallf 0644 &&
   ! "${V7FS}" put "${DISK_IMG}" a "${WORK_DIR}/too_big.bin" /tmp/smallf 0644 2>/dev/null; then
    if "${V7FS}" check "${DISK_IMG}" a >/dev/null 2>&1 &&
       [ "$("${V7FS}" cat "${DISK_IMG}" a /tmp/smallf)" = "small-data" ]; then
        pass "failed overwrite preserves file and image consistency"
    else
        fail "failed overwrite preserves file and image consistency"
    fi
else
    fail "failed overwrite scenario setup"
fi

if "${V7FS}" put "${DISK_IMG}" a "${WORK_DIR}/near_full.bin" /tmp/nearf 0644 &&
   "${V7FS}" put "${DISK_IMG}" a "${WORK_DIR}/tiny.txt" /tmp/nearf 0644 &&
   "${V7FS}" check "${DISK_IMG}" a >/dev/null 2>&1 &&
   [ "$("${V7FS}" cat "${DISK_IMG}" a /tmp/nearf)" = "tiny-data" ]; then
    pass "overwrite with tiny file reuses freed blocks"
else
    fail "overwrite with tiny file reuses freed blocks"
fi
rm -f "${DISK_IMG}"

# 2. ASan/UBSan instrumented tool on corrupted images.
run_sanitized() {
    label="$1"
    img="$2"
    shift 2
    log="${WORK_DIR}/${label}.san.log"
    status=0
    ASAN_OPTIONS=detect_leaks=0 "${WORK_DIR}/v7fs_san" "$@" > /dev/null 2> "${log}" || status=$?
    if grep -q "AddressSanitizer" "${log}" || grep -q "runtime error:" "${log}" || [ "${status}" -ge 128 ]; then
        fail "sanitizer ${label}"
        sed -n '1,20p' "${log}"
        return
    fi
    pass "sanitizer ${label}"
}

CLEAN_IMG="${WORK_DIR}/clean.img"
cp "${IMAGE}" "${CLEAN_IMG}"
run_sanitized "clean-check" "${CLEAN_IMG}" check "${CLEAN_IMG}" a
run_sanitized "clean-ls" "${CLEAN_IMG}" ls "${CLEAN_IMG}" a /
run_sanitized "clean-cat" "${CLEAN_IMG}" cat "${CLEAN_IMG}" a /etc/passwd

CORRUPT_IMG="${WORK_DIR}/corrupt.img"
cp "${IMAGE}" "${CORRUPT_IMG}"
"${WORK_DIR}/v7fs_corrupt" badino "${CORRUPT_IMG}" a /etc passwd 60000 >/dev/null
run_sanitized "bad-entry-check" "${CORRUPT_IMG}" check "${CORRUPT_IMG}" a
run_sanitized "bad-entry-ls" "${CORRUPT_IMG}" ls "${CORRUPT_IMG}" a /etc
run_sanitized "bad-entry-cat" "${CORRUPT_IMG}" cat "${CORRUPT_IMG}" a /etc/passwd

cp "${IMAGE}" "${CORRUPT_IMG}"
"${WORK_DIR}/v7fs_corrupt" zerodir "${CORRUPT_IMG}" a /tmp >/dev/null
run_sanitized "zero-dir-check" "${CORRUPT_IMG}" check "${CORRUPT_IMG}" a
run_sanitized "zero-dir-ls" "${CORRUPT_IMG}" ls "${CORRUPT_IMG}" a /tmp

cp "${IMAGE}" "${CORRUPT_IMG}"
"${WORK_DIR}/v7fs_corrupt" badblock "${CORRUPT_IMG}" a /etc/passwd 1073741823 >/dev/null
run_sanitized "bad-block-check" "${CORRUPT_IMG}" check "${CORRUPT_IMG}" a
run_sanitized "bad-block-cat" "${CORRUPT_IMG}" cat "${CORRUPT_IMG}" a /etc/passwd

cp "${IMAGE}" "${CORRUPT_IMG}"
"${WORK_DIR}/v7fs_corrupt" baddirsize "${CORRUPT_IMG}" a /tmp 17 >/dev/null
run_sanitized "bad-dir-size-check" "${CORRUPT_IMG}" check "${CORRUPT_IMG}" a
run_sanitized "bad-dir-size-ls" "${CORRUPT_IMG}" ls "${CORRUPT_IMG}" a /tmp

cp "${IMAGE}" "${CORRUPT_IMG}"
"${WORK_DIR}/v7fs_corrupt" freeino "${CORRUPT_IMG}" a /etc passwd >/dev/null
run_sanitized "free-inode-check" "${CORRUPT_IMG}" check "${CORRUPT_IMG}" a
run_sanitized "free-inode-cat" "${CORRUPT_IMG}" cat "${CORRUPT_IMG}" a /etc/passwd

for kind in counts geometry badfree huge; do
    cp "${IMAGE}" "${CORRUPT_IMG}"
    "${WORK_DIR}/v7fs_corrupt" badsb "${CORRUPT_IMG}" a "${kind}" >/dev/null
    run_sanitized "sb-${kind}-check" "${CORRUPT_IMG}" check "${CORRUPT_IMG}" a
    run_sanitized "sb-${kind}-ls" "${CORRUPT_IMG}" ls "${CORRUPT_IMG}" a /
done

if [ "${FAILED}" = "0" ]; then
    echo "HOST_RELIABILITY_TESTS_PASSED"
    exit 0
fi
echo "HOST_RELIABILITY_TESTS_FAILED"
exit 1
