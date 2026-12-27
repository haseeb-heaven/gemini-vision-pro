#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Verify the CMOS RTC decode by booting QEMU with a fixed UTC date and
# checking the kernel's REUNIX_RTC_OK epoch matches the expected calendar
# conversion (2024-02-29T12:34:56 UTC = 1709210096, a leap day).
set -eu

ROOT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)"
. "${ROOT_DIR}/tests/drivers/common.sh"

IMAGE="$(drivers_image_path)"
WORK="$(mktemp -d)"
QPID=""
LOG="${ROOT_DIR}/build-x86/drivers-drv-rtc.log"
EXPECTED_UTC=1709210096

cleanup() {
    drivers_kill_pid "${QPID}"
    rm -rf "${WORK}"
}
trap cleanup EXIT INT TERM

if ! drivers_has_qemu; then
    echo "missing qemu-system-i386" >&2
    exit 2
fi
if [ ! -f "${IMAGE}" ]; then
    echo "build the image first: ./tools/build-reunix-image.sh" >&2
    exit 2
fi

cp "${IMAGE}" "${WORK}/test.img"
"${ROOT_DIR}/build/v7fs_tool" put "${WORK}/test.img" a "${ROOT_DIR}/tests/boot/serial-shell.profile" /.profile 0755

: > "${WORK}/raw.log"
qemu-system-i386 -M pc -m 1024 -rtc base=2024-02-29T12:34:56 \
    -drive "file=${WORK}/test.img,format=raw,media=disk" \
    -vga std -display none -serial "file:${WORK}/raw.log" -monitor none \
    >/dev/null 2>&1 &
QPID=$!

drivers_wait_log "${WORK}/raw.log" "REUNIX_RTC_" 25 || true
drivers_kill_pid "${QPID}"
QPID=""

mkdir -p "$(dirname "${LOG}")"
tr -d '\000' < "${WORK}/raw.log" > "${LOG}"

if grep -q "REUNIX_RTC_OK utc=${EXPECTED_UTC}" "${LOG}"; then
    echo "PASS drivers-rtc"
    exit 0
fi

echo "FAIL drivers-rtc" >&2
grep -E "REUNIX_RTC|Thompson" "${LOG}" >&2 || true
tail -20 "${LOG}" >&2
exit 1
