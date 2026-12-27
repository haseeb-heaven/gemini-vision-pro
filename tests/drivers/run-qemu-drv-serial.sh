#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Verify the 8250 serial driver: tty parameter validation, invalid minor,
# absent COM2 UART and oversized writes in headless QEMU.
set -eu

ROOT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)"
. "${ROOT_DIR}/tests/drivers/common.sh"

IMAGE="$(drivers_image_path)"
WORK="$(mktemp -d)"
QPID=""
LOG="${ROOT_DIR}/build-x86/drivers-drv-serial.log"

cleanup() {
    drivers_kill_pid "${QPID}"
    exec 3>&- 2>/dev/null || true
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

drivers_build_guest "${ROOT_DIR}/tests/drivers/drv_serial.c" "${WORK}/drv_serial"
drivers_prepare_image "${IMAGE}" "${WORK}/test.img" "${WORK}/drv_serial" drv_serial

mkfifo "${WORK}/serial.in"
: > "${WORK}/raw.log"
qemu-system-i386 -M pc -m 1024 -rtc base=utc \
    -drive "file=${WORK}/test.img,format=raw,media=disk" \
    -vga std -display none -serial stdio -monitor none \
    < "${WORK}/serial.in" > "${WORK}/raw.log" 2>&1 &
QPID=$!
exec 3>"${WORK}/serial.in"

sleep 10
printf '/usr/bin/drv_serial\n' >&3
drivers_wait_log "${WORK}/raw.log" "REUNIX_DRV_SERIAL_" 25 || true

drivers_kill_pid "${QPID}"
QPID=""
exec 3>&-
mkdir -p "$(dirname "${LOG}")"
tr -d '\000' < "${WORK}/raw.log" > "${LOG}"

if grep -q "REUNIX_DRV_SERIAL_OK" "${LOG}"; then
    echo "PASS drivers-serial"
    exit 0
fi

echo "FAIL drivers-serial" >&2
grep -E "^(ok|FAIL|SERIAL|REUNIX_DRV)" "${LOG}" >&2 || true
tail -20 "${LOG}" >&2
exit 1
