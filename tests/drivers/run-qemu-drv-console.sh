#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Verify /dev/console is the VGA text console while /dev/sr0 is the serial tty:
# a marker written to /dev/console must land in VGA text memory and must not
# appear on the serial port; a marker written to /dev/sr0 must appear on serial.
set -eu

ROOT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)"
. "${ROOT_DIR}/tests/drivers/common.sh"

IMAGE="$(drivers_image_path)"
WORK="$(mktemp -d)"
QPID=""
LOG="${ROOT_DIR}/build-x86/drivers-drv-console.log"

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

drivers_build_guest "${ROOT_DIR}/tests/drivers/drv_console.c" "${WORK}/drv_console"
drivers_prepare_image "${IMAGE}" "${WORK}/test.img" "${WORK}/drv_console" drv_console

mkfifo "${WORK}/serial.in"
: > "${WORK}/raw.log"
qemu-system-i386 -M pc -m 1024 -rtc base=utc \
    -drive "file=${WORK}/test.img,format=raw,media=disk" \
    -vga std -display none -serial stdio -monitor none \
    < "${WORK}/serial.in" > "${WORK}/raw.log" 2>&1 &
QPID=$!
exec 3>"${WORK}/serial.in"

sleep 10
printf '/usr/bin/drv_console\n' >&3
drivers_wait_log "${WORK}/raw.log" "REUNIX_DRV_CONSOLE_" 25 || true

drivers_kill_pid "${QPID}"
QPID=""
exec 3>&-
mkdir -p "$(dirname "${LOG}")"
tr -d '\000' < "${WORK}/raw.log" > "${LOG}"

serial_marker=0
vga_marker_leaked=0
grep -q "SERIAL_CONSOLE_MARK_7Q" "${LOG}" && serial_marker=1
if grep -q "VGA_CONSOLE_MARK_7Q" "${LOG}"; then
    vga_marker_leaked=1
fi
echo "serial_marker=${serial_marker} vga_marker_leaked=${vga_marker_leaked}"

if grep -q "REUNIX_DRV_CONSOLE_OK" "${LOG}" &&
   [ "${serial_marker}" -eq 1 ] && [ "${vga_marker_leaked}" -eq 0 ]; then
    echo "PASS drivers-console"
    exit 0
fi

echo "FAIL drivers-console" >&2
grep -E "^(CONSOLE|SERIAL|VGA_|FAIL|REUNIX_DRV)" "${LOG}" >&2 || true
tail -20 "${LOG}" >&2
exit 1
