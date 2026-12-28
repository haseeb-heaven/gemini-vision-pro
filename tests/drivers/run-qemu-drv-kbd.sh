#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Verify /dev/kbd PS/2 scancode and modifier decoding in headless QEMU by
# injecting keys over the QMP monitor (send-key).
set -eu

ROOT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)"
. "${ROOT_DIR}/tests/drivers/common.sh"

IMAGE="$(drivers_image_path)"
WORK="$(mktemp -d)"
QPID=""
LOG="${ROOT_DIR}/build-x86/drivers-drv-kbd.log"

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
if ! command -v nc >/dev/null 2>&1; then
    echo "missing nc for the QMP monitor socket" >&2
    exit 2
fi

drivers_build_guest "${ROOT_DIR}/tests/drivers/drv_kbd.c" "${WORK}/drv_kbd"
drivers_prepare_image "${IMAGE}" "${WORK}/test.img" "${WORK}/drv_kbd" drv_kbd

mkfifo "${WORK}/serial.in"
: > "${WORK}/raw.log"
qemu-system-i386 -M pc -m 1024 -rtc base=utc \
    -drive "file=${WORK}/test.img,format=raw,media=disk" \
    -vga std -display none -serial stdio -monitor none \
    -qmp "unix:${WORK}/qmp.sock,server,nowait" \
    < "${WORK}/serial.in" > "${WORK}/raw.log" 2>&1 &
QPID=$!
exec 3>"${WORK}/serial.in"

sleep 10
printf '/usr/bin/drv_kbd\n' >&3
drivers_wait_log "${WORK}/raw.log" "KBD_READY" 15 || true
sleep 1
drivers_qmp "${WORK}/qmp.sock" '{"execute":"send-key","arguments":{"keys":[{"type":"qcode","data":"a"}]}}'
sleep 1
drivers_qmp "${WORK}/qmp.sock" '{"execute":"send-key","arguments":{"keys":[{"type":"qcode","data":"shift"},{"type":"qcode","data":"b"}]}}'
sleep 1
drivers_qmp "${WORK}/qmp.sock" '{"execute":"send-key","arguments":{"keys":[{"type":"qcode","data":"ctrl"},{"type":"qcode","data":"d"}]}}'
sleep 1
drivers_qmp "${WORK}/qmp.sock" '{"execute":"send-key","arguments":{"keys":[{"type":"qcode","data":"up"}]}}'
drivers_wait_log "${WORK}/raw.log" "KBD_STORM_READY" 20 || true
i=0
: > "${WORK}/storm.json"
while [ "${i}" -lt 200 ]; do
    printf '{"execute":"input-send-event","arguments":{"events":[{"type":"key","data":{"down":true,"key":{"type":"qcode","data":"a"}}}]}}\n' >> "${WORK}/storm.json"
    printf '{"execute":"input-send-event","arguments":{"events":[{"type":"key","data":{"down":false,"key":{"type":"qcode","data":"a"}}}]}}\n' >> "${WORK}/storm.json"
    i=$((i + 1))
done
drivers_qmp_stream "${WORK}/qmp.sock" "${WORK}/storm.json"
drivers_wait_log "${WORK}/raw.log" "REUNIX_DRV_KBD_" 35 || true

drivers_kill_pid "${QPID}"
QPID=""
exec 3>&-
mkdir -p "$(dirname "${LOG}")"
tr -d '\000' < "${WORK}/raw.log" > "${LOG}"

if grep -q "REUNIX_DRV_KBD_OK" "${LOG}"; then
    echo "PASS drivers-kbd"
    exit 0
fi

echo "FAIL drivers-kbd" >&2
grep -E "^(KBD|FAIL|REUNIX_DRV)" "${LOG}" >&2 || true
tail -20 "${LOG}" >&2
exit 1
