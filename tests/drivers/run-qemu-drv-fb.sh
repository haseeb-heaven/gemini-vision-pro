#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Verify /dev/fb0 framebuffer geometry, blit/write, pointer validation,
# RTC/memory/CPU ioctls, and PIT tick timing in headless QEMU.
set -eu

ROOT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)"
. "${ROOT_DIR}/tests/drivers/common.sh"

IMAGE="$(drivers_image_path)"
WORK="$(mktemp -d)"
QPID=""
LOG="${ROOT_DIR}/build-x86/drivers-drv-fb.log"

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

drivers_build_guest "${ROOT_DIR}/tests/drivers/drv_fb.c" "${WORK}/drv_fb"
drivers_prepare_image "${IMAGE}" "${WORK}/test.img" "${WORK}/drv_fb" drv_fb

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
printf '/usr/bin/drv_fb\n' >&3

pixel_ok=0
if drivers_wait_log "${WORK}/raw.log" "FB_FRAME_READY" 20; then
    drivers_qmp "${WORK}/qmp.sock" "{\"execute\":\"screendump\",\"arguments\":{\"filename\":\"${WORK}/shot.ppm\"}}"
    if [ -f "${WORK}/shot.ppm" ]; then
        size=$(wc -c < "${WORK}/shot.ppm" | tr -d ' ')
        header=$((size - 1280 * 720 * 3))
        offset=$((header + (10 * 1280 + 10) * 3))
        rgb=$(od -An -tu1 -j "${offset}" -N 3 "${WORK}/shot.ppm" | tr -s ' \n' ' ' | sed 's/^ //; s/ $//')
        echo "screendump_pixel=${rgb} (expect 18 52 86)"
        if [ "${rgb}" = "18 52 86" ]; then
            pixel_ok=1
        fi
    fi
fi

found=0
if drivers_wait_log "${WORK}/raw.log" "REUNIX_DRV_FB_" 30; then
    found=1
fi

drivers_kill_pid "${QPID}"
QPID=""
exec 3>&-
mkdir -p "$(dirname "${LOG}")"
tr -d '\000' < "${WORK}/raw.log" > "${LOG}"

if [ "${found}" -eq 1 ] && grep -q "REUNIX_DRV_FB_OK" "${LOG}" && [ "${pixel_ok}" -eq 1 ]; then
    echo "PASS drivers-fb"
    exit 0
fi

echo "FAIL drivers-fb" >&2
grep -E "^(ok|FAIL|FBINFO|FB_MEM|FB_TIME|FB_CPU|BADPTR|BLIT|FBWRITE|WAIT_TICK|FB_FRAME)" "${LOG}" >&2 || true
tail -30 "${LOG}" >&2
exit 1
