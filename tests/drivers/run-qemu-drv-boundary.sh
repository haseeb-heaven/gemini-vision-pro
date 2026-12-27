#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Driver error-injection and boundary QEMU test.
set -eu

ROOT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)"
. "${ROOT_DIR}/tests/drivers/common.sh"

VERSION_STR="$(tr -d '[:space:]' < "${ROOT_DIR}/VERSION")"
VERSION_NUM="$(printf '%s' "${VERSION_STR}" | sed -n '1s/-[^-]*$//p')"
ARTIFACT_ID="${VERSION_NUM}"
case "${VERSION_STR}" in
    *-v[0-9]*) ARTIFACT_ID="${VERSION_STR##*-}-${VERSION_NUM}" ;;
    *) ;;
esac
IMAGE="${REUNIX_IMAGE:-${ROOT_DIR}/build-x86/reunix-${ARTIFACT_ID}-x86.img}"
WORK="$(mktemp -d)"
QPID=""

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

drivers_build_guest "${ROOT_DIR}/tests/drivers/drv_boundary.c" "${WORK}/drv_boundary"
drivers_prepare_image "${IMAGE}" "${WORK}/test.img" "${WORK}/drv_boundary" drv_boundary

mkfifo "${WORK}/serial.in"
: > "${WORK}/raw.log"
qemu-system-i386 -M pc -m 1024 -rtc base=utc \
    -drive "file=${WORK}/test.img,format=raw,media=disk" \
    -vga std -display none -serial stdio -monitor none \
    < "${WORK}/serial.in" > "${WORK}/raw.log" 2>&1 &
QPID=$!
exec 3>"${WORK}/serial.in"

sleep 10
printf '/usr/bin/drv_boundary\n' >&3

found=0
if drivers_wait_log "${WORK}/raw.log" "REUNIX_DRV_BOUNDARY_" 30; then
    found=1
fi
drivers_kill_pid "${QPID}"
QPID=""
exec 3>&-
tr -d '\000' < "${WORK}/raw.log" > "${WORK}/clean.log"

if [ "${found}" -eq 1 ] && grep -q "REUNIX_DRV_BOUNDARY_OK" "${WORK}/clean.log"; then
    echo "PASS drivers-boundary"
    exit 0
fi
echo "FAIL drivers-boundary" >&2
grep -E "^(ok|FAIL|skip|REUNIX_DRV_BOUNDARY)" "${WORK}/clean.log" >&2 || true
tail -30 "${WORK}/clean.log" >&2
exit 1
