#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# RTC boundary and error-injection tests: epoch 0, year-2000 rollover, the
# 32-bit signed epoch limit, and an out-of-range CMOS date that must be
# rejected instead of wrapping kernel time negative.
set -eu

ROOT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)"
. "${ROOT_DIR}/tests/drivers/common.sh"

IMAGE="$(drivers_image_path)"
WORK="$(mktemp -d)"
QPID=""
LOG="${ROOT_DIR}/build-x86/drivers-drv-rtc-edge.log"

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

: > "${LOG}"
failures=0

boot_once() {
    name="$1"
    date="$2"
    cp "${IMAGE}" "${WORK}/test-${name}.img"
    "${ROOT_DIR}/build/v7fs_tool" put "${WORK}/test-${name}.img" a \
        "${ROOT_DIR}/tests/boot/serial-shell.profile" /.profile 0755
    raw="${WORK}/${name}.log"
    : > "${raw}"
    qemu-system-i386 -M pc -m 1024 -rtc "base=${date}" \
        -drive "file=${WORK}/test-${name}.img,format=raw,media=disk" \
        -vga std -display none -serial "file:${raw}" -monitor none \
        >/dev/null 2>&1 &
    QPID=$!
    drivers_wait_log "${raw}" "REUNIX_RTC_" 25 || true
    drivers_kill_pid "${QPID}"
    QPID=""
    tr -d '\000' < "${raw}" > "${WORK}/${name}.clean"
    rm -f "${WORK}/test-${name}.img" "${raw}"
    line="$(grep -m1 'REUNIX_RTC_' "${WORK}/${name}.clean" || true)"
    printf '%s: %s\n' "${name}" "${line}" >> "${LOG}"
}

# The guest RTC advances during firmware and kernel boot, so OK cases allow a
# small window rather than an exact second.
boot_ok_range() {
    name="$1"
    date="$2"
    min="$3"
    max="$4"
    boot_once "${name}" "${date}"
    line="$(grep -m1 'REUNIX_RTC_' "${WORK}/${name}.clean" || true)"
    utc="$(printf '%s' "${line}" | sed -n 's/.*utc=\([0-9][0-9]*\).*/\1/p')"
    if printf '%s' "${line}" | grep -q 'REUNIX_RTC_OK' &&
       [ -n "${utc}" ] && [ "${utc}" -ge "${min}" ] && [ "${utc}" -le "${max}" ]; then
        return 0
    fi
    failures=$((failures + 1))
    printf 'FAIL %s expected OK utc in [%s,%s] got "%s"\n' "${name}" "${min}" "${max}" "${line}" >&2
    return 1
}

boot_expect() {
    name="$1"
    date="$2"
    expect="$3"
    boot_once "${name}" "${date}"
    line="$(grep -m1 'REUNIX_RTC_' "${WORK}/${name}.clean" || true)"
    if printf '%s' "${line}" | grep -qF "${expect}"; then
        return 0
    fi
    failures=$((failures + 1))
    printf 'FAIL %s expected "%s" got "%s"\n' "${name}" "${expect}" "${line}" >&2
    return 1
}

boot_ok_range epoch 1970-01-01T00:00:00 0 30 || true
boot_ok_range y2k-rollover 1999-12-31T23:59:50 946684790 946684850 || true
boot_ok_range y2038-max 2038-01-19T03:14:00 2147483640 2147483647 || true
boot_expect y2038-over 2038-01-19T03:14:10 "REUNIX_RTC_INVALID (range)" || true

cat "${LOG}"

if [ "${failures}" -eq 0 ]; then
    echo "PASS drivers-rtc-edge"
    exit 0
fi
echo "FAIL drivers-rtc-edge failures=${failures}" >&2
exit 1
