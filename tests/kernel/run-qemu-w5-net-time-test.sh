#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# W5 network configuration and time synchronization verification in QEMU:
# netcfg applies /etc/net.conf over the NE2000 ISA NIC, writes resolv.conf,
# and ntpdate sets the kernel clock from a host-side SNTP responder.
set -eu

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
VERSION_STR="$(tr -d '[:space:]' < "${ROOT_DIR}/VERSION")"
VERSION_NUM="$(printf '%s' "${VERSION_STR}" | sed -n '1s/-[^-]*$//p')"
ARTIFACT_ID="${VERSION_NUM}"
case "${VERSION_STR}" in
    *-v[0-9]*) ARTIFACT_ID="${VERSION_STR##*-}-${VERSION_NUM}" ;;
    *) ;;
esac
IMAGE="${REUNIX_IMAGE:-${ROOT_DIR}/build-x86/reunix-${ARTIFACT_ID}-x86.img}"
V7FS="${ROOT_DIR}/build/v7fs_tool"
WORK_DIR="$(mktemp -d)"
NTP_PORT="${REUNIX_NTP_PORT:-21123}"
NTP_EPOCH=1700000000

cleanup() {
    if [ -n "${NTP_PID:-}" ]; then kill "${NTP_PID}" 2>/dev/null || true; fi
    rm -rf "${WORK_DIR}"
}
trap cleanup EXIT

if ! command -v qemu-system-i386 >/dev/null 2>&1; then
    echo "missing qemu-system-i386" >&2
    exit 2
fi
if [ ! -f "${IMAGE}" ]; then
    echo "build the image first: ./tools/build-reunix-image.sh" >&2
    exit 2
fi

cc -Wall -Wextra -o "${WORK_DIR}/host_ntp_server" \
    "${ROOT_DIR}/tests/networking/host_ntp_server.c"
"${WORK_DIR}/host_ntp_server" "${NTP_PORT}" "${NTP_EPOCH}" > "${WORK_DIR}/host_ntp.log" 2>&1 &
NTP_PID=$!
sleep 1

cp "${IMAGE}" "${WORK_DIR}/test.img"
"${V7FS}" mknod "${WORK_DIR}/test.img" a /dev/sr0 020666 3 0
cat > "${WORK_DIR}/profile" <<'EOF'
PATH=/usr/bin:/bin
export PATH
/etc/mount /dev/hd0e /usr >/dev/null 2>&1
exec /bin/sh < /dev/sr0 > /dev/sr0 2>&1
EOF
"${V7FS}" put "${WORK_DIR}/test.img" a "${WORK_DIR}/profile" /.profile 0755

LOG="${WORK_DIR}/serial.log"
(
    sleep 14
    printf '/usr/bin/netcfg show\n'
    sleep 2
    printf '/usr/bin/netcfg apply\n'
    sleep 2
    printf '/usr/bin/netcfg show\n'
    sleep 2
    printf '/bin/cat /etc/resolv.conf\n'
    sleep 2
    printf '/usr/bin/ntpdate -p %s 10.0.2.2\n' "${NTP_PORT}"
    sleep 3
    printf '/usr/bin/ntpdate -q -p %s 10.0.2.2\n' "${NTP_PORT}"
    sleep 3
) | timeout 90 qemu-system-i386 -M pc -m 1024 \
        -rtc base=2020-01-01T00:00:00 \
        -drive file="${WORK_DIR}/test.img",format=raw,media=disk \
        -netdev user,id=n0 -device ne2k_isa,netdev=n0,iobase=0x300,irq=9 \
        -vga std -display none -serial stdio -monitor none > "${LOG}" 2>&1 || true

fail=0
check() {
    pattern="$1"
    if ! grep -a -q "$pattern" "${LOG}"; then
        echo "missing marker: $pattern" >&2
        fail=1
    fi
}

check 'NETCFG_STATE up=1 address=10.0.2.15'
check 'NETCFG_APPLIED up=1 address=10.0.2.15 netmask=255.255.255.0 gateway=10.0.2.2 nameserver=10.0.2.3'
check 'nameserver 10.0.2.3'
check "NTPDATE_OK server=10.0.2.2 unix=${NTP_EPOCH}"
check 'NTPDATE_OK query_only=1'
if ! grep -a -q 'HOST_NTP_REPLIED' "${WORK_DIR}/host_ntp.log"; then
    echo "missing host SNTP reply" >&2
    fail=1
fi

if [ "${fail}" -ne 0 ]; then
    echo "FAIL kernel-w5-net-time" >&2
    tr -d '\000' < "${LOG}" | tail -50 >&2
    cat "${WORK_DIR}/host_ntp.log" >&2 || true
    exit 1
fi
echo "PASS kernel-w5-net-time"
