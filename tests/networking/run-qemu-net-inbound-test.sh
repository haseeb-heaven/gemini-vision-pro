#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Inbound TCP test: guest listens on its NE2000 address and a host client
# connects through QEMU user-mode hostfwd.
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
SYSROOT_CC="${ROOT_DIR}/build-x86/sysroot/bin/i386-trueunix-cc"
WORK_DIR="$(mktemp -d)"
HOST_PORT="${REUNIX_NET_INBOUND_PORT:-23458}"
GUEST_PORT=23458

cleanup() {
    rm -rf "${WORK_DIR}"
}
trap cleanup EXIT

if ! command -v qemu-system-i386 >/dev/null 2>&1; then
    echo "missing qemu-system-i386" >&2
    exit 2
fi
if [ ! -f "${IMAGE}" ] || [ ! -x "${V7FS}" ]; then
    echo "build the image first: ./tools/build-reunix-image.sh" >&2
    exit 2
fi

"${ROOT_DIR}/tools/build-trueunix-sysroot.sh" >/dev/null
"${SYSROOT_CC}" -I"${ROOT_DIR}/os/user/include" -Wall -Wextra \
    -o "${WORK_DIR}/nettest" "${ROOT_DIR}/os/user/cmd_nettest.c"
cc -Wall -Wextra -o "${WORK_DIR}/host_endpoint" \
    "${ROOT_DIR}/tests/networking/host_endpoint.c"

cp "${IMAGE}" "${WORK_DIR}/test.img"
"${V7FS}" put "${WORK_DIR}/test.img" e "${WORK_DIR}/nettest" /bin/nettest 0755
"${V7FS}" mknod "${WORK_DIR}/test.img" a /dev/sr0 020666 3 0
cat > "${WORK_DIR}/profile" <<'EOG'
PATH=/usr/bin:/bin
export PATH
/etc/mount /dev/hd0e /usr >/dev/null 2>&1
exec /bin/sh < /dev/sr0 > /dev/sr0 2>&1
EOG
"${V7FS}" put "${WORK_DIR}/test.img" a "${WORK_DIR}/profile" /.profile 0755

LOG="${WORK_DIR}/serial.log"
(
    sleep 12
    printf '/usr/bin/nettest tcpserver 10.0.2.15 %s\n' "${GUEST_PORT}"
    sleep 25
) | timeout 55 qemu-system-i386 -M pc -m 1024 -rtc base=utc \
        -drive file="${WORK_DIR}/test.img",format=raw,media=disk \
        -nic none -netdev "user,id=n0,hostfwd=tcp:127.0.0.1:${HOST_PORT}-:${GUEST_PORT}" \
        -device ne2k_isa,netdev=n0,iobase=0x300,irq=9 \
        -object filter-dump,id=f1,netdev=n0,file="${WORK_DIR}/net.pcap" \
        -vga std -display none -serial stdio -monitor none > "${LOG}" 2>&1 &
QPID=$!
sleep 16
"${WORK_DIR}/host_endpoint" tcp-client "${HOST_PORT}" > "${WORK_DIR}/client.log" 2>&1 || true
wait "${QPID}" 2>/dev/null || true

if [ -n "${REUNIX_EVIDENCE_DIR:-}" ]; then
    mkdir -p "${REUNIX_EVIDENCE_DIR}"
    cp "${WORK_DIR}/net.pcap" "${REUNIX_EVIDENCE_DIR}/net-inbound.pcap" 2>/dev/null || true
    cp "${LOG}" "${REUNIX_EVIDENCE_DIR}/net-inbound-serial.log" 2>/dev/null || true
fi

if grep -q "REUNIX_NETTEST_TCP_SERVER_OK" "${LOG}" &&
   grep -q "HOST_TCP_CLIENT_OK" "${WORK_DIR}/client.log"; then
    echo "OK guest TCP accept/echo"
else
    echo "MISSING guest TCP accept/echo" >&2
    echo "--- host client ---" >&2; cat "${WORK_DIR}/client.log" >&2 || true
    echo "--- serial tail ---" >&2
    tr -d '\000' < "${LOG}" | tail -40 >&2
    exit 1
fi
if [ -s "${WORK_DIR}/net.pcap" ] && python3 "${ROOT_DIR}/tests/networking/pcap_summary.py" --require eth,arp,ipv4,tcp "${WORK_DIR}/net.pcap"; then
    echo "OK PCAP_PROTOCOLS"
else
    echo "MISSING PCAP_PROTOCOLS" >&2
    exit 1
fi
echo "PASS kernel-net-inbound"
exit 0
echo "FAIL kernel-net-inbound" >&2
echo "--- host client ---" >&2; cat "${WORK_DIR}/client.log" >&2 || true
echo "--- serial tail ---" >&2
tr -d '\000' < "${LOG}" | tail -40 >&2
exit 1
