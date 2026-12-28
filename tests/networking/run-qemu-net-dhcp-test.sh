#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# End-to-end QEMU DHCP test against the QEMU user-net DHCP server:
# configure a stale address, run dhclient, then verify DNS and TCP with the
# leased address/configuration.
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
TCP_PORT="${REUNIX_NET_TCP_PORT:-23467}"

cleanup() {
    if [ -n "${TCP_PID:-}" ]; then kill "${TCP_PID}" 2>/dev/null || true; fi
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
for tool in dhclient ifconfig nslookup nettest; do
    "${SYSROOT_CC}" -I"${ROOT_DIR}/os/user/include" -Wall -Wextra \
        -o "${WORK_DIR}/${tool}" "${ROOT_DIR}/os/user/cmd_${tool}.c"
done
cc -Wall -Wextra -o "${WORK_DIR}/host_endpoint" \
    "${ROOT_DIR}/tests/networking/host_endpoint.c"

cp "${IMAGE}" "${WORK_DIR}/test.img"
for tool in dhclient ifconfig nslookup nettest; do
    "${V7FS}" put "${WORK_DIR}/test.img" e "${WORK_DIR}/${tool}" "/bin/${tool}" 0755
done
"${V7FS}" mknod "${WORK_DIR}/test.img" a /dev/sr0 020666 3 0
cat > "${WORK_DIR}/profile" <<'EOG'
PATH=/usr/bin:/bin
export PATH
/etc/mount /dev/hd0e /usr >/dev/null 2>&1
exec /bin/sh < /dev/sr0 > /dev/sr0 2>&1
EOG
"${V7FS}" put "${WORK_DIR}/test.img" a "${WORK_DIR}/profile" /.profile 0755

"${WORK_DIR}/host_endpoint" tcp-server "${TCP_PORT}" \
    > "${WORK_DIR}/host_tcp.log" 2>&1 &
TCP_PID=$!
sleep 1

LOG="${WORK_DIR}/serial.log"
PCAP="${WORK_DIR}/net.pcap"
(
    sleep 12
    printf '/usr/bin/ifconfig 10.0.2.16 255.255.255.0 10.0.2.2\n'
    sleep 2
    printf '/usr/bin/dhclient --renew\n'
    sleep 9
    printf '/usr/bin/ifconfig\n'
    sleep 1
    printf '/usr/bin/nslookup example.com\n'
    sleep 4
    printf '/usr/bin/nettest tcpclient 10.0.2.2 %s\n' "${TCP_PORT}"
    sleep 6
) | timeout 70 qemu-system-i386 -M pc -m 1024 -rtc base=utc \
        -drive file="${WORK_DIR}/test.img",format=raw,media=disk \
        -nic none -netdev user,id=n0 \
        -device ne2k_isa,netdev=n0,iobase=0x300,irq=9 \
        -object filter-dump,id=f1,netdev=n0,file="${PCAP}" \
        -vga std -display none -serial stdio -monitor none > "${LOG}" 2>&1 || true

sleep 1
if [ -n "${REUNIX_EVIDENCE_DIR:-}" ]; then
    mkdir -p "${REUNIX_EVIDENCE_DIR}"
    cp "${PCAP:-${WORK_DIR}/net.pcap}" "${REUNIX_EVIDENCE_DIR}/net-dhcp.pcap" 2>/dev/null || true
    cp "${LOG}" "${REUNIX_EVIDENCE_DIR}/net-dhcp-serial.log" 2>/dev/null || true
fi
ok=1
if grep -q 'REUNIX_DHCP_OK' "${LOG}" &&
   grep -q 'DHCP_LEASE address=10.0.2.15' "${LOG}"; then
    echo "OK DHCP_LEASE"
else
    echo "MISSING DHCP_LEASE"
    ok=0
fi
if grep -q 'REUNIX_DHCP_RENEW_OK' "${LOG}" &&
   grep -q 'DHCP_RENEW address=10.0.2.15' "${LOG}"; then
    echo "OK DHCP_RENEW"
else
    echo "MISSING DHCP_RENEW"
    ok=0
fi
if grep -q 'net 10.0.2.15 netmask 255.255.255.0 gateway 10.0.2.2' "${LOG}"; then
    echo "OK DHCP_APPLIED_TO_INTERFACE"
else
    echo "MISSING DHCP_APPLIED_TO_INTERFACE"
    ok=0
fi
if grep -q 'NSLOOKUP_OK name=example.com address=' "${LOG}"; then
    echo "OK DHCP_DNS"
else
    echo "MISSING DHCP_DNS"
    ok=0
fi
if grep -q 'REUNIX_NETTEST_TCP_CLIENT_OK' "${LOG}" &&
   grep -q 'HOST_TCP_SERVER_OK' "${WORK_DIR}/host_tcp.log" 2>/dev/null; then
    echo "OK DHCP_TCP_CLIENT"
else
    echo "MISSING DHCP_TCP_CLIENT"
    ok=0
fi
if [ -s "${PCAP}" ] && python3 "${ROOT_DIR}/tests/networking/pcap_summary.py" --require eth,arp,ipv4,udp,tcp "${PCAP}"; then
    echo "OK PCAP_PROTOCOLS"
else
    echo "MISSING PCAP_PROTOCOLS"
    ok=0
fi
if [ "${ok}" -eq 1 ]; then
    echo "PASS kernel-net-dhcp"
    exit 0
fi
echo "FAIL kernel-net-dhcp" >&2
echo "--- host tcp ---" >&2; cat "${WORK_DIR}/host_tcp.log" >&2 || true
echo "--- serial tail ---" >&2
tr -d '\000' < "${LOG}" | tail -80 >&2
exit 1
