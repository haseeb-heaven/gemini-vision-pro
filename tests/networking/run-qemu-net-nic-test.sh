#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# End-to-end QEMU user-mode networking test with the ISA NE2000 driver:
# loopback regression, ifconfig, ICMP ping to the slirp gateway, UDP and TCP
# against host-controlled endpoints (10.0.2.2 -> host loopback).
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
TCP_PORT="${REUNIX_NET_TCP_PORT:-23456}"
UDP_PORT="${REUNIX_NET_UDP_PORT:-23457}"

cleanup() {
    if [ -n "${TCP_PID:-}" ]; then kill "${TCP_PID}" 2>/dev/null || true; fi
    if [ -n "${UDP_PID:-}" ]; then kill "${UDP_PID}" 2>/dev/null || true; fi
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
"${SYSROOT_CC}" -I"${ROOT_DIR}/os/user/include" -Wall -Wextra \
    -o "${WORK_DIR}/inettest" "${ROOT_DIR}/os/user/cmd_inettest.c"
"${SYSROOT_CC}" -I"${ROOT_DIR}/os/user/include" -Wall -Wextra \
    -o "${WORK_DIR}/ping" "${ROOT_DIR}/os/user/cmd_ping.c"
"${SYSROOT_CC}" -I"${ROOT_DIR}/os/user/include" -Wall -Wextra \
    -o "${WORK_DIR}/ifconfig" "${ROOT_DIR}/os/user/cmd_ifconfig.c"
"${SYSROOT_CC}" -I"${ROOT_DIR}/os/user/include" -Wall -Wextra \
    -o "${WORK_DIR}/netstat" "${ROOT_DIR}/os/user/cmd_netstat.c"
"${SYSROOT_CC}" -I"${ROOT_DIR}/os/user/include" -Wall -Wextra \
    -o "${WORK_DIR}/arp" "${ROOT_DIR}/os/user/cmd_arp.c"
"${SYSROOT_CC}" -I"${ROOT_DIR}/os/user/include" -Wall -Wextra \
    -o "${WORK_DIR}/route" "${ROOT_DIR}/os/user/cmd_route.c"
cc -Wall -Wextra -o "${WORK_DIR}/host_endpoint" \
    "${ROOT_DIR}/tests/networking/host_endpoint.c"

cp "${IMAGE}" "${WORK_DIR}/test.img"
for tool in nettest inettest ping ifconfig netstat arp route; do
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

"${WORK_DIR}/host_endpoint" tcp-server "${TCP_PORT}" > "${WORK_DIR}/host_tcp.log" 2>&1 &
TCP_PID=$!
"${WORK_DIR}/host_endpoint" udp-server "${UDP_PORT}" > "${WORK_DIR}/host_udp.log" 2>&1 &
UDP_PID=$!
sleep 1

LOG="${WORK_DIR}/serial.log"
(
    sleep 12
    printf '/usr/bin/inettest\n'
    sleep 3
    printf '/usr/bin/ifconfig 10.0.2.15 255.255.255.0 10.0.2.2\n'
    sleep 1
    printf '/usr/bin/ping 10.0.2.2 2\n'
    sleep 5
    printf '/usr/bin/nettest tcpclient 10.0.2.2 %s\n' "${TCP_PORT}"
    sleep 6
    printf '/usr/bin/nettest udpclient 10.0.2.2 %s\n' "${UDP_PORT}"
    sleep 6
    printf '/usr/bin/arp\n'
    sleep 1
    printf '/usr/bin/route\n'
    sleep 1
    printf '/usr/bin/netstat\n'
    sleep 2
) | timeout 120 qemu-system-i386 -M pc -m 1024 -rtc base=utc \
        -drive file="${WORK_DIR}/test.img",format=raw,media=disk \
        -nic none -netdev user,id=n0 \
        -device ne2k_isa,netdev=n0,iobase=0x300,irq=9 \
        -object filter-dump,id=f1,netdev=n0,file="${WORK_DIR}/net.pcap" \
        -vga std -display none -serial stdio -monitor none > "${LOG}" 2>&1 || true

sleep 1
if [ -n "${REUNIX_EVIDENCE_DIR:-}" ]; then
    mkdir -p "${REUNIX_EVIDENCE_DIR}"
    cp "${PCAP:-${WORK_DIR}/net.pcap}" "${REUNIX_EVIDENCE_DIR}/net-nic.pcap" 2>/dev/null || true
    cp "${LOG}" "${REUNIX_EVIDENCE_DIR}/net-nic-serial.log" 2>/dev/null || true
fi
ok=1
for marker in REUNIX_AF_INET_OK REUNIX_IFCONFIG_SET_OK REUNIX_PING_OK \
              REUNIX_NETTEST_TCP_CLIENT_OK REUNIX_NETTEST_UDP_CLIENT_OK \
              REUNIX_ARP_OK REUNIX_ROUTE_OK REUNIX_NETSTAT_OK; do
    if grep -q "${marker}" "${LOG}"; then
        echo "OK ${marker}"
    else
        echo "MISSING ${marker}"
        ok=0
    fi
done
if grep -q "inet 10.0.2.15 netmask 255.255.255.0 gateway 10.0.2.2" "${LOG}"; then
    echo "OK IFCONFIG_OCTETS"
else
    echo "MISSING IFCONFIG_OCTETS"
    ok=0
fi
if grep -q "HOST_TCP_SERVER_OK" "${WORK_DIR}/host_tcp.log" 2>/dev/null; then
    echo "OK HOST_TCP_SERVER_OK"
else
    echo "MISSING HOST_TCP_SERVER_OK"
    ok=0
fi
if grep -q "HOST_UDP_SERVER_OK" "${WORK_DIR}/host_udp.log" 2>/dev/null; then
    echo "OK HOST_UDP_SERVER_OK"
else
    echo "MISSING HOST_UDP_SERVER_OK"
    ok=0
fi
if [ -s "${WORK_DIR}/net.pcap" ] && python3 "${ROOT_DIR}/tests/networking/pcap_summary.py" --require eth,arp,ipv4,icmp,udp,tcp "${WORK_DIR}/net.pcap"; then
    echo "OK PCAP_PROTOCOLS"
else
    echo "MISSING PCAP_PROTOCOLS"
    ok=0
fi
if [ "${ok}" -eq 1 ]; then
    echo "PASS kernel-net-nic"
    exit 0
fi
echo "FAIL kernel-net-nic" >&2
echo "--- host tcp ---" >&2; cat "${WORK_DIR}/host_tcp.log" >&2 || true
echo "--- host udp ---" >&2; cat "${WORK_DIR}/host_udp.log" >&2 || true
echo "--- serial tail ---" >&2
tr -d '\000' < "${LOG}" | tail -60 >&2
exit 1
