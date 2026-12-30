#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Socket API semantics over the QEMU NE2000 NIC: socket options, SO_RCVTIMEO,
# O_NONBLOCK, nonblocking connect/accept, poll, select and TCP half-close.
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
UDP_PORT="${REUNIX_NET_UDP_PORT:-23471}"
TCP_PORT="${REUNIX_NET_TCP_PORT:-23472}"
HALF_PORT="${REUNIX_NET_HALF_PORT:-23473}"
ACCEPT_PORT="${REUNIX_NET_ACCEPT_PORT:-23474}"
STALL_PORT="${REUNIX_NET_STALL_PORT:-23475}"

cleanup() {
    for pid in ${UDP_PID:-} ${TCP_PID:-} ${HALF_PID:-} ${STALL_PID:-}; do
        kill "${pid}" 2>/dev/null || true
    done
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
    -o "${WORK_DIR}/sockapi" "${ROOT_DIR}/os/user/cmd_sockapi.c"
"${SYSROOT_CC}" -I"${ROOT_DIR}/os/user/include" -Wall -Wextra \
    -o "${WORK_DIR}/ifconfig" "${ROOT_DIR}/os/user/cmd_ifconfig.c"
cc -Wall -Wextra -o "${WORK_DIR}/host_endpoint" \
    "${ROOT_DIR}/tests/networking/host_endpoint.c"

cp "${IMAGE}" "${WORK_DIR}/test.img"
for tool in sockapi ifconfig; do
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

"${WORK_DIR}/host_endpoint" udp-echo-server "${UDP_PORT}" \
    > "${WORK_DIR}/host_udp.log" 2>&1 &
UDP_PID=$!
"${WORK_DIR}/host_endpoint" tcp-echo-server "${TCP_PORT}" \
    > "${WORK_DIR}/host_tcp.log" 2>&1 &
TCP_PID=$!
"${WORK_DIR}/host_endpoint" tcp-halfclose-server "${HALF_PORT}" \
    > "${WORK_DIR}/host_half.log" 2>&1 &
HALF_PID=$!
"${WORK_DIR}/host_endpoint" tcp-stall-server "${STALL_PORT}" \
    > "${WORK_DIR}/host_stall.log" 2>&1 &
STALL_PID=$!
sleep 1

LOG="${WORK_DIR}/serial.log"
PCAP="${WORK_DIR}/net.pcap"
(
    sleep 12
    printf '/usr/bin/ifconfig 10.0.2.15 255.255.255.0 10.0.2.2\n'
    sleep 1
    printf '/usr/bin/sockapi 10.0.2.2 %s %s %s 10.0.2.15 %s %s\n' \
        "${UDP_PORT}" "${TCP_PORT}" "${HALF_PORT}" "${ACCEPT_PORT}" \
        "${STALL_PORT}"
    sleep 20
) | qemu-system-i386 -M pc -m 1024 -rtc base=utc \
        -drive file="${WORK_DIR}/test.img",format=raw,media=disk \
        -nic none -netdev user,id=n0 \
        -device ne2k_isa,netdev=n0,iobase=0x300,irq=9 \
        -object filter-dump,id=f1,netdev=n0,file="${PCAP}" \
        -vga std -display none -serial stdio -monitor none > "${LOG}" 2>&1 &
QEMU_PID=$!
guest_done=0
waited=0
while [ "${waited}" -lt 60 ]; do
    if grep -q 'REUNIX_SOCKAPI_OK' "${LOG}" 2>/dev/null ||
       grep -q 'SOCKAPI_FAILURES' "${LOG}" 2>/dev/null ||
       grep -q 'SOCKAPI_BAD_ARGS' "${LOG}" 2>/dev/null; then
        guest_done=1
        break
    fi
    if ! kill -0 "${QEMU_PID}" 2>/dev/null; then
        break
    fi
    sleep 1
    waited=$((waited + 1))
done
if [ "${guest_done}" -eq 1 ]; then
    sleep 7
fi
kill "${QEMU_PID}" 2>/dev/null || true
wait "${QEMU_PID}" 2>/dev/null || true
if [ "${guest_done}" -ne 1 ]; then
    echo "TIMEOUT kernel-net-sockapi: guest did not complete within 60s" >&2
fi
sleep 1
if [ -n "${REUNIX_EVIDENCE_DIR:-}" ]; then
    mkdir -p "${REUNIX_EVIDENCE_DIR}"
    cp "${PCAP:-${WORK_DIR}/net.pcap}" "${REUNIX_EVIDENCE_DIR}/net-sockapi.pcap" 2>/dev/null || true
    cp "${LOG}" "${REUNIX_EVIDENCE_DIR}/net-sockapi-serial.log" 2>/dev/null || true
fi
ok=1
if grep -q 'REUNIX_SOCKAPI_OK' "${LOG}"; then
    echo "OK REUNIX_SOCKAPI_OK"
else
    echo "MISSING REUNIX_SOCKAPI_OK"
    ok=0
fi
if ! grep -q 'SOCKAPI_STEP_FAIL' "${LOG}"; then
    echo "OK SOCKAPI_STEPS"
else
    echo "MISSING SOCKAPI_STEPS"
    ok=0
fi
if grep -q 'HOST_UDP_ECHO_GOT' "${WORK_DIR}/host_udp.log" 2>/dev/null; then
    echo "OK HOST_UDP_ECHO"
else
    echo "MISSING HOST_UDP_ECHO"
    ok=0
fi
if grep -q 'HOST_TCP_ECHO_GOT' "${WORK_DIR}/host_tcp.log" 2>/dev/null; then
    echo "OK HOST_TCP_ECHO"
else
    echo "MISSING HOST_TCP_ECHO"
    ok=0
fi
if grep -q 'HOST_TCP_HALFCLOSE_OK' "${WORK_DIR}/host_half.log" 2>/dev/null; then
    echo "OK HOST_TCP_HALFCLOSE"
else
    echo "MISSING HOST_TCP_HALFCLOSE"
    ok=0
fi
if grep -q 'HOST_TCP_STALL_READY' "${WORK_DIR}/host_stall.log" 2>/dev/null; then
    echo "OK HOST_TCP_STALL"
else
    echo "MISSING HOST_TCP_STALL"
    ok=0
fi
if [ -s "${PCAP}" ] && python3 "${ROOT_DIR}/tests/networking/pcap_summary.py" --require eth,arp,ipv4,udp,tcp "${PCAP}"; then
    echo "OK PCAP_PROTOCOLS"
else
    echo "MISSING PCAP_PROTOCOLS"
    ok=0
fi
if [ "${ok}" -eq 1 ]; then
    echo "PASS kernel-net-sockapi"
    exit 0
fi
echo "FAIL kernel-net-sockapi" >&2
echo "--- host udp ---" >&2; cat "${WORK_DIR}/host_udp.log" >&2 || true
echo "--- host tcp ---" >&2; cat "${WORK_DIR}/host_tcp.log" >&2 || true
echo "--- host half ---" >&2; cat "${WORK_DIR}/host_half.log" >&2 || true
echo "--- host stall ---" >&2; cat "${WORK_DIR}/host_stall.log" >&2 || true
failing_step="$(tr -d '\000' < "${LOG}" | grep -m1 'SOCKAPI_STEP_FAIL' || true)"
if [ -n "${failing_step}" ]; then
    echo "--- failing steps ---" >&2
    tr -d '\000' < "${LOG}" | grep 'SOCKAPI_STEP_FAIL' >&2 || true
fi
echo "--- serial tail ---" >&2
tr -d '\000' < "${LOG}" |
    grep -v 'qemu-system-i386: terminating on signal' |
    tail -100 >&2
if [ -n "${failing_step}" ]; then
    echo "FAIL kernel-net-sockapi: ${failing_step}" >&2
else
    echo "FAIL kernel-net-sockapi: no failing step marker (guest did not finish)" >&2
fi
exit 1
