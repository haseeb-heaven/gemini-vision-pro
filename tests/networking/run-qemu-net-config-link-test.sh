#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Interface configuration, route management, link loss and reconnect over the
# QEMU NE2000 NIC. QMP set_link toggles the emulated link while the guest pings.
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

cleanup() {
    if [ -n "${QPID:-}" ]; then kill "${QPID}" 2>/dev/null || true; fi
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
for tool in ifconfig route ping; do
    "${SYSROOT_CC}" -I"${ROOT_DIR}/os/user/include" -Wall -Wextra \
        -o "${WORK_DIR}/${tool}" "${ROOT_DIR}/os/user/cmd_${tool}.c"
done

cp "${IMAGE}" "${WORK_DIR}/test.img"
for tool in ifconfig route ping; do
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

LOG="${WORK_DIR}/serial.log"
PCAP="${WORK_DIR}/net.pcap"
QMP="${WORK_DIR}/qmp.sock"
SERIAL="${WORK_DIR}/serial.in"
mkfifo "${SERIAL}"

timeout 90 qemu-system-i386 -M pc -m 1024 -rtc base=utc \
    -drive file="${WORK_DIR}/test.img",format=raw,media=disk \
    -nic none -netdev user,id=n0 \
    -device ne2k_isa,id=nic0,netdev=n0,iobase=0x300,irq=9 \
    -object filter-dump,id=f1,netdev=n0,file="${PCAP}" \
    -qmp "unix:${QMP},server=on,wait=off" \
    -vga std -display none -serial stdio -monitor none \
    < "${SERIAL}" > "${LOG}" 2>&1 &
QPID=$!
exec 3>"${SERIAL}"

qmp_link() {
    python3 - "${QMP}" "$1" <<'PY'
import json, socket, sys, time
sock = sys.argv[1]
up = sys.argv[2] == "up"
for _ in range(20):
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(sock)
        break
    except OSError:
        time.sleep(0.2)
else:
    sys.exit(1)
s.recv(4096)
s.sendall(b'{"execute":"qmp_capabilities"}\n')
s.recv(4096)
cmd = {"execute": "set_link", "arguments": {"name": "n0", "up": up}}
s.sendall((json.dumps(cmd) + "\n").encode())
resp = s.recv(4096).decode()
s.close()
if '"return"' not in resp:
    print(resp, end="")
    sys.exit(1)
PY
}

wait_for_log() {
    marker="$1"
    limit="$2"
    i=0
    while [ "${i}" -lt "${limit}" ]; do
        if grep -q "${marker}" "${LOG}" 2>/dev/null; then
            return 0
        fi
        sleep 1
        i=$((i + 1))
    done
    return 1
}

sleep 12
printf '/usr/bin/ifconfig 10.0.2.20 255.255.255.0 10.0.2.2\n' >&3
sleep 1
printf '/usr/bin/ifconfig\n' >&3
sleep 1
printf '/usr/bin/route add 192.168.50.0 255.255.255.0 10.0.2.2\n' >&3
sleep 1
printf '/usr/bin/route\n' >&3
sleep 1
printf '/usr/bin/ifconfig 10.0.2.15 255.255.255.0 10.0.2.2\n' >&3
sleep 1
printf '/usr/bin/ping 10.0.2.2 1\n' >&3
wait_for_log "REUNIX_PING_OK" 8 || true
sleep 1

qmp_link down || true
sleep 1
printf '/usr/bin/ping 10.0.2.2 1\n' >&3
wait_for_log "ping: timeout seq=1" 8 || true
sleep 1

qmp_link up || true
sleep 1
printf '/usr/bin/ping 10.0.2.2 2\n' >&3
sleep 6
exec 3>&-
kill "${QPID}" 2>/dev/null || true
wait "${QPID}" 2>/dev/null || true
QPID=

if [ -n "${REUNIX_EVIDENCE_DIR:-}" ]; then
    mkdir -p "${REUNIX_EVIDENCE_DIR}"
    cp "${PCAP:-${WORK_DIR}/net.pcap}" "${REUNIX_EVIDENCE_DIR}/net-config-link.pcap" 2>/dev/null || true
    cp "${LOG}" "${REUNIX_EVIDENCE_DIR}/net-config-link-serial.log" 2>/dev/null || true
fi
ok=1
if grep -q 'inet 10.0.2.20 netmask 255.255.255.0 gateway 10.0.2.2' "${LOG}"; then
    echo "OK IFCONFIG_SET_READBACK"
else
    echo "MISSING IFCONFIG_SET_READBACK"
    ok=0
fi
if grep -q '192.168.50.0 mask 255.255.255.0 via 10.0.2.2' "${LOG}"; then
    echo "OK ROUTE_ADD_LIST"
else
    echo "MISSING ROUTE_ADD_LIST"
    ok=0
fi
if grep -q 'REUNIX_PING_OK' "${LOG}"; then
    echo "OK PING_BEFORE_LOSS"
else
    echo "MISSING PING_BEFORE_LOSS"
    ok=0
fi
if grep -q 'ping: timeout seq=1' "${LOG}"; then
    echo "OK LINK_LOSS_DETECTED"
else
    echo "MISSING LINK_LOSS_DETECTED"
    ok=0
fi
if grep -q '2 packets transmitted, 2 received' "${LOG}"; then
    echo "OK RECONNECT_PING"
else
    echo "MISSING RECONNECT_PING"
    ok=0
fi
if [ -s "${PCAP}" ] && python3 "${ROOT_DIR}/tests/networking/pcap_summary.py" --require eth,arp,ipv4,icmp "${PCAP}"; then
    echo "OK PCAP_PROTOCOLS"
else
    echo "MISSING PCAP_PROTOCOLS"
    ok=0
fi
if [ "${ok}" -eq 1 ]; then
    echo "PASS kernel-net-config-link"
    exit 0
fi
echo "FAIL kernel-net-config-link" >&2
tr -d '\000' < "${LOG}" | tail -80 >&2
exit 1
