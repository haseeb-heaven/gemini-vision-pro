#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# End-to-end QEMU DNS test: deterministic host-side DNS responder reached
# through QEMU user networking, then DNS name resolution feeding ping and TCP.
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
DNS_PORT="${REUNIX_NET_DNS_PORT:-25353}"
DNS_TCP_PORT="${REUNIX_NET_DNS_TCP_PORT:-25354}"
TCP_PORT="${REUNIX_NET_TCP_PORT:-23466}"
DNS_ANSWER="${REUNIX_NET_DNS_ANSWER:-10.0.2.2}"

kill_tree() {
    target="${1:-}"
    [ -n "${target}" ] || return 0
    children=""
    if command -v pgrep >/dev/null 2>&1; then
        children="$(pgrep -P "${target}" 2>/dev/null || true)"
    fi
    for child in ${children}; do
        kill "${child}" 2>/dev/null || true
    done
    kill "${target}" 2>/dev/null || true
}

cleanup() {
    kill_tree "${DNS_PID:-}"
    kill_tree "${DNS_TCP_PID:-}"
    kill_tree "${TCP_PID:-}"
    rm -rf "${WORK_DIR}"
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT TERM HUP

port_pids() {
    port="${1}"
    if command -v lsof >/dev/null 2>&1; then
        lsof -nP -t -iTCP:"${port}" -sTCP:LISTEN 2>/dev/null || true
        lsof -nP -t -iUDP:"${port}" 2>/dev/null || true
    fi
}

release_port() {
    port="${1}"
    tries=0
    while [ "${tries}" -lt 20 ]; do
        pids="$(port_pids "${port}" | tr '\n' ' ')"
        [ -n "${pids}" ] || return 0
        if [ "${tries}" -eq 0 ]; then
            printf 'reclaiming busy port %s from:%s\n' "${port}" "${pids}" >&2
        fi
        for pid in ${pids}; do
            kill "${pid}" 2>/dev/null || true
        done
        sleep 0.2
        tries=$((tries + 1))
        if [ "${tries}" -eq 10 ]; then
            for pid in ${pids}; do
                kill -KILL "${pid}" 2>/dev/null || true
            done
        fi
    done
    echo "FAIL host port ${port} still in use by:$(port_pids "${port}" | tr '\n' ' ')" >&2
    return 1
}

if ! command -v qemu-system-i386 >/dev/null 2>&1; then
    echo "missing qemu-system-i386" >&2
    exit 2
fi
if [ ! -f "${IMAGE}" ] || [ ! -x "${V7FS}" ]; then
    echo "build the image first: ./tools/build-reunix-image.sh" >&2
    exit 2
fi

"${ROOT_DIR}/tools/build-trueunix-sysroot.sh" >/dev/null
for tool in nslookup ping nettest ifconfig; do
    "${SYSROOT_CC}" -I"${ROOT_DIR}/os/user/include" -Wall -Wextra \
        -o "${WORK_DIR}/${tool}" "${ROOT_DIR}/os/user/cmd_${tool}.c"
done
cc -Wall -Wextra -o "${WORK_DIR}/host_dns_server" \
    "${ROOT_DIR}/tests/networking/host_dns_server.c"
cc -Wall -Wextra -o "${WORK_DIR}/host_endpoint" \
    "${ROOT_DIR}/tests/networking/host_endpoint.c"

cp "${IMAGE}" "${WORK_DIR}/test.img"
for tool in nslookup ping nettest ifconfig; do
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

release_port "${DNS_PORT}" || exit 1
release_port "${DNS_TCP_PORT}" || exit 1
release_port "${TCP_PORT}" || exit 1

"${WORK_DIR}/host_dns_server" "${DNS_PORT}" "${DNS_ANSWER}" \
    > "${WORK_DIR}/host_dns.log" 2>&1 &
DNS_PID=$!
"${WORK_DIR}/host_dns_server" "${DNS_TCP_PORT}" "${DNS_ANSWER}" truncate \
    > "${WORK_DIR}/host_dns_tcp.log" 2>&1 &
DNS_TCP_PID=$!
"${WORK_DIR}/host_endpoint" tcp-server "${TCP_PORT}" \
    > "${WORK_DIR}/host_tcp.log" 2>&1 &
TCP_PID=$!
sleep 1
for spec in "dns:${DNS_PID}:${WORK_DIR}/host_dns.log:HOST_DNS_SERVER_READY" \
            "dns-tcp:${DNS_TCP_PID}:${WORK_DIR}/host_dns_tcp.log:HOST_DNS_SERVER_READY" \
            "tcp:${TCP_PID}:${WORK_DIR}/host_tcp.log:HOST_TCP_SERVER_READY"; do
    name="${spec%%:*}"
    rest="${spec#*:}"
    pid="${rest%%:*}"
    rest="${rest#*:}"
    logfile="${rest%%:*}"
    ready="${rest#*:}"
    if ! kill -0 "${pid}" 2>/dev/null || ! grep -q "${ready}" "${logfile}" 2>/dev/null; then
        echo "FAIL host ${name} server did not start" >&2
        cat "${logfile}" >&2 2>/dev/null || true
        exit 1
    fi
done

LOG="${WORK_DIR}/serial.log"
PCAP="${WORK_DIR}/net.pcap"
(
    sleep 12
    printf '/usr/bin/nslookup example.com\n'
    sleep 4
    printf 'REUNIX_DNS_SERVER=10.0.2.2\n'
    printf 'export REUNIX_DNS_SERVER\n'
    printf 'REUNIX_DNS_PORT=%s\n' "${DNS_PORT}"
    printf 'export REUNIX_DNS_PORT\n'
    sleep 1
    printf '/usr/bin/nslookup reunix.test\n'
    sleep 3
    printf '/usr/bin/ping reunix.test 2\n'
    sleep 5
    printf '/usr/bin/nettest tcpclient reunix.test %s\n' "${TCP_PORT}"
    sleep 6
    printf 'REUNIX_DNS_PORT=%s\n' "${DNS_TCP_PORT}"
    printf 'export REUNIX_DNS_PORT\n'
    sleep 1
    printf '/usr/bin/nslookup tc.reunix.test\n'
    sleep 4
) | timeout 70 qemu-system-i386 -M pc -m 1024 -rtc base=utc \
        -drive file="${WORK_DIR}/test.img",format=raw,media=disk \
        -nic none -netdev user,id=n0 \
        -device ne2k_isa,netdev=n0,iobase=0x300,irq=9 \
        -object filter-dump,id=f1,netdev=n0,file="${PCAP}" \
        -vga std -display none -serial stdio -monitor none > "${LOG}" 2>&1 || true

sleep 1
if [ -n "${REUNIX_EVIDENCE_DIR:-}" ]; then
    mkdir -p "${REUNIX_EVIDENCE_DIR}"
    cp "${PCAP:-${WORK_DIR}/net.pcap}" "${REUNIX_EVIDENCE_DIR}/net-dns.pcap" 2>/dev/null || true
    cp "${LOG}" "${REUNIX_EVIDENCE_DIR}/net-dns-serial.log" 2>/dev/null || true
fi
ok=1
if grep -q "NSLOOKUP_OK name=reunix.test address=${DNS_ANSWER}" "${LOG}"; then
    echo "OK DNS_HOST_RESOLVER"
else
    echo "MISSING DNS_HOST_RESOLVER"
    ok=0
fi
if grep -q 'NSLOOKUP_OK name=example.com address=' "${LOG}"; then
    echo "OK DNS_EXTERNAL"
else
    echo "MISSING DNS_EXTERNAL"
    ok=0
fi
if grep -q 'REUNIX_PING_OK' "${LOG}"; then
    echo "OK DNS_PING"
else
    echo "MISSING DNS_PING"
    ok=0
fi
if grep -q 'REUNIX_NETTEST_TCP_CLIENT_OK' "${LOG}" &&
   grep -q 'HOST_TCP_SERVER_OK' "${WORK_DIR}/host_tcp.log" 2>/dev/null; then
    echo "OK DNS_TCP_CLIENT"
else
    echo "MISSING DNS_TCP_CLIENT"
    ok=0
fi
if grep -q 'HOST_DNS_SERVER_QUERY name=reunix.test' "${WORK_DIR}/host_dns.log" 2>/dev/null; then
    echo "OK HOST_DNS_SERVER"
else
    echo "MISSING HOST_DNS_SERVER"
    ok=0
fi
if grep -q "NSLOOKUP_OK name=tc.reunix.test address=${DNS_ANSWER}" "${LOG}" &&
   grep -q 'HOST_DNS_SERVER_QUERY name=tc.reunix.test type=1 truncate=1' "${WORK_DIR}/host_dns_tcp.log" 2>/dev/null &&
   grep -q 'HOST_DNS_SERVER_TCP_QUERY name=tc.reunix.test' "${WORK_DIR}/host_dns_tcp.log" 2>/dev/null; then
    echo "OK DNS_TCP_FALLBACK"
else
    echo "MISSING DNS_TCP_FALLBACK"
    ok=0
fi
if [ -s "${PCAP}" ] && python3 "${ROOT_DIR}/tests/networking/pcap_summary.py" --require eth,arp,ipv4,icmp,udp,tcp "${PCAP}"; then
    echo "OK PCAP_PROTOCOLS"
else
    echo "MISSING PCAP_PROTOCOLS"
    ok=0
fi
if [ "${ok}" -eq 1 ]; then
    echo "PASS kernel-net-dns"
    exit 0
fi
echo "FAIL kernel-net-dns" >&2
echo "--- host dns ---" >&2; cat "${WORK_DIR}/host_dns.log" >&2 || true
echo "--- host dns tcp ---" >&2; cat "${WORK_DIR}/host_dns_tcp.log" >&2 || true
echo "--- host tcp ---" >&2; cat "${WORK_DIR}/host_tcp.log" >&2 || true
echo "--- serial tail ---" >&2
tr -d '\000' < "${LOG}" | tail -80 >&2
exit 1
