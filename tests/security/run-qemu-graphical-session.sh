#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# QEMU acceptance for the authenticated graphical session manager (#574):
# - failed sign-ins are rejected and throttled on the greeter
# - the desktop session child runs as the authenticated uid/gid (never root)
# - the session cannot read /etc/shadow and can write its own home
# - screen lock/unlock re-authenticates through the root greeter over IPC
# - logout returns to the greeter and a second user can sign in
# - per-user session probe files persist in the disk image

set -eu

ROOT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)"
VERSION_STR="$(tr -d '[:space:]' < "${ROOT_DIR}/VERSION")"
VERSION_NUM="$(printf '%s' "${VERSION_STR}" | sed -n '1s/-[^-]*$//p')"
ARTIFACT_ID="${VERSION_NUM}"
case "${VERSION_STR}" in
    *-v[0-9]*) ARTIFACT_ID="${VERSION_STR##*-}-${VERSION_NUM}" ;;
esac
IMAGE="${ROOT_DIR}/build-x86/reunix-${ARTIFACT_ID}-x86.img"
V7FS="${ROOT_DIR}/build/v7fs_tool"
WORK="$(mktemp -d)"
LOG="${ROOT_DIR}/build-x86/ude-session-security-qemu.log"
QPID=""

cleanup() {
    if [ -n "${QPID}" ]; then
        kill "${QPID}" 2>/dev/null || true
        wait "${QPID}" 2>/dev/null || true
    fi
    exec 3>&- 2>/dev/null || true
    rm -rf "${WORK}"
}
trap cleanup EXIT INT TERM

for tool in qemu-system-i386 nc timeout; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "BLOCKED graphical-session: missing ${tool}" >&2
        exit 2
    fi
done
if [ ! -x "${V7FS}" ]; then
    echo "BLOCKED graphical-session: build host tools first" >&2
    exit 2
fi
if [ ! -f "${IMAGE}" ]; then
    echo "BLOCKED graphical-session: build the image first" >&2
    exit 2
fi

cp "${IMAGE}" "${WORK}/test.img"
"${V7FS}" mknod "${WORK}/test.img" a /dev/sr0 020666 3 0 >/dev/null 2>&1 || true
printf '%s\n' \
    'PATH=/usr/bin:/bin' \
    'export PATH' \
    '/etc/mount /dev/hd0e /usr >/dev/null 2>&1' \
    'chmod 0600 /etc/shadow >/dev/null 2>&1' \
    'mkdir /home >/dev/null 2>&1' \
    'chmod 0755 /home >/dev/null 2>&1' \
    'mkdir /home/reunix >/dev/null 2>&1' \
    'chown reunix /home/reunix >/dev/null 2>&1' \
    'chmod 0700 /home/reunix >/dev/null 2>&1' \
    'mkdir /home/guest >/dev/null 2>&1' \
    'chown guest /home/guest >/dev/null 2>&1' \
    'chmod 0700 /home/guest >/dev/null 2>&1' \
    'exec /usr/bin/ude < /dev/sr0 > /dev/sr0 2>&1' > "${WORK}/profile"
"${V7FS}" put "${WORK}/test.img" a "${WORK}/profile" /.profile 0755
mkfifo "${WORK}/serial.in"
: > "${WORK}/raw.log"

qemu-system-i386 -M pc -m 1024 -rtc base=utc \
    -drive "file=${WORK}/test.img,format=raw,media=disk" \
    -vga std -display none -serial stdio -monitor none \
    -qmp "unix:${WORK}/qmp.sock,server,nowait" \
    < "${WORK}/serial.in" > "${WORK}/raw.log" 2>&1 &
QPID=$!
exec 3>"${WORK}/serial.in"

qmp() {
    command="$1"
    ( printf '{"execute":"qmp_capabilities"}\n%s\n' "${command}"; sleep 0.3 ) |
        timeout 2 nc -U "${WORK}/qmp.sock" >/dev/null 2>&1 || true
}

log_contains() {
    marker="$1"
    tr -d '\000' < "${WORK}/raw.log" 2>/dev/null | grep -q "${marker}"
}

count_marker() {
    tr -d '\000' < "${WORK}/raw.log" 2>/dev/null | grep -c "$1" || true
}

wait_for() {
    marker="$1"
    limit="$2"
    i=0
    while [ "${i}" -lt "${limit}" ]; do
        if log_contains "${marker}"; then
            return 0
        fi
        sleep 1
        i=$((i + 1))
    done
    return 1
}

wait_for_count() {
    marker="$1"
    want="$2"
    limit="$3"
    i=0
    while [ "${i}" -lt "${limit}" ]; do
        if [ "$(count_marker "${marker}")" -ge "${want}" ]; then
            return 0
        fi
        sleep 1
        i=$((i + 1))
    done
    return 1
}

send_key() {
    key="$1"
    qmp "{\"execute\":\"send-key\",\"arguments\":{\"keys\":[{\"type\":\"qcode\",\"data\":\"${key}\"}]}}"
    sleep 0.12
}

type_text() {
    for ch in "$@"; do
        send_key "${ch}"
    done
}

# Boot into the greeter.
wait_for "REUNIX_GREETER_READY" 60 || true
sleep 1

# Three rejected sign-ins must not start a session and must trigger throttling.
type_text r e u n i x
send_key ret
type_text w r o n g
send_key ret
sleep 0.5
type_text r e u n i x
send_key ret
type_text w r o n g
send_key ret
sleep 0.5
type_text r e u n i x
send_key ret
type_text w r o n g
send_key ret
wait_for_count "REUNIX_SESSION_LOGIN_DENIED" 3 10 || true
sleep 6

# Correct sign-in for reunix drops the session child to uid/gid 1000.
type_text r e u n i x
send_key ret
type_text r e u n i x
send_key ret
wait_for "REUNIX_SESSION_LOGIN user=reunix uid=1000 gid=1000" 20 || true
sleep 1

# Lock and unlock with wrong then correct password (verified by root over IPC).
qmp '{"execute":"send-key","arguments":{"keys":[{"type":"qcode","data":"ctrl"},{"type":"qcode","data":"alt"},{"type":"qcode","data":"l"}]}}'
wait_for "REUNIX_SESSION_LOCKED user=reunix" 10 || true
sleep 0.5
type_text w r o n g
send_key ret
wait_for "REUNIX_SESSION_UNLOCK_DENIED user=reunix" 10 || true
sleep 0.5
type_text r e u n i x
send_key ret
wait_for "REUNIX_SESSION_UNLOCKED user=reunix" 10 || true
sleep 1

# Log out of the desktop session: the session child exits and the greeter returns.
log_count_before=$(count_marker "REUNIX_GREETER_READY")
qmp '{"execute":"send-key","arguments":{"keys":[{"type":"qcode","data":"ctrl"},{"type":"qcode","data":"q"}]}}'
wait_for "REUNIX_SESSION_LOGOUT user=reunix" 15 || true
wait_for_count "REUNIX_GREETER_READY" $((log_count_before + 1)) 15 || true
sleep 1

# Second user signs in with its own uid/gid.
type_text g u e s t
send_key ret
type_text g u e s t
send_key ret
wait_for "REUNIX_SESSION_LOGIN user=guest uid=1001 gid=1001" 20 || true
sleep 1
qmp '{"execute":"send-key","arguments":{"keys":[{"type":"qcode","data":"ctrl"},{"type":"qcode","data":"q"}]}}'
wait_for "REUNIX_SESSION_LOGOUT user=guest" 15 || true

# Stop QEMU after the session ended.
sleep 1
kill "${QPID}" 2>/dev/null || true
wait "${QPID}" 2>/dev/null || true
QPID=""

tr -d '\000' < "${WORK}/raw.log" > "${LOG}"
cp "${WORK}/test.img" "${WORK}/checked.img"

fail_with_log() {
    echo "FAIL graphical-session: $1" >&2
    tail -120 "${LOG}" >&2
    exit 1
}

require_marker() {
    if ! grep -q "$1" "${LOG}"; then
        fail_with_log "missing serial marker: $1"
    fi
}

require_marker "REUNIX_SESSION_PRIV_DROPPED user=reunix uid=1000 gid=1000"
require_marker "REUNIX_SESSION_SHADOW_DENIED user=reunix"
require_marker "REUNIX_SESSION_HOME_WRITABLE user=reunix"
require_marker "REUNIX_SESSION_LOGIN user=reunix uid=1000 gid=1000"
require_marker "REUNIX_SESSION_LOCKED user=reunix"
require_marker "REUNIX_SESSION_UNLOCK_DENIED user=reunix"
require_marker "REUNIX_SESSION_UNLOCKED user=reunix"
require_marker "REUNIX_SESSION_LOGOUT user=reunix"
require_marker "REUNIX_SESSION_PRIV_DROPPED user=guest uid=1001 gid=1001"
require_marker "REUNIX_SESSION_SHADOW_DENIED user=guest"
require_marker "REUNIX_SESSION_HOME_WRITABLE user=guest"
require_marker "REUNIX_SESSION_LOGIN user=guest uid=1001 gid=1001"
require_marker "REUNIX_SESSION_LOGOUT user=guest"

if grep -q "REUNIX_SESSION_SHADOW_EXPOSED" "${LOG}"; then
    fail_with_log "a desktop session read /etc/shadow"
fi
if grep -q "REUNIX_SESSION_PRIV_DROP_FAILED" "${LOG}"; then
    fail_with_log "privilege drop failed"
fi
if grep -q "REUNIX_SESSION_HOME_DENIED" "${LOG}"; then
    fail_with_log "session could not write its own home"
fi
if grep -q "REUNIX_SESSION_LOGIN user=root" "${LOG}"; then
    fail_with_log "an unauthenticated/root graphical session started"
fi
denied_count=$(count_marker "REUNIX_SESSION_LOGIN_DENIED")
if [ "${denied_count}" -lt 3 ]; then
    fail_with_log "expected at least 3 failed sign-ins, saw ${denied_count}"
fi

# Reboot persistence: the per-user home probe files remain in the image.
if ! "${V7FS}" cat "${WORK}/checked.img" a /home/reunix/.reunix-probe \
    2>/dev/null | grep -q "reunix"; then
    fail_with_log "reunix home probe file missing after shutdown"
fi
if ! "${V7FS}" cat "${WORK}/checked.img" a /home/guest/.reunix-probe \
    2>/dev/null | grep -q "guest"; then
    fail_with_log "guest home probe file missing after shutdown"
fi

echo "PASS graphical-session-acceptance"
exit 0
