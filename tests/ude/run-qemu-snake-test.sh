#!/bin/sh
# ReUnix project code; not part of original AT&T Bell Labs Unix V7.
# End-to-end QEMU acceptance test for the MODERN Snake app on the V7 UDE
# desktop. Boots the real image, logs in, starts the desktop, launches Snake
# with Ctrl+Alt+G, steers/eats with arrow keys, clicks the Pause button with
# injected mouse input, quits cleanly with Q, and asserts the serial markers.
# Screenshots (start, mid-run, exit) are written to build-x86/snake-evidence/.

set -eu

ROOT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)"
VERSION_NUM="$(sed -n '1s/-[^-]*$//p' "$ROOT_DIR/VERSION" | tr -d '[:space:]')"
IMAGE="${ROOT_DIR}/build-x86/reunix-${VERSION_NUM}-x86.img"
WORK="$(mktemp -d)"
EVIDENCE="${ROOT_DIR}/build-x86/snake-evidence"
LOG="${ROOT_DIR}/build-x86/ude-snake-qemu.log"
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

if ! command -v qemu-system-i386 >/dev/null 2>&1; then
    echo "missing qemu-system-i386" >&2
    exit 2
fi
if [ ! -f "${IMAGE}" ]; then
    echo "build the image first: ./tools/build-reunix-image.sh" >&2
    exit 2
fi
if ! command -v nc >/dev/null 2>&1; then
    echo "missing nc for the QMP monitor socket" >&2
    exit 2
fi

mkdir -p "${EVIDENCE}"
cp "${IMAGE}" "${WORK}/test.img"
"${ROOT_DIR}/build/v7fs_tool" mknod "${WORK}/test.img" a /dev/sr0 020666 3 0 >/dev/null 2>&1 || true
cat > "${WORK}/profile" <<'EOF'
PATH=/usr/bin:/bin
export PATH
/etc/mount /dev/hd0e /usr >/dev/null 2>&1
exec /usr/bin/ude < /dev/sr0 > /dev/sr0 2>&1
EOF
"${ROOT_DIR}/build/v7fs_tool" put "${WORK}/test.img" a "${WORK}/profile" /.profile 0755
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
        timeout 0.4 nc -U "${WORK}/qmp.sock" >/dev/null 2>&1 || true
}

log_contains() {
    marker="$1"
    tr -d '\000' < "${WORK}/raw.log" 2>/dev/null | grep -q "${marker}"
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

send_key() {
    key="$1"
    qmp "{\"execute\":\"send-key\",\"arguments\":{\"keys\":[{\"type\":\"qcode\",\"data\":\"${key}\"}]}}"
    sleep 0.15
}

type_text() {
    for ch in "$@"; do
        send_key "${ch}"
    done
}

screendump() {
    name="$1"
    path="${WORK}/${name}.ppm"
    rm -f "${path}"
    qmp "{\"execute\":\"screendump\",\"arguments\":{\"filename\":\"${path}\"}}"
    i=0
    while [ "${i}" -lt 25 ] && [ ! -s "${path}" ]; do
        sleep 0.2
        i=$((i + 1))
    done
    cp "${path}" "${EVIDENCE}/${name}.ppm" 2>/dev/null || true
}

mouse_click() {
    qmp '{"execute":"input-send-event","arguments":{"events":[{"type":"btn","data":{"down":true,"button":"left"}}]}}'
    sleep 0.05
    qmp '{"execute":"input-send-event","arguments":{"events":[{"type":"btn","data":{"down":false,"button":"left"}}]}}'
    sleep 0.05
}

# 1. The test image boots straight into the UDE desktop (serial = /dev/sr0).
wait_for "REUNIX_UDE_READY" 60 || true
sleep 1

# 2. Log into the UDE session with injected keyboard input.
type_text r o o t
send_key ret
sleep 0.3
type_text r o o t
send_key ret
wait_for "REUNIX_SESSION_LOGIN user=root" 15 || true
sleep 1
screendump "snake-desktop"

# 3. Launch Snake via the desktop shortcut Ctrl+Alt+G.
qmp '{"execute":"send-key","arguments":{"keys":[{"type":"qcode","data":"ctrl"},{"type":"qcode","data":"alt"},{"type":"qcode","data":"g"}]}}'
sleep 0.2
wait_for "REUNIX_SNAKE_APP_LAUNCHED" 10 || true
sleep 0.5
screendump "snake-start"

# 4. Start the game with Right; the first apple is four cells ahead. Pause
#    with Space before the snake reaches the wall, then capture the mid-run
#    screenshot.
send_key right
i=0
while [ "${i}" -lt 200 ]; do
    if log_contains "REUNIX_SNAKE_APP_EAT score=1" || log_contains "REUNIX_SNAKE_APP_GAMEOVER"; then
        break
    fi
    sleep 0.05
    i=$((i + 1))
done
send_key spc
wait_for "REUNIX_SNAKE_APP_PAUSE state=Paused" 5 || true
screendump "snake-mid"

# 5. Queue an upward turn while paused, then click the Pause button with
#    injected mouse input to resume (window at 300,110; pointer starts at the
#    1280x720 screen center 640,360; Pause button center is at 715,153).
send_key up
qmp '{"execute":"input-send-event","arguments":{"events":[{"type":"rel","data":{"axis":"x","value":75}},{"type":"rel","data":{"axis":"y","value":-207}}]}}'
sleep 0.4
mouse_click
wait_for "REUNIX_SNAKE_APP_PAUSE state=Running" 5 || true

# 6. Quit cleanly with Q and capture the desktop again.
send_key q
wait_for "REUNIX_SNAKE_APP_EXIT" 10 || true
sleep 0.6
screendump "snake-exit"

kill "${QPID}" 2>/dev/null || true
wait "${QPID}" 2>/dev/null || true
QPID=""
exec 3>&-
tr -d '\000' < "${WORK}/raw.log" > "${LOG}"

if command -v sips >/dev/null 2>&1; then
    for name in snake-start snake-mid snake-exit; do
        if [ -s "${EVIDENCE}/${name}.ppm" ]; then
            sips -s format png "${EVIDENCE}/${name}.ppm" --out "${EVIDENCE}/${name}.png" \
                >/dev/null 2>&1 || true
        fi
    done
fi

missing=""
for marker in "REUNIX_UDE_READY" "REUNIX_SESSION_LOGIN user=root" \
    "REUNIX_SNAKE_APP_LAUNCHED" "REUNIX_SNAKE_APP_EAT score=1" \
    "REUNIX_SNAKE_APP_PAUSE state=Paused" "REUNIX_SNAKE_APP_PAUSE state=Running" \
    "REUNIX_SNAKE_APP_EXIT"; do
    if ! grep -q "${marker}" "${LOG}"; then
        missing="${missing} [${marker}]"
    fi
done

shots_ok=1
for name in snake-start snake-mid snake-exit; do
    if [ ! -s "${EVIDENCE}/${name}.ppm" ]; then
        shots_ok=0
        missing="${missing} [screenshot:${name}]"
    fi
done
if [ "${shots_ok}" -eq 1 ]; then
    start_sum="$(cksum < "${EVIDENCE}/snake-start.ppm")"
    mid_sum="$(cksum < "${EVIDENCE}/snake-mid.ppm")"
    exit_sum="$(cksum < "${EVIDENCE}/snake-exit.ppm")"
    if [ "${start_sum}" = "${mid_sum}" ] || [ "${start_sum}" = "${exit_sum}" ]; then
        shots_ok=0
        missing="${missing} [screenshots-not-distinct]"
    fi
fi

if [ -z "${missing}" ] && [ "${shots_ok}" -eq 1 ]; then
    echo "PASS ude-snake"
    exit 0
fi

echo "FAIL ude-snake:${missing}" >&2
echo "--- serial tail ---" >&2
grep -E "REUNIX_|login|Password|snake" "${LOG}" | tail -40 >&2 || true
exit 1
