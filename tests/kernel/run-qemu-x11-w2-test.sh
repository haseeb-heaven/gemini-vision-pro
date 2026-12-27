#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# W2 graphics foundation end-to-end verification in QEMU:
#   - /usr/bin/Xorg (real X11 wire-protocol server) under /usr/bin/xwatch
#   - independent wire-protocol probe (/usr/bin/x11wire)
#   - libX11 core + SHAPE + RANDR + RENDER + ICCCM client test
#   - window manager input (keyboard, mouse click, close button, workspaces)
#   - framebuffer mode change via RandR and server crash/restart recovery
# Screenshots and the serial log are written to W2_OUT_DIR.

set -eu

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
VERSION_NUM="$(sed -n '1s/-[^-]*$//p' "${ROOT_DIR}/VERSION" | tr -d '[:space:]')"
IMAGE="${REUNIX_IMAGE:-${ROOT_DIR}/build-x86/reunix-${VERSION_NUM}-x86.img}"
V7FS="${ROOT_DIR}/build/v7fs_tool"
V7MON="${ROOT_DIR}/build/v7mon"
OUT_DIR="${W2_OUT_DIR:-${ROOT_DIR}/build-x86/x11-w2}"
MON_PORT="${W2_MON_PORT:-4685}"

if ! command -v qemu-system-i386 >/dev/null 2>&1; then
    echo "BLOCKED kernel-x11-w2: missing qemu-system-i386" >&2
    exit 2
fi
if [ ! -f "${IMAGE}" ]; then
    echo "BLOCKED kernel-x11-w2: image not found: ${IMAGE} (set REUNIX_IMAGE)" >&2
    exit 2
fi
for tool in "${V7FS}" "${V7MON}" "${ROOT_DIR}/build-x86/unix" \
            "${ROOT_DIR}/build-x86/Xorg" "${ROOT_DIR}/build-x86/xwatch" \
            "${ROOT_DIR}/build-x86/x11test" "${ROOT_DIR}/build-x86/x11wire" \
            "${ROOT_DIR}/build-x86/x11demo"; do
    if [ ! -f "${tool}" ]; then
        echo "BLOCKED kernel-x11-w2: missing build artifact ${tool}" >&2
        exit 2
    fi
done

mkdir -p "${OUT_DIR}"
WORK_DIR="$(mktemp -d)"
LOG="${OUT_DIR}/x11-w2-serial.log"
QPID=""
cleanup() {
    if [ -n "${QPID}" ]; then
        kill "${QPID}" 2>/dev/null || true
        wait "${QPID}" 2>/dev/null || true
    fi
    rm -rf "${WORK_DIR}"
}
trap cleanup EXIT INT TERM

cp "${IMAGE}" "${WORK_DIR}/test.img"
if ! "${V7FS}" ls "${WORK_DIR}/test.img" a /dev 2>/dev/null | grep -q ' sr0$'; then
    "${V7FS}" mknod "${WORK_DIR}/test.img" a /dev/sr0 020666 3 0
fi
cat > "${WORK_DIR}/profile" <<'EOF'
PATH=/usr/bin:/bin
export PATH
/etc/mount /dev/hd0e /usr >/dev/null 2>&1
exec /bin/sh < /dev/sr0 > /dev/sr0 2>&1
EOF
"${V7FS}" put "${WORK_DIR}/test.img" a "${WORK_DIR}/profile" /.profile 0755
"${V7FS}" put "${WORK_DIR}/test.img" a "${ROOT_DIR}/build-x86/unix" /unix 0755
for bin in Xorg xwatch x11wire x11test x11demo; do
    "${V7FS}" put "${WORK_DIR}/test.img" e "${ROOT_DIR}/build-x86/${bin}" "/bin/${bin}" 0755
done

rm -f "${LOG}"
mkfifo "${WORK_DIR}/serial.in"
qemu-system-i386 -M pc -m 1024 -rtc base=utc \
    -drive file="${WORK_DIR}/test.img",format=raw,media=disk \
    -nic none -vga std -display none -serial stdio \
    -monitor "telnet:127.0.0.1:${MON_PORT},server,nowait" \
    < "${WORK_DIR}/serial.in" > "${LOG}" 2>&1 &
QPID=$!
exec 3>"${WORK_DIR}/serial.in"

wait_log() {
    pattern="$1"
    limit="${2:-40}"
    i=0
    while [ "${i}" -lt "${limit}" ]; do
        if grep -aq "${pattern}" "${LOG}" 2>/dev/null; then
            return 0
        fi
        sleep 1
        i=$((i + 1))
    done
    return 1
}

guest_cmd() {
    printf '%s\n' "$1" >&3
}

shot() {
    name="$1"
    "${V7MON}" "${MON_PORT}" screendump "${OUT_DIR}/${name}" >/dev/null 2>&1 || true
    sleep 1
}

move_pointer() {
    local x="$1"
    local y="$2"
    "${V7MON}" "${MON_PORT}" mouse_move "${x}" "${y}" >/dev/null 2>&1 || true
    sleep 1
}

click_button() {
    local btn="$1"
    "${V7MON}" "${MON_PORT}" mouse_button "${btn}" >/dev/null 2>&1 || true
    sleep 1
    "${V7MON}" "${MON_PORT}" mouse_button 0 >/dev/null 2>&1 || true
    sleep 1
}

fail() {
    echo "FAIL kernel-x11-w2: $1" >&2
    echo "--- serial tail ---" >&2
    tr -d '\000' < "${LOG}" | tail -30 >&2 || true
    exit 1
}

wait_log "REUNIX_INIT_OK" 40 || fail "guest boot"
sleep 1
guest_cmd ""
sleep 1
wait_log "^# " 10 || fail "shell prompt"
guest_cmd "/usr/bin/xwatch &"
wait_log "REUNIX_XORG_READY" 20 || fail "X11 server start"
wait_log "REUNIX_X11_SERVER" 10 || fail "X11 server banner"

guest_cmd "/usr/bin/x11wire"
wait_log "REUNIX_X11_WIRE_OK" 20 || fail "wire protocol probe"

guest_cmd "/usr/bin/x11test"
wait_log "REUNIX_X11_CLIENT_OK" 30 || fail "core/extension test"
grep -q "REUNIX_X11_RANDR_SET 800x600" "${LOG}" || fail "randr mode set"
grep -q "REUNIX_X11_RANDR_RESTORE 1280x720" "${LOG}" || fail "randr restore"

# Visual demo, workspace switch and screenshots.
guest_cmd "/usr/bin/x11demo &"
sleep 5
shot "w2-demo-1280x720.ppm"
"${V7MON}" "${MON_PORT}" sendkey ctrl-alt-right >/dev/null 2>&1 || true
wait_log "REUNIX_X11_WORKSPACE 2" 10 || fail "workspace switch to 2"
shot "w2-workspace2.ppm"
"${V7MON}" "${MON_PORT}" sendkey ctrl-alt-left >/dev/null 2>&1 || true
wait_log "REUNIX_X11_WORKSPACE 1" 10 || fail "workspace switch to 1"

# Host-driven keyboard, mouse, and WM close-button events.
guest_cmd "/usr/bin/x11test waitinput"
wait_log "REUNIX_X11_AWAIT_INPUT" 15 || fail "keyboard wait marker"
"${V7MON}" "${MON_PORT}" sendkey a >/dev/null 2>&1 || true
wait_log "PASS x11test input_key" 10 || fail "keyboard input event"
wait_log "REUNIX_X11_AWAIT_MOUSE" 10 || fail "mouse wait marker"
PTR_LINE="$(grep -a 'REUNIX_X11_POINTER' "${LOG}" | tail -1 || true)"
PX="$(printf '%s' "${PTR_LINE}" | awk '{print $(NF-1)}')"
PY="$(printf '%s' "${PTR_LINE}" | awk '{print $NF}')"
[ -n "${PX}" ] || PX=640
[ -n "${PY}" ] || PY=360
DX=$((320 - PX))
DY=$((190 - PY))
move_pointer "${DX}" "${DY}"
click_button 1
wait_log "PASS x11test input_mouse" 10 || fail "mouse button event"
wait_log "REUNIX_X11_AWAIT_CLOSE" 10 || fail "close wait marker"
DX=$((572 - 320))
DY=$((91 - 190))
move_pointer "${DX}" "${DY}"
click_button 1
wait_log "PASS x11test wm_delete_window" 10 || fail "WM close button"
sleep 1

# Server crash recovery via xwatch.
guest_cmd "/usr/bin/x11test crash"
wait_log "REUNIX_X11_KILLED" 15 || fail "server kill"
wait_log "PASS x11test crash_recovery" 25 || fail "server restart recovery"
wait_log "REUNIX_XWATCH_START attempt=2" 15 || fail "xwatch restart log"
guest_cmd "/usr/bin/x11demo &"
sleep 5
shot "w2-recovered.ppm"

# Validate results.
for marker in "REUNIX_X11_WIRE_OK" "PASS x11test display" "PASS x11test extensions" \
              "PASS x11test atom_names" "PASS x11test expose" \
              "PASS x11test property_roundtrip" "PASS x11test geometry_tree_pointer" \
              "PASS x11test cut_buffers" "PASS x11test selection_icccm" \
              "PASS x11test shape_rectangles" "PASS x11test multi_window" \
              "PASS x11test randr_mode_change" "PASS x11test render_subset" \
              "PASS x11test wm_protocols" "PASS x11test input_key" \
              "PASS x11test input_mouse" "PASS x11test wm_delete_window" \
              "PASS x11test crash_recovery" "REUNIX_X11_CLIENT_OK"; do
    grep -aq "${marker}" "${LOG}" || fail "missing marker: ${marker}"
done
grep -aq "FAIL" "${LOG}" && fail "guest reported FAIL"

for shotfile in w2-demo-1280x720.ppm w2-workspace2.ppm w2-recovered.ppm; do
    if [ ! -s "${OUT_DIR}/${shotfile}" ]; then
        fail "missing screenshot ${shotfile}"
    fi
done

echo "PASS kernel-x11-w2 (log ${LOG})"
exit 0
