#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Completed ReUnix MATE desktop guest test (AT&T UnixWare 1.0 / SVR4.2):
# boot the ReUnix MATE image with no manual steps, confirm the full session
# (Menta theme and icons, two-panel MATE layout with the standard applets,
# caja, marco, notification daemon, control center) and capture the desktop,
# the opened Applications menu and a Menta-themed window.
set -eu

ROOT=$(unset CDPATH; cd -- "$(dirname -- "$0")/../.." && pwd)
WORK="${REUNIX_MATE_COMPLETE_WORK:-$ROOT/build-x86/svr4/guest-mate-complete}"
IMAGE="${REUNIX_MATE_COMPLETE_IMAGE:-$WORK/reunix-sysv-mate-1.0.img}"
SHOT="${REUNIX_MATE_COMPLETE_SHOT:-$ROOT/docs/screenshots/mate-complete-desktop.png}"
MENU_SHOT="${REUNIX_MATE_COMPLETE_MENU_SHOT:-$ROOT/docs/screenshots/mate-complete-menu.png}"
WIN_SHOT="${REUNIX_MATE_COMPLETE_WINDOW_SHOT:-$ROOT/docs/screenshots/mate-complete-window.png}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4797}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26737}"
LOG="${REUNIX_MATE_COMPLETE_LOG:-$WORK/mate-complete-probe.log}"

mkdir -p "$WORK" "$ROOT/docs/screenshots"
if [ ! -f "$IMAGE" ]; then
    echo "== building ReUnix MATE 1.0 image"
    REUNIX_MATE_IMAGE_OUT="$(dirname "$IMAGE")" \
    REUNIX_MATE_MON_PORT=4798 REUNIX_MATE_TELNET_PORT=26739 \
        sh "$ROOT/tools/sysv/mate/build-mate-image.sh" --no-iso >&2 || {
        echo "FAIL image build failed" >&2
        exit 1
    }
fi

if python3 "$ROOT/tests/sysv/mate-complete-probe.py" \
        --image "$IMAGE" --work "$WORK" \
        --shot "$SHOT" --menu-shot "$MENU_SHOT" --window-shot "$WIN_SHOT" \
        --mon-port "$MON_PORT" --telnet-port "$TELNET_PORT" > "$LOG" 2>&1; then
    :
else
    RC=1
fi
cat "$LOG"

check_marker() {
    if grep -Eq "$1" "$LOG"; then
        echo "PASS $2"
    else
        echo "FAIL $2" >&2
        RC=1
    fi
}

check_marker 'REUNIX_ORDER_ENDED$' REUNIX_ORDER_ENDED
check_marker 'REUNIX_ALIVE mate-panel$' 'REUNIX_ALIVE mate-panel'
check_marker 'REUNIX_ALIVE notification-daemon$' 'REUNIX_ALIVE notification-daemon'
check_marker 'REUNIX_COMPLETE_WALLPAPER$' REUNIX_COMPLETE_WALLPAPER
check_marker 'REUNIX_COMPLETE_TWO_PANELS$' REUNIX_COMPLETE_TWO_PANELS
check_marker 'REUNIX_COMPLETE_APPLETS$' REUNIX_COMPLETE_APPLETS
check_marker 'REUNIX_COMPLETE_MENU_OPEN$' REUNIX_COMPLETE_MENU_OPEN
check_marker 'REUNIX_COMPLETE_THEMED_WINDOW$' REUNIX_COMPLETE_THEMED_WINDOW
check_marker 'REUNIX_COMPLETE_NOTIFICATION_DAEMON$' REUNIX_COMPLETE_NOTIFICATION_DAEMON
check_marker 'REUNIX_COMPLETE_NOTIFY_ANSWERS$' REUNIX_COMPLETE_NOTIFY_ANSWERS
check_marker 'REUNIX_MATE_COMPLETE_OK$' REUNIX_MATE_COMPLETE_OK
check_marker 'SCREENDUMP .*mate-complete-desktop.png' SCREENDUMP-mate-complete-desktop.png
check_marker 'SCREENDUMP_MENU .*mate-complete-menu.png' SCREENDUMP-mate-complete-menu.png
check_marker 'SCREENDUMP_WINDOW .*mate-complete-window.png' SCREENDUMP-mate-complete-window.png

if [ "${RC:-0}" != 0 ]; then
    tail -30 "$LOG" >&2
    exit 1
fi
exit 0
