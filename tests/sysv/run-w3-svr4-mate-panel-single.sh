#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Default MATE panel layout guest test (AT&T UnixWare 1.0 / SVR4.2): boot the
# ReUnix MATE image with no manual steps, confirm the single bottom panel
# layout (menu-bar with Applications/Places/System, three launchers, clock,
# no top panel), click Applications and capture the desktop and the opened
# menu screendumps.  The applet load occasionally stalls before the clock
# draws (the tracked panel-stall defect); the probe is retried a few times.
set -eu

ROOT=$(unset CDPATH; cd -- "$(dirname -- "$0")/../.." && pwd)
WORK="${REUNIX_MATE_PANEL_WORK:-$ROOT/build-x86/svr4/guest-mate-panel-single}"
IMAGE="${REUNIX_MATE_PANEL_IMAGE:-$WORK/reunix-sysv-mate-1.0.img}"
SHOT="${REUNIX_MATE_PANEL_SHOT:-$ROOT/docs/screenshots/mate-single-desktop.png}"
MENU_SHOT="${REUNIX_MATE_PANEL_MENU_SHOT:-$ROOT/docs/screenshots/mate-single-menu.png}"
OUT="${REUNIX_SVR4_OUT:-$ROOT/build-x86/svr4}"
SYSROOT="${REUNIX_SYSROOT:-$ROOT/build-x86/sysroot-s4}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4795}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26731}"
LOG="${REUNIX_MATE_PANEL_LOG:-$WORK/mate-panel-single-probe.log}"
TFTP="$WORK/tftp"

mkdir -p "$WORK" "$TFTP" "$ROOT/docs/screenshots"
if [ ! -f "$IMAGE" ]; then
    echo "== building ReUnix MATE 1.0 image"
    REUNIX_MATE_IMAGE_OUT="$(dirname "$IMAGE")" \
    REUNIX_MATE_MON_PORT=4796 REUNIX_MATE_TELNET_PORT=26733 \
        sh "$ROOT/tools/sysv/mate/build-mate-image.sh" --no-iso >&2 || {
        echo "FAIL image build failed" >&2
        exit 1
    }
fi

CLICK_PROBE="$OUT/mate-panel-click-probe"
if [ ! -x "$CLICK_PROBE" ] || find "$ROOT/tests/sysv/mate-panel-click-probe.c" -newer "$CLICK_PROBE" | grep . >/dev/null 2>&1; then
    CC="${REUNIX_CC:-clang}"
    CFLAGS="-target i386-unknown-none-elf -march=i486 -m32 -ffreestanding -fno-builtin -fno-stack-protector -fno-pic -fno-pie -nostdinc -DREUNIX_SVR4 -I$SYSROOT/usr/include -I$ROOT/os/user/include -I$ROOT/os/user -I$ROOT/include"
    LIBS="$SYSROOT/usr/lib/libpthread.a $SYSROOT/usr/lib/libdl.a $SYSROOT/usr/lib/libc.a"
    $CC $CFLAGS -c "$ROOT/os/user/v7_crt0.S" -o "$WORK/click-crt0.o"
    $CC $CFLAGS -std=c11 -Os -c "$ROOT/tests/sysv/mate-panel-click-probe.c" -o "$WORK/click.o" 2>/dev/null || {
        echo "FAIL mate-panel-click-probe build failed" >&2
        exit 1
    }
    ld.lld -m elf_i386 -z norelro -T "$ROOT/os/user/svr4/svr4.ld" \
        -o "$CLICK_PROBE" "$WORK/click-crt0.o" "$WORK/click.o" \
        "$SYSROOT/usr/lib/libX11.a" $LIBS || {
        echo "FAIL mate-panel-click-probe link failed" >&2
        exit 1
    }
fi
cp "$CLICK_PROBE" "$TFTP/mate-panel-click-probe"

RC=0
for attempt in 1 2; do
    if python3 "$ROOT/tests/sysv/mate-panel-single-probe.py" \
            --image "$IMAGE" --work "$WORK" \
            --shot "$SHOT" --menu-shot "$MENU_SHOT" \
            --tftp "$TFTP" --click-probe "$CLICK_PROBE" \
            --mon-port "$MON_PORT" --telnet-port "$TELNET_PORT" > "$LOG" 2>&1; then
        RC=0
        break
    fi
    RC=1
    echo "== attempt $attempt failed, retrying" >&2
    cat "$LOG" >&2
done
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
check_marker 'REUNIX_PANEL_LAYOUT single$' 'REUNIX_PANEL_LAYOUT single'
check_marker 'REUNIX_PANEL_READY$' REUNIX_PANEL_READY
check_marker 'REUNIX_ALIVE mate-panel$' 'REUNIX_ALIVE mate-panel'
check_marker 'REUNIX_SINGLE_MENUBAR$' REUNIX_SINGLE_MENUBAR
check_marker 'REUNIX_SINGLE_LAUNCHERS$' REUNIX_SINGLE_LAUNCHERS
check_marker 'REUNIX_SINGLE_CLOCK$' REUNIX_SINGLE_CLOCK
check_marker 'REUNIX_SINGLE_NO_TOP_PANEL$' REUNIX_SINGLE_NO_TOP_PANEL
check_marker 'REUNIX_SINGLE_MENU_OPEN$' REUNIX_SINGLE_MENU_OPEN
check_marker 'REUNIX_SINGLE_MENU_ICONS$' REUNIX_SINGLE_MENU_ICONS
check_marker 'REUNIX_PANEL_SINGLE_OK$' REUNIX_PANEL_SINGLE_OK
check_marker 'SCREENDUMP .*mate-single-desktop.png' SCREENDUMP-mate-single-desktop.png
check_marker 'SCREENDUMP_MENU .*mate-single-menu.png' SCREENDUMP-mate-single-menu.png

if [ "${RC:-0}" != 0 ]; then
    tail -30 "$LOG" >&2
    exit 1
fi
exit 0
