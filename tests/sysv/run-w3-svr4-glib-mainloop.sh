#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Run the GLib main-loop / GTask regression probe in a private AT&T SVR4.2
# (UnixWare 1.0) guest.  Verifies idle sources, timeouts, GMainLoop and GTask
# completion callbacks are delivered to the default GLib main context.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="$ROOT/build-x86/svr4"
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-glib-mainloop}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-glib-mainloop}"
BIN="${REUNIX_GLIB_MAINLOOP_BIN:-$OUT/glib-mainloop-probe}"
RAM="${REUNIX_SVR4_RAM:-128}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4761}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26661}"
log="$WORK/glib-mainloop.log"
RC=0

if [ ! -f "$BIN" ]; then
    if [ -f "$ROOT/build-x86/w3-s4/usr/lib/libgio-2.0.a" ]; then
        mkdir -p "$(dirname "$BIN")"
        export REUNIX_W3_PREFIX="$ROOT/build-x86/w3-s4"
        export REUNIX_SYSROOT="$ROOT/build-x86/sysroot-s4"
        # shellcheck disable=SC2046
        "$ROOT/tools/w3/i386-reunix-cc" -Os -std=c11 -w \
            $("$ROOT/tools/w3/i386-reunix-pkg-config" --cflags glib-2.0 gobject-2.0 gio-2.0) \
            "$ROOT/tests/sysv/svr4-glib-mainloop-probe.c" -o "$BIN" \
            $("$ROOT/tools/w3/i386-reunix-pkg-config" --libs glib-2.0 gobject-2.0 gio-2.0) \
            -lgmodule-2.0 -lpthread
    fi
fi
if [ ! -f "$BIN" ]; then
    echo "FAIL probe: $BIN not built (run: sh tools/w3/build-svr4-chain.sh all && sh tools/w3/build-svr4-gtk.sh glib)" >&2
    exit 1
fi

mkdir -p "$WORK/parts" "$TFTP"
split -b 6000000 "$BIN" "$WORK/parts/glibprobe.part"
cat > "$WORK/parts/run-glib-mainloop.sh" <<'RUNEOF'
cat /glibprobe.part* > /glibprobe
chmod +x /glibprobe
./glibprobe
echo W3_S4_RC=$?
RUNEOF

set -- --upload "$WORK/parts/run-glib-mainloop.sh=run-glib-mainloop.sh"
for part in "$WORK"/parts/glibprobe.part*; do
    set -- "$@" --upload "$part=$(basename "$part")"
done

export REUNIX_LOGIN_TIMEOUT="${REUNIX_LOGIN_TIMEOUT:-400}"
if python3 "$ROOT/tests/sysv/w3-s4-probe.py" --tftp "$TFTP" --work "$WORK/guest" \
        --mon-port "$MON_PORT" --telnet-port "$TELNET_PORT" --ram "$RAM" \
        "$@" --command "sh /run-glib-mainloop.sh" --expect REUNIX_GLIB_MAINLOOP_OK \
        > "$log" 2>&1; then
    :
else
    RC=1
fi

check_marker() {
    if grep -Eq "$1" "$log"; then
        echo "PASS $2"
    else
        echo "FAIL $2" >&2
        RC=1
    fi
}

check_marker 'REUNIX_GLIB_MAINLOOP_IDLE hit=' REUNIX_GLIB_MAINLOOP_IDLE
check_marker 'REUNIX_GLIB_MAINLOOP_TIMEOUT hit=' REUNIX_GLIB_MAINLOOP_TIMEOUT
check_marker 'REUNIX_GLIB_MAINLOOP_LOOP_DONE' REUNIX_GLIB_MAINLOOP_LOOP_DONE
check_marker 'REUNIX_GLIB_MAINLOOP_TASK_OK' REUNIX_GLIB_MAINLOOP_TASK_OK
check_marker 'REUNIX_GLIB_MAINLOOP_APP_RUN rc=0 idle=1 timeout=1 activate=1' REUNIX_GLIB_MAINLOOP_APP_RUN
check_marker 'REUNIX_GLIB_MAINLOOP_OK' REUNIX_GLIB_MAINLOOP_OK
check_marker 'W3_S4_RC=0' W3_S4_RC=0

if [ "$RC" != 0 ]; then
    tail -30 "$log" >&2
fi
exit "$RC"
