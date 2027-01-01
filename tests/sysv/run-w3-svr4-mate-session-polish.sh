#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# MATE session polish guest test (AT&T UnixWare 1.0 / SVR4.2, 32-bit x86):
#   1. boots the ReUnix MATE 1.0 image (building it when missing);
#   2. checks the deterministic autostart order
#      (dbus, settings, panel, caja, marco);
#   3. waits past 60 s and verifies every session component is still alive;
#   4. sends a notification via libnotify and verifies nothing dies;
#   5. ends the session with "mate-session --logout" and verifies a clean,
#      non-hanging teardown.
set -eu

ROOT=$(unset CDPATH; cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="${REUNIX_SVR4_OUT:-$ROOT/build-x86/svr4}"
PREFIX="${REUNIX_W3_PREFIX:-$ROOT/build-x86/mate-s4}"
SYSROOT="${REUNIX_SYSROOT:-$ROOT/build-x86/sysroot-s4}"
WORK="${REUNIX_MATE_POLISH_WORK:-$OUT/guest-mate-polish}"
IMAGE="${REUNIX_MATE_POLISH_IMAGE:-$WORK/reunix-sysv-mate-1.0.img}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4775}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26715}"
RAM="${REUNIX_SVR4_RAM:-384}"
TFTP="$WORK/tftp"
log="$WORK/mate-polish.log"
RC=0

if [ ! -f "$IMAGE" ]; then
    echo "== building ReUnix MATE 1.0 image"
    REUNIX_MATE_IMAGE_OUT="$(dirname "$IMAGE")" \
    REUNIX_MATE_MON_PORT="$MON_PORT" REUNIX_MATE_TELNET_PORT="$TELNET_PORT" \
        sh "$ROOT/tools/sysv/mate/build-mate-image.sh" --no-iso >&2 || {
        echo "FAIL image build failed" >&2
        exit 1
    }
fi

PROBE="$OUT/mate-notify-probe"
if [ ! -x "$PROBE" ] || find "$ROOT/tests/sysv/mate-notify-probe.c" -newer "$PROBE" | grep . >/dev/null 2>&1; then
    CFLAGS=$(REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$SYSROOT" \
        "$ROOT/tools/w3/i386-reunix-pkg-config" --cflags libnotify | \
        sed 's/-DG_LOG_DOMAIN=[^ ]*//g')
    LIBS=$(REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$SYSROOT" \
        "$ROOT/tools/w3/i386-reunix-pkg-config" --libs libnotify)
    # shellcheck disable=SC2086
    REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$SYSROOT" \
        "$ROOT/tools/w3/i386-reunix-cc" -Os $CFLAGS \
        "$ROOT/tests/sysv/mate-notify-probe.c" -o "$PROBE" $LIBS || {
        echo "FAIL mate-notify-probe build failed" >&2
        exit 1
    }
fi

mkdir -p "$WORK" "$TFTP"
cat > "$WORK/polish-check.sh" <<'GUESTEOF'
n=0
while [ $n -lt 120 ]; do
    if grep "REUNIX_AUTOSTART_ORDER_END" /work/reunix-session-order.log >/dev/null 2>&1; then break; fi
    sleep 1
    n=`expr $n + 1`
done
echo REUNIX_CHECK_ORDER_BEGIN
sed 's/^/REUNIX_ORDER_LOG: /' /work/reunix-session-order.log
echo REUNIX_CHECK_ORDER_END
expected="REUNIX_AUTOSTART_START mate-settings-daemon
REUNIX_AUTOSTART_START mate-panel
REUNIX_AUTOSTART_START caja
REUNIX_AUTOSTART_START marco"
actual=`grep "REUNIX_AUTOSTART_START" /work/reunix-session-order.log`
if [ "$actual" = "$expected" ]; then
    echo REUNIX_AUTOSTART_ORDER_OK
else
    echo REUNIX_AUTOSTART_ORDER_BAD
fi
sleep 65
ps -ef > /tmp/ps_polish.out 2>&1
sed 's/^/REUNIX_PS: /' /tmp/ps_polish.out
alive() {
    if grep "$1" /tmp/ps_polish.out >/dev/null 2>&1; then
        echo "REUNIX_ALIVE_60S $1"
    else
        echo "REUNIX_DIED_60S $1"
    fi
}
alive dbus-dae
alive mate-ses
alive mate-set
alive mate-pan
alive caja
alive marco
alive Xorg
DISPLAY=:0; export DISPLAY
DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/reunix-bus; export DBUS_SESSION_BUS_ADDRESS
/usr/local/mate/bin/dbus-send --session --print-reply --dest=org.freedesktop.DBus /org/freedesktop/DBus org.freedesktop.DBus.NameHasOwner string:org.mate.SettingsDaemon > /tmp/name.out 2>&1
sed 's/^/REUNIX_NAME_MSD: /' /tmp/name.out
rm -f /tmp/notify_probe.log
echo REUNIX_NOTIFY_PROBE_STARTED
/notify-probe > /tmp/notify_probe.log 2>&1 &
npid=$!
n=0
while [ $n -lt 15 ]; do
    if ! kill -0 $npid 2>/dev/null; then break; fi
    sleep 1
    n=`expr $n + 1`
done
if kill -0 $npid 2>/dev/null; then
    echo REUNIX_NOTIFY_PROBE_BUSY
    kill -9 $npid 2>/dev/null
else
    echo REUNIX_NOTIFY_PROBE_EXITED
fi
sed 's/^/REUNIX_NPLOG: /' /tmp/notify_probe.log
ps -ef > /tmp/ps_polish2.out 2>&1
if grep "mate-set" /tmp/ps_polish2.out >/dev/null 2>&1 && \
   grep "mate-pan" /tmp/ps_polish2.out >/dev/null 2>&1 && \
   grep "caja" /tmp/ps_polish2.out >/dev/null 2>&1 && \
   grep "marco" /tmp/ps_polish2.out >/dev/null 2>&1 && \
   grep "mate-ses" /tmp/ps_polish2.out >/dev/null 2>&1; then
    echo REUNIX_NOTIFY_SURVIVED
else
    echo REUNIX_NOTIFY_KILLED
fi
echo REUNIX_LOGOUT_REQUEST
/usr/local/mate/bin/mate-session --logout > /tmp/logout.out 2>&1
sed 's/^/REUNIX_LOGOUT_OUT: /' /tmp/logout.out
n=0
while [ $n -lt 30 ]; do
    if grep "REUNIX_SESSION_ENDED" /work/reunix-session-end.log >/dev/null 2>&1; then break; fi
    sleep 1
    n=`expr $n + 1`
done
if grep "REUNIX_SESSION_ENDED" /work/reunix-session-end.log >/dev/null 2>&1; then
    echo REUNIX_LOGOUT_ENDED
else
    echo REUNIX_LOGOUT_HUNG
fi
if [ -f /tmp/reunix-session.pid ]; then
    echo REUNIX_SESSION_PID_STALE
else
    echo REUNIX_SESSION_PID_CLEAN
fi
ps -ef > /tmp/ps_polish3.out 2>&1
sed 's/^/REUNIX_PS_AFTER_LOGOUT: /' /tmp/ps_polish3.out
if grep "mate-ses" /tmp/ps_polish3.out >/dev/null 2>&1 || \
   grep "mate-pan" /tmp/ps_polish3.out >/dev/null 2>&1 || \
   grep "Xorg" /tmp/ps_polish3.out >/dev/null 2>&1; then
    echo REUNIX_LOGOUT_LEFTOVER
else
    echo REUNIX_LOGOUT_CLEAN
fi
echo W3_S4_RC=0
GUESTEOF
chmod 755 "$WORK/polish-check.sh"

export REUNIX_LOGIN_TIMEOUT="${REUNIX_LOGIN_TIMEOUT:-400}"
export REUNIX_PROBE_CMD_TIMEOUT="${REUNIX_PROBE_CMD_TIMEOUT:-300}"
if python3 "$ROOT/tests/sysv/w3-s4-probe.py" --image "$IMAGE" --tftp "$TFTP" \
        --work "$WORK/guest" --mon-port "$MON_PORT" --telnet-port "$TELNET_PORT" \
        --ram "$RAM" \
        --upload "$PROBE=notify-probe" \
        --upload "$WORK/polish-check.sh=polish-check.sh" \
        --command "sh /polish-check.sh" --expect "W3_S4_RC=0" > "$log" 2>&1; then
    :
else
    RC=1
fi

check_marker() {
    if grep -Eq "(^|[^A-Za-z0-9_])$1([^A-Za-z0-9_]|$)" "$log"; then
        echo "PASS $2"
    else
        echo "FAIL $2" >&2
        RC=1
    fi
}

check_marker 'REUNIX_AUTOSTART_ORDER_BEGIN' REUNIX_AUTOSTART_ORDER_BEGIN
check_marker 'REUNIX_AUTOSTART_ORDER_END' REUNIX_AUTOSTART_ORDER_END
check_marker 'REUNIX_AUTOSTART_ORDER_OK' REUNIX_AUTOSTART_ORDER_OK
check_marker 'REUNIX_AUTOSTART_READY mate-settings-daemon' REUNIX_AUTOSTART_READY-settings
check_marker 'REUNIX_AUTOSTART_READY mate-panel' REUNIX_AUTOSTART_READY-panel
check_marker 'REUNIX_AUTOSTART_READY caja' REUNIX_AUTOSTART_READY-caja
check_marker 'REUNIX_AUTOSTART_READY marco' REUNIX_AUTOSTART_READY-marco
check_marker 'REUNIX_ALIVE_60S dbus-dae' REUNIX_ALIVE_60S-dbus
check_marker 'REUNIX_ALIVE_60S mate-ses' REUNIX_ALIVE_60S-session
check_marker 'REUNIX_ALIVE_60S mate-set' REUNIX_ALIVE_60S-msd
check_marker 'REUNIX_ALIVE_60S mate-pan' REUNIX_ALIVE_60S-panel
check_marker 'REUNIX_ALIVE_60S caja' REUNIX_ALIVE_60S-caja
check_marker 'REUNIX_ALIVE_60S marco' REUNIX_ALIVE_60S-marco
check_marker 'REUNIX_ALIVE_60S Xorg' REUNIX_ALIVE_60S-xorg
check_marker 'REUNIX_NOTIFY_PROBE_STARTED' REUNIX_NOTIFY_PROBE_STARTED
if grep -E 'REUNIX_NOTIFY_PROBE_(EXITED|BUSY)' "$log" >/dev/null 2>&1; then
    echo PASS REUNIX_NOTIFY_PROBE_END
else
    echo FAIL REUNIX_NOTIFY_PROBE_END >&2
    RC=1
fi
check_marker 'REUNIX_NOTIFY_SURVIVED' REUNIX_NOTIFY_SURVIVED
check_marker 'REUNIX_LOGOUT_REQUEST' REUNIX_LOGOUT_REQUEST
check_marker 'REUNIX_LOGOUT_ENDED' REUNIX_LOGOUT_ENDED
check_marker 'REUNIX_SESSION_PID_CLEAN' REUNIX_SESSION_PID_CLEAN
check_marker 'REUNIX_LOGOUT_CLEAN' REUNIX_LOGOUT_CLEAN
check_marker 'W3_S4_RC=0' W3_S4_RC=0
for bad in 'REUNIX_AUTOSTART_ORDER_BAD' 'REUNIX_AUTOSTART_TIMEOUT' \
           'REUNIX_DIED_60S' 'REUNIX_NOTIFY_KILLED' 'REUNIX_LOGOUT_HUNG' \
           'REUNIX_LOGOUT_LEFTOVER' 'REUNIX_SESSION_PID_STALE'; do
    if grep -q "$bad" "$log" 2>/dev/null || grep "$bad" "$log" >/dev/null 2>&1; then
        echo "FAIL unexpected $bad" >&2
        RC=1
    fi
done

if [ "$RC" != 0 ]; then
    tail -80 "$log" >&2
fi
exit "$RC"
