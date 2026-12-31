#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Boot a private UnixWare 1.0 (AT&T SVR4.2) guest and prove that a real
# session dbus-daemon can bind /tmp/reunix-bus and a real libdbus client can
# connect through the S4 TLI/sockmod socket shim, including a restart with a
# stale socket node left behind by the killed daemon.
set -eu

ROOT=$(unset CDPATH; cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="${REUNIX_SVR4_OUT:-$ROOT/build-x86/svr4}"
OVERLAY="${REUNIX_MATE_PREFIX:-$ROOT/build-x86/mate-s4}"
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-dbus-tli}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-dbus-tli}"
RAM="${REUNIX_SVR4_RAM:-128}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4786}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26726}"
CLIENT="$OUT/dbus-session-probe"
log="$WORK/dbus-tli.log"
RC=0

if [ ! -f "$ROOT/build-x86/sysroot-s4/usr/lib/libc.a" ]; then
    sh "$ROOT/tools/w3/build-svr4-sysroot.sh" >&2
fi
if [ ! -f "$OUT/dbus-daemon" ] || [ ! -f "$OVERLAY/usr/lib/libdbus-1.a" ]; then
    sh "$ROOT/tools/sysv/mate/build-mate.sh" session >&2
fi
if [ ! -f "$OUT/dbus-daemon" ]; then
    echo "FAIL dbus-daemon: $OUT/dbus-daemon not built" >&2
    exit 1
fi
if [ ! -f "$OVERLAY/usr/lib/libdbus-1.a" ]; then
    echo "FAIL libdbus-1.a: $OVERLAY/usr/lib/libdbus-1.a not built" >&2
    exit 1
fi

REUNIX_SYSROOT="$ROOT/build-x86/sysroot-s4" REUNIX_W3_PREFIX="$OVERLAY" \
    "$ROOT/tools/w3/i386-reunix-cc" -Os \
    -I"$OVERLAY/usr/include/dbus-1.0" \
    -I"$OVERLAY/usr/lib/dbus-1.0/include" \
    -o "$CLIENT" "$ROOT/tests/sysv/dbus-session-probe.c" -ldbus-1
if [ ! -f "$CLIENT" ]; then
    echo "FAIL client: $CLIENT not built" >&2
    exit 1
fi

mkdir -p "$WORK" "$TFTP"
cat > "$WORK/guest-dbus.sh" <<'RUNEOF'
cat > /tmp/session.conf <<'DBUSEOF'
<!DOCTYPE busconfig PUBLIC "-//freedesktop//DTD D-Bus Bus Configuration 1.0//EN" "http://www.freedesktop.org/standards/dbus/1.0/busconfig.dtd">
<busconfig>
  <type>session</type>
  <listen>unix:path=/tmp/reunix-bus</listen>
  <policy context="default">
    <allow send_destination="*"/>
    <allow own="*"/>
    <allow eavesdrop="true"/>
  </policy>
</busconfig>
DBUSEOF
rm -f /tmp/reunix-bus
/dd --config-file=/tmp/session.conf --nofork > /tmp/dbus1.log 2>&1 &
dbus1=$!
sleep 1
if kill -0 $dbus1 2>/dev/null; then echo REUNIX_DBUS1_ALIVE=yes; else echo REUNIX_DBUS1_ALIVE=no; fi
if ls /tmp/reunix-bus >/dev/null 2>&1; then echo REUNIX_DBUS_SOCKET1=yes; else echo REUNIX_DBUS_SOCKET1=no; fi
DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/reunix-bus
export DBUS_SESSION_BUS_ADDRESS
/dbus_client
if [ $? -eq 0 ]; then echo REUNIX_CLIENT1_OK; else echo REUNIX_CLIENT1_FAIL; fi
kill -9 $dbus1 2>/dev/null
sleep 1
if ls /tmp/reunix-bus >/dev/null 2>&1; then echo REUNIX_DBUS_STALE=yes; else echo REUNIX_DBUS_STALE=no; fi
/dd --config-file=/tmp/session.conf --nofork > /tmp/dbus2.log 2>&1 &
dbus2=$!
sleep 1
if kill -0 $dbus2 2>/dev/null; then echo REUNIX_DBUS2_ALIVE=yes; else echo REUNIX_DBUS2_ALIVE=no; fi
/dbus_client
if [ $? -eq 0 ]; then echo REUNIX_CLIENT2_OK; else echo REUNIX_CLIENT2_FAIL; fi
echo REUNIX_DBUS1_LOG_BEGIN
cat /tmp/dbus1.log
echo REUNIX_DBUS1_LOG_END
echo REUNIX_DBUS2_LOG_BEGIN
cat /tmp/dbus2.log
echo REUNIX_DBUS2_LOG_END
echo W3_S4_RC=0
RUNEOF

if python3 "$ROOT/tests/sysv/w3-s4-probe.py" --tftp "$TFTP" --work "$WORK/guest" \
        --mon-port "$MON_PORT" --telnet-port "$TELNET_PORT" --ram "$RAM" \
        --upload "$OUT/dbus-daemon=dd" --upload "$CLIENT=dbus_client" \
        --upload "$WORK/guest-dbus.sh=gr.sh" \
        --command "sh /gr.sh" --expect W3_S4_RC=0 > "$log" 2>&1; then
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

check_marker 'REUNIX_TLI_SEMANTICS_OK' REUNIX_TLI_SEMANTICS_OK
check_marker 'REUNIX_DBUS1_ALIVE=yes' REUNIX_DBUS1_ALIVE
check_marker 'REUNIX_DBUS_SOCKET1=yes' REUNIX_DBUS_SOCKET1
check_marker 'REUNIX_CLIENT1_OK' REUNIX_CLIENT1_OK
check_marker 'REUNIX_DBUS_STALE=yes' REUNIX_DBUS_STALE
check_marker 'REUNIX_DBUS2_ALIVE=yes' REUNIX_DBUS2_ALIVE
check_marker 'REUNIX_CLIENT2_OK' REUNIX_CLIENT2_OK
check_marker 'W3_S4_RC=0' W3_S4_RC=0

rm -f "$WORK/guest/ux-probe.qcow2"
rm -rf "$WORK/guest"
if [ "$RC" != 0 ]; then
    tail -80 "$log" >&2
fi
exit "$RC"
