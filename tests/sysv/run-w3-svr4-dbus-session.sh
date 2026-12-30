#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Boot a private UnixWare 1.0 (AT&T SVR4.2) guest and prove a usable D-Bus
# session bus: start dbus-daemon through dbus-launch (which exports
# DBUS_SESSION_BUS_ADDRESS), run a real libdbus service that owns a name,
# and complete real dbus-send and libdbus client round trips over the TLI
# AF_UNIX socket shim.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="${REUNIX_SVR4_OUT:-$ROOT/build-x86/svr4}"
OVERLAY="${REUNIX_MATE_PREFIX:-$ROOT/build-x86/mate-s4}"
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-dbus-session}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-dbus-session}"
RAM="${REUNIX_SVR4_RAM:-128}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4788}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26728}"
log="$WORK/dbus-session.log"
RC=0

if [ ! -f "$ROOT/build-x86/sysroot-s4/usr/lib/libc.a" ]; then
    sh "$ROOT/tools/w3/build-svr4-sysroot.sh" >&2
fi
if [ ! -f "$OUT/dbus-daemon" ] || [ ! -f "$OUT/dbus-send" ] \
        || [ ! -f "$OUT/dbus-launch" ] || [ ! -f "$OVERLAY/usr/lib/libdbus-1.a" ]; then
    if [ ! -f "$OVERLAY/usr/lib/libexpat.a" ]; then
        if [ ! -f "$ROOT/build-x86/w3-s4/usr/lib/libexpat.a" ]; then
            sh "$ROOT/tools/w3/build-svr4-gtk.sh" expat >&2
        fi
        mkdir -p "$OVERLAY/usr/lib" "$OVERLAY/usr/lib/pkgconfig" "$OVERLAY/usr/include"
        cp "$ROOT/build-x86/w3-s4/usr/lib/libexpat.a" "$OVERLAY/usr/lib/"
        cp "$ROOT/build-x86/w3-s4/usr/lib/pkgconfig/expat.pc" "$OVERLAY/usr/lib/pkgconfig/"
        cp "$ROOT/build-x86/w3-s4/usr/include/expat"*.h "$OVERLAY/usr/include/"
    fi
    sh "$ROOT/tools/sysv/mate/build-mate-deps.sh" dbus >&2
fi
for f in dbus-daemon dbus-send dbus-launch; do
    if [ ! -f "$OUT/$f" ]; then
        echo "FAIL $f: $OUT/$f not built" >&2
        exit 1
    fi
done
if [ ! -f "$OVERLAY/usr/lib/libdbus-1.a" ]; then
    echo "FAIL libdbus-1.a: $OVERLAY/usr/lib/libdbus-1.a not built" >&2
    exit 1
fi

REUNIX_SYSROOT="$ROOT/build-x86/sysroot-s4" REUNIX_W3_PREFIX="$OVERLAY" \
    "$ROOT/tools/w3/i386-reunix-cc" -Os \
    -I"$OVERLAY/usr/include/dbus-1.0" -I"$OVERLAY/usr/lib/dbus-1.0/include" \
    -o "$OUT/dbus-service-probe" "$ROOT/tests/sysv/dbus-service-probe.c" -ldbus-1
REUNIX_SYSROOT="$ROOT/build-x86/sysroot-s4" REUNIX_W3_PREFIX="$OVERLAY" \
    "$ROOT/tools/w3/i386-reunix-cc" -Os \
    -I"$OVERLAY/usr/include/dbus-1.0" -I"$OVERLAY/usr/lib/dbus-1.0/include" \
    -o "$OUT/dbus-client-probe" "$ROOT/tests/sysv/dbus-client-probe.c" -ldbus-1
if [ ! -f "$OUT/dbus-service-probe" ] || [ ! -f "$OUT/dbus-client-probe" ]; then
    echo "FAIL probe build: service/client probe not built" >&2
    exit 1
fi

mkdir -p "$WORK" "$TFTP"
cat > "$WORK/guest-dbus-session.sh" <<'RUNEOF'
mkdir -p /usr/bin /tmp
cp /dd /usr/bin/dbus-daemon
cp /ds /usr/bin/dbus-send
cp /dl /usr/bin/dbus-launch
cp /svc /usr/bin/dbus-service-probe
cp /cli /usr/bin/dbus-client-probe
chmod 755 /usr/bin/dbus-daemon /usr/bin/dbus-send /usr/bin/dbus-launch \
    /usr/bin/dbus-service-probe /usr/bin/dbus-client-probe
PATH=/usr/bin:/bin:/usr/sbin:/sbin
export PATH
HOME=/tmp
export HOME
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
unset DBUS_SESSION_BUS_ADDRESS
unset DBUS_SESSION_BUS_PID
/usr/bin/dbus-launch --config-file=/tmp/session.conf --sh-syntax \
    > /tmp/dbus-launch.out 2> /tmp/dbus-launch.err
echo REUNIX_DBUS_LAUNCH_RC=$?
sed 's/^/REUNIX_DBUS_LAUNCH_OUT: /' /tmp/dbus-launch.out
sed 's/^/REUNIX_DBUS_LAUNCH_ERR: /' /tmp/dbus-launch.err
. /tmp/dbus-launch.out
echo REUNIX_DBUS_ADDRESS=$DBUS_SESSION_BUS_ADDRESS
echo REUNIX_DBUS_PID=$DBUS_SESSION_BUS_PID
if [ -n "$DBUS_SESSION_BUS_ADDRESS" ]; then
    echo REUNIX_DBUS_ADDRESS_EXPORTED=yes
else
    echo REUNIX_DBUS_ADDRESS_EXPORTED=no
fi
if kill -0 $DBUS_SESSION_BUS_PID 2>/dev/null; then
    echo REUNIX_DBUS_DAEMON_ALIVE=yes
else
    echo REUNIX_DBUS_DAEMON_ALIVE=no
fi
bus_path=`echo "$DBUS_SESSION_BUS_ADDRESS" | sed 's/^unix:path=//' | sed 's/,.*//'`
if [ -n "$bus_path" ]; then
    ls -l "$bus_path" 2>&1 | sed 's/^/REUNIX_DBUS_NODE: /'
fi
/usr/bin/dbus-send --session --print-reply --dest=org.freedesktop.DBus \
    /org/freedesktop/DBus org.freedesktop.DBus.ListNames > /tmp/daemon.out 2>&1
echo REUNIX_DBUS_SEND_DAEMON_RC=$?
sed 's/^/REUNIX_DBUS_SEND_DAEMON: /' /tmp/daemon.out
if grep org.freedesktop.DBus /tmp/daemon.out > /dev/null 2>&1; then
    echo REUNIX_DBUS_SEND_DAEMON_OK
fi
/usr/bin/dbus-service-probe > /tmp/svc.log 2>&1 &
svc_pid=$!
sleep 2
sed 's/^/REUNIX_DBUS_SVC_LOG: /' /tmp/svc.log
if grep REUNIX_DBUS_SERVICE_OWNED /tmp/svc.log > /dev/null 2>&1; then
    echo REUNIX_DBUS_SERVICE_OWNED_OK
fi
/usr/bin/dbus-send --session --print-reply --dest=org.reunix.TestService \
    /org/reunix/Test org.reunix.Test.Echo string:hello > /tmp/echo.out 2>&1
echo REUNIX_DBUS_SEND_ECHO_RC=$?
sed 's/^/REUNIX_DBUS_SEND_ECHO: /' /tmp/echo.out
if grep echo:hello /tmp/echo.out > /dev/null 2>&1; then
    echo REUNIX_DBUS_SEND_ECHO_OK
fi
/usr/bin/dbus-send --session --print-reply --dest=org.freedesktop.DBus \
    /org/freedesktop/DBus org.freedesktop.DBus.NameHasOwner \
    string:org.reunix.TestService > /tmp/owner.out 2>&1
echo REUNIX_DBUS_SEND_OWNER_RC=$?
sed 's/^/REUNIX_DBUS_SEND_OWNER: /' /tmp/owner.out
if grep 'boolean true' /tmp/owner.out > /dev/null 2>&1; then
    echo REUNIX_DBUS_SEND_OWNER_OK
fi
/usr/bin/dbus-client-probe > /tmp/cli.log 2>&1
echo REUNIX_DBUS_CLIENT_RC=$?
sed 's/^/REUNIX_DBUS_CLIENT: /' /tmp/cli.log
sed 's/^/REUNIX_DBUS_SVC_FINAL: /' /tmp/svc.log
kill $svc_pid 2>/dev/null
if [ -n "$DBUS_SESSION_BUS_PID" ]; then
    kill $DBUS_SESSION_BUS_PID 2>/dev/null
fi
echo W3_S4_RC=0
RUNEOF

if python3 "$ROOT/tests/sysv/w3-s4-probe.py" --tftp "$TFTP" --work "$WORK/guest" \
        --mon-port "$MON_PORT" --telnet-port "$TELNET_PORT" --ram "$RAM" \
        --upload "$OUT/dbus-daemon=dd" --upload "$OUT/dbus-send=ds" \
        --upload "$OUT/dbus-launch=dl" \
        --upload "$OUT/dbus-service-probe=svc" \
        --upload "$OUT/dbus-client-probe=cli" \
        --upload "$WORK/guest-dbus-session.sh=gr.sh" \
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

check_marker 'REUNIX_DBUS_ADDRESS_EXPORTED=yes' REUNIX_DBUS_ADDRESS_EXPORTED
check_marker 'REUNIX_DBUS_ADDRESS=unix:path=/tmp' REUNIX_DBUS_ADDRESS_TMP
check_marker 'REUNIX_DBUS_DAEMON_ALIVE=yes' REUNIX_DBUS_DAEMON_ALIVE
check_marker 'REUNIX_DBUS_SEND_DAEMON_OK' REUNIX_DBUS_SEND_DAEMON_OK
check_marker 'REUNIX_DBUS_SERVICE_OWNED_OK' REUNIX_DBUS_SERVICE_OWNED_OK
check_marker 'REUNIX_DBUS_SEND_ECHO_OK' REUNIX_DBUS_SEND_ECHO_OK
check_marker 'REUNIX_DBUS_SEND_OWNER_OK' REUNIX_DBUS_SEND_OWNER_OK
check_marker 'REUNIX_DBUS_CLIENT_OK' REUNIX_DBUS_CLIENT_OK
check_marker 'W3_S4_RC=0' W3_S4_RC=0

rm -f "$WORK/guest/ux-probe.qcow2"
rm -rf "$WORK/guest"
if [ "$RC" != 0 ]; then
    tail -100 "$log" >&2
fi
exit "$RC"
