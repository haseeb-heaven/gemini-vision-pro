#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Boot a private UnixWare 1.0 (AT&T SVR4.2) guest and prove that the MATE
# settings daemon (mate-settings-daemon 1.28.0, static build with the built-in
# xsettings plugin) acquires org.mate.SettingsDaemon, stays alive past 30 s and
# publishes the configured theme and icon theme on _XSETTINGS_S0.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="${REUNIX_SVR4_OUT:-$ROOT/build-x86/svr4}"
PREFIX="${REUNIX_MATE_PREFIX:-$ROOT/build-x86/mate-s4}"
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-mate-msd}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-mate-msd}"
PARTS="$WORK/parts"
RAM="${REUNIX_SVR4_RAM:-320}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4773}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26713}"
log="$WORK/mate-msd.log"
RC=0

if [ ! -f "$OUT/Xorg" ] || [ ! -f "$OUT/catbig" ]; then
    sh "$ROOT/tools/w3/build-svr4-x11.sh" >&2
fi
need_msd=0
for f in "$OUT/mate-settings-daemon" "$OUT/gschemas.compiled" \
         "$PREFIX/usr/lib/mate-settings-daemon/xsettings.mate-settings-plugin"; do
    [ -f "$f" ] || need_msd=1
done
if [ "$need_msd" -eq 1 ]; then
    sh "$ROOT/tools/sysv/mate/build-mate-settings-daemon.sh" settings-daemon >&2
    sh "$ROOT/tools/sysv/mate/build-mate-settings-daemon.sh" schemas >&2
fi
for f in Xorg dbus-daemon dbus-send gschemas.compiled mate-settings-daemon; do
    if [ ! -f "$OUT/$f" ]; then
        echo "FAIL $f: $OUT/$f not built" >&2
        exit 1
    fi
done
PLUGIN_DESC="$PREFIX/usr/lib/mate-settings-daemon/xsettings.mate-settings-plugin"
if [ ! -f "$PLUGIN_DESC" ]; then
    echo "FAIL xsettings plugin descriptor: $PLUGIN_DESC missing" >&2
    exit 1
fi
if [ ! -f "$ROOT/tools/sysv/mate/keyfile/00-reunix-mate-appearance.keyfile" ]; then
    echo "FAIL appearance keyfile defaults missing" >&2
    exit 1
fi

if [ ! -f "$OUT/mate-xsettings-probe" ] || \
        [ "$ROOT/tests/sysv/mate-xsettings-probe.c" -nt "$OUT/mate-xsettings-probe" ]; then
    export REUNIX_SYSROOT="$ROOT/build-x86/sysroot-s4"
    export REUNIX_W3_PREFIX="$ROOT/build-x86/w3-s4"
    [ -f "$REUNIX_W3_PREFIX/usr/lib/libglib-2.0.a" ] || REUNIX_W3_PREFIX="$PREFIX"
    "$ROOT/tools/w3/i386-reunix-cc" -Os \
        "$ROOT/tests/sysv/mate-xsettings-probe.c" \
        -o "$OUT/mate-xsettings-probe" -lX11 || {
        echo "FAIL mate-xsettings-probe build failed" >&2
        exit 1
    }
fi

mkdir -p "$WORK" "$TFTP"
rm -rf "$PARTS"
mkdir -p "$PARTS/payload/usr/libexec" "$PARTS/payload/usr/bin" \
    "$PARTS/payload/usr/lib/mate-settings-daemon" \
    "$PARTS/payload/usr/share/glib-2.0/schemas" \
    "$PARTS/payload/etc/glib-2.0/settings"
cp "$OUT/mate-settings-daemon" "$PARTS/payload/usr/libexec/mate-settings-daemon"
cp "$PLUGIN_DESC" "$PARTS/payload/usr/lib/mate-settings-daemon/xsettings.mate-settings-plugin"
cp "$OUT/gschemas.compiled" "$PARTS/payload/usr/share/glib-2.0/schemas/gschemas.compiled"
cp "$ROOT/tools/sysv/mate/keyfile/00-reunix-mate-appearance.keyfile" \
    "$PARTS/payload/etc/glib-2.0/settings/defaults"
cp "$OUT/dbus-daemon" "$PARTS/payload/usr/bin/dbus-daemon"
cp "$OUT/dbus-send" "$PARTS/payload/usr/bin/dbus-send"
cp "$OUT/mate-xsettings-probe" "$PARTS/payload/xsettings-probe"
cp "$OUT/Xorg" "$PARTS/payload/X"
chmod 755 "$PARTS/payload/usr/libexec/mate-settings-daemon" \
    "$PARTS/payload/usr/bin/dbus-daemon" "$PARTS/payload/usr/bin/dbus-send" \
    "$PARTS/payload/xsettings-probe" "$PARTS/payload/X"
pad_tar() {
    size=$(wc -c < "$1" | awk '{print $1}')
    rem=$((size % 10240))
    if [ "$rem" -ne 0 ]; then
        dd if=/dev/zero bs=1 count=$((10240 - rem)) >> "$1" 2>/dev/null
    fi
}
COPYFILE_DISABLE=1 tar --format=ustar --no-xattrs -cf "$PARTS/payload.tar" \
    -C "$PARTS/payload" .
pad_tar "$PARTS/payload.tar"
split -b 6000000 "$PARTS/payload.tar" "$PARTS/msd.payload.part"
rm -f "$PARTS/payload.tar"

cat > "$PARTS/run-mate-msd.sh" <<'RUNEOF'
ulimit -f 32768
mkdir -p /usr/libexec /usr/bin /usr/lib/mate-settings-daemon /usr/share/glib-2.0/schemas \
         /etc/glib-2.0/settings /tmp
cat /p* > /tmp/mate-msd.tar
cd /
tar xf /tmp/mate-msd.tar 2>/dev/null
rm -f /tmp/mate-msd.tar
chmod 755 /usr/libexec/mate-settings-daemon /usr/bin/dbus-daemon /usr/bin/dbus-send \
    /xsettings-probe /X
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
DISPLAY=:0; export DISPLAY
HOME=/tmp; export HOME
XDG_DATA_DIRS=/usr/share; export XDG_DATA_DIRS
XDG_CONFIG_DIRS=/etc/xdg; export XDG_CONFIG_DIRS
GSETTINGS_SCHEMA_DIR=/usr/share/glib-2.0/schemas; export GSETTINGS_SCHEMA_DIR
GSETTINGS_BACKEND=keyfile; export GSETTINGS_BACKEND
XDG_CURRENT_DESKTOP=MATE; export XDG_CURRENT_DESKTOP
/X > /tmp/xorg.log 2>&1 &
sleep 2
/usr/bin/dbus-daemon --config-file=/tmp/session.conf --nofork > /tmp/dbus.log 2>&1 &
sleep 1
DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/reunix-bus
export DBUS_SESSION_BUS_ADDRESS
echo REUNIX_XSETTINGS_PRE
/xsettings-probe
echo REUNIX_XSETTINGS_PRE_RC=$?
/usr/libexec/mate-settings-daemon --debug > /tmp/msd.log 2>&1 &
mpid=$!
sleep 10
if kill -0 $mpid 2>/dev/null; then echo REUNIX_MSD_ALIVE_10; else wait $mpid; echo REUNIX_MSD_EXIT_10=$?; fi
i=0
while [ $i -lt 15 ]; do
    out=$(/usr/bin/dbus-send --session --print-reply --dest=org.freedesktop.DBus /org/freedesktop/DBus org.freedesktop.DBus.NameHasOwner string:org.mate.SettingsDaemon 2>&1)
    case "$out" in
    *"boolean true"*) echo REUNIX_MSD_NAME_OWNER true; break ;;
    esac
    sleep 2
    i=$((i + 1))
done
if [ $i -ge 15 ]; then echo REUNIX_MSD_NAME_OWNER false; fi
sleep 25
if kill -0 $mpid 2>/dev/null; then echo REUNIX_MSD_ALIVE_AFTER_35S; else wait $mpid; echo REUNIX_MSD_EXIT_AFTER_35S=$?; fi
out=$(/usr/bin/dbus-send --session --print-reply --dest=org.freedesktop.DBus /org/freedesktop/DBus org.freedesktop.DBus.NameHasOwner string:org.mate.SettingsDaemon 2>&1)
case "$out" in
*"boolean true"*) echo REUNIX_MSD_NAME_OWNER_35S true ;;
*) echo REUNIX_MSD_NAME_OWNER_35S false ;;
esac
echo REUNIX_XSETTINGS_POST
/xsettings-probe
echo REUNIX_XSETTINGS_POST_RC=$?
echo REUNIX_MSD_LOG_BEGIN
sed 's/^/REUNIX_MSD_LOG: /' /tmp/msd.log 2>&1
echo REUNIX_MSD_LOG_END
if kill -0 $mpid 2>/dev/null; then echo REUNIX_MSD_STILL_ALIVE_END; kill $mpid 2>/dev/null; fi
echo W3_S4_RC=0
RUNEOF

set -- --upload "$OUT/Xorg=X" --upload "$OUT/catbig=cb" \
       --upload "$PARTS/run-mate-msd.sh=rm.sh"
pi=1
for part in "$PARTS"/msd.payload.part*; do
    set -- "$@" --upload "$part=p$pi"
    pi=$((pi + 1))
done

export REUNIX_LOGIN_TIMEOUT="${REUNIX_LOGIN_TIMEOUT:-400}"
if python3 "$ROOT/tests/sysv/w3-s4-probe.py" --tftp "$TFTP" --work "$WORK/guest" \
        --mon-port "$MON_PORT" --telnet-port "$TELNET_PORT" --ram "$RAM" \
        "$@" --command "sh /rm.sh" --expect W3_S4_RC=0 > "$log" 2>&1; then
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
check_marker 'REUNIX_XSETTINGS_OWNER none' REUNIX_XSETTINGS_PRE_NONE
check_marker 'REUNIX_MSD_ALIVE_10' REUNIX_MSD_ALIVE_10
check_marker 'REUNIX_MSD_NAME_OWNER true' REUNIX_MSD_NAME_OWNER
check_marker 'REUNIX_MSD_ALIVE_AFTER_35S' REUNIX_MSD_ALIVE_AFTER_35S
check_marker 'REUNIX_XSETTINGS_THEME Menta' REUNIX_XSETTINGS_THEME_MENTA
check_marker 'REUNIX_XSETTINGS_ICON menta' REUNIX_XSETTINGS_ICON_MENTA
check_marker 'REUNIX_XSETTINGS_OK' REUNIX_XSETTINGS_OK
check_marker 'W3_S4_RC=0' W3_S4_RC=0
if grep -q 'Name taken or bus went away' "$log"; then
    echo "FAIL mate-settings-daemon lost its bus name" >&2
    RC=1
fi
if [ "$RC" != 0 ]; then
    tail -80 "$log" >&2
fi
exit "$RC"
