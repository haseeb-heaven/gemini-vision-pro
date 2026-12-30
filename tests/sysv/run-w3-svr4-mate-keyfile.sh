#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Boot a private UnixWare 1.0 (AT&T SVR4.2) guest and prove that the GLib
# keyfile backend reads the staged MATE defaults from
# /etc/glib-2.0/settings/defaults (Menta theme, menta icon theme, panel layout),
# round-trips g_settings_set through the user keyfile, and is what mate-session
# loads without a dconf daemon (issue #573).
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="${REUNIX_SVR4_OUT:-$ROOT/build-x86/svr4}"
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-mate-keyfile}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-mate-keyfile}"
PARTS="$WORK/parts"
RAM="${REUNIX_SVR4_RAM:-320}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4774}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26714}"
log="$WORK/mate-keyfile.log"
RC=0

if [ ! -f "$OUT/Xorg" ] || [ ! -f "$OUT/catbig" ]; then
    sh "$ROOT/tools/w3/build-svr4-x11.sh" >&2
fi
if [ ! -f "$OUT/mate-session" ] || [ ! -f "$OUT/dbus-daemon" ]; then
    sh "$ROOT/tools/sysv/mate/build-mate.sh" mate-session-manager >&2
fi
if [ ! -f "$OUT/mate-keyfile-probe" ] || \
        [ ! -f "$OUT/appearance/usr/share/glib-2.0/schemas/gschemas.compiled" ]; then
    sh "$ROOT/tools/sysv/mate/build-appearance.sh" all >&2
fi

for f in Xorg catbig dbus-daemon mate-session mate-keyfile-probe \
         appearance/usr/share/glib-2.0/schemas/gschemas.compiled \
         appearance/etc/glib-2.0/settings/defaults; do
    if [ ! -f "$OUT/$f" ]; then
        echo "FAIL $f: $OUT/$f not built" >&2
        exit 1
    fi
done

mkdir -p "$WORK" "$TFTP"
rm -rf "$PARTS"
mkdir -p "$PARTS"
cp "$OUT/Xorg" "$PARTS/f_xorg"
cp "$OUT/catbig" "$PARTS/f_catbig"
cp "$OUT/dbus-daemon" "$PARTS/f_dbus"
cp "$OUT/mate-keyfile-probe" "$PARTS/f_probe"
cp "$OUT/appearance/usr/share/glib-2.0/schemas/gschemas.compiled" "$PARTS/f_schemas"
cp "$OUT/appearance/etc/glib-2.0/settings/defaults" "$PARTS/f_defaults"
split -b 6000000 "$OUT/mate-session" "$PARTS/f_sess"

cat > "$PARTS/run-mate-keyfile.sh" <<'RUNEOF'
ulimit -f 32768
mkdir -p /usr/bin /usr/share/glib-2.0/schemas /etc/glib-2.0/settings \
         /tmp/.config/glib-2.0/settings /tmp/fonts-cache /work
chmod +x /f_probe /f_xorg /f_catbig /f_dbus
cat /f_sess* > /usr/bin/mate-session
chmod +x /usr/bin/mate-session
cp /f_dbus /usr/bin/dbus-daemon
chmod +x /usr/bin/dbus-daemon
cp /f_schemas /usr/share/glib-2.0/schemas/gschemas.compiled
cp /f_defaults /etc/glib-2.0/settings/defaults
for f in /etc/glib-2.0/settings/defaults /usr/share/glib-2.0/schemas/gschemas.compiled; do
    if [ -f "$f" ]; then
        echo "REUNIX_KEYFILE_FILE $f"
    else
        echo "REUNIX_KEYFILE_MISSING $f"
    fi
done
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
XDG_DATA_DIRS=/usr/share; export XDG_DATA_DIRS
XDG_CONFIG_DIRS=/etc/xdg; export XDG_CONFIG_DIRS
GSETTINGS_SCHEMA_DIR=/usr/share/glib-2.0/schemas; export GSETTINGS_SCHEMA_DIR
GSETTINGS_BACKEND=keyfile; export GSETTINGS_BACKEND
G_MESSAGES_DEBUG=all; export G_MESSAGES_DEBUG
HOME=/tmp; export HOME
XDG_CONFIG_HOME=/tmp/.config; export XDG_CONFIG_HOME
XDG_CURRENT_DESKTOP=MATE; export XDG_CURRENT_DESKTOP
/f_xorg > /tmp/xorg.log 2>&1 &
xorg_pid=$!
sleep 2
if kill -0 $xorg_pid 2>/dev/null; then echo REUNIX_XORG_ALIVE; else echo REUNIX_XORG_DIED; cat /tmp/xorg.log; fi
/usr/bin/dbus-daemon --config-file=/tmp/session.conf --nofork > /tmp/dbus.log 2>&1 &
dbus_pid=$!
sleep 1
DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/reunix-bus; export DBUS_SESSION_BUS_ADDRESS
/usr/bin/mate-session --debug > /tmp/session.log 2>&1 &
sess_pid=$!
sleep 6
if kill -0 $sess_pid 2>/dev/null; then echo REUNIX_MATE_SESSION_ALIVE; else echo REUNIX_MATE_SESSION_DIED; fi
/f_probe
echo REUNIX_KEYFILE_PROBE_RC=$?
echo REUNIX_SESSION_LOG_BEGIN
sed 's/^/REUNIX_SESSION_LOG: /' /tmp/session.log
echo REUNIX_SESSION_LOG_END
echo W3_S4_RC=0
RUNEOF

set -- --upload "$PARTS/run-mate-keyfile.sh=rm.sh" \
       --upload "$PARTS/f_xorg=f_xorg" \
       --upload "$PARTS/f_catbig=f_catbig" \
       --upload "$PARTS/f_dbus=f_dbus" \
       --upload "$PARTS/f_probe=f_probe" \
       --upload "$PARTS/f_schemas=f_schemas" \
       --upload "$PARTS/f_defaults=f_defaults"
si=1
for part in "$PARTS"/f_sess*; do set -- "$@" --upload "$part=f_sess$si"; si=$((si + 1)); done

export REUNIX_LOGIN_TIMEOUT="${REUNIX_LOGIN_TIMEOUT:-400}"
if python3 "$ROOT/tests/sysv/w3-s4-probe.py" --tftp "$TFTP" --work "$WORK/guest" \
        --mon-port "$MON_PORT" --telnet-port "$TELNET_PORT" --ram "$RAM" \
        "$@" --command "sh /rm.sh" --expect W3_S4_RC=0 > "$log" 2>&1; then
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

if grep -q 'REUNIX_KEYFILE_MISSING' "$log"; then
    echo "FAIL KEYFILE-missing-file" >&2
    RC=1
else
    echo "PASS KEYFILE-no-missing-file"
fi
check_marker 'REUNIX_XORG_ALIVE' KEYFILE-xorg-alive
check_marker 'REUNIX_KEYFILE_BACKEND env=keyfile type=GKeyfileSettingsBackend' KEYFILE-backend
check_marker 'REUNIX_KEYFILE_DEFAULTS gtk-theme=Menta icon-theme=menta font=DejaVu Sans 10 background=/usr/share/backgrounds/reunix/Flow.png marco-theme=Menta' KEYFILE-defaults
check_marker 'REUNIX_KEYFILE_PANEL toplevel=top orientation=bottom size=32 window-list=WnckletFactory::WindowListApplet clock=ClockAppletFactory::ClockApplet menu-bar=menu-bar' KEYFILE-panel-layout
check_marker 'REUNIX_KEYFILE_SET keyfile=.*/glib-2.0/settings/keyfile exists=1 value=DejaVu Sans 11' KEYFILE-set-persists
check_marker 'REUNIX_KEYFILE_SET_RESTORE value=DejaVu Sans 10' KEYFILE-set-restore
check_marker 'REUNIX_KEYFILE_SET_OK' KEYFILE-set-get
check_marker 'REUNIX_KEYFILE_RC=0' KEYFILE-probe-rc
check_marker 'REUNIX_KEYFILE_OK' KEYFILE-probe-ok
check_marker 'REUNIX_KEYFILE_PROBE_RC=0' KEYFILE-probe-exit
check_marker 'Loading default settings from /etc/glib-2.0/settings/defaults' KEYFILE-session-loaded
check_marker 'Found default implementation keyfile' KEYFILE-session-backend
check_marker 'W3_S4_RC=0' W3_S4_RC=0

if [ "$RC" != 0 ]; then
    tail -120 "$log" >&2
fi
exit "$RC"
