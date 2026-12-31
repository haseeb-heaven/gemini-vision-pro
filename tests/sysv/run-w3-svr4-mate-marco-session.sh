#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Boot a private UnixWare 1.0 (AT&T SVR4.2) guest, start a MATE session
# (mate-session-manager + marco 1.28.2) over the ReUnix X11 server, wait past
# 30 s, launch the ReUnix Notes GTK 3 app and prove with the marco probe that
# marco stays alive and decorates a managed client window.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="$ROOT/build-x86/svr4"
FONTS="$ROOT/tools/sysv/fonts"
THEME="$ROOT/tests/kernel/theme-1.xml"
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-mate-marco-session}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-mate-marco-session}"
PARTS="$WORK/parts"
SHOT="$ROOT/docs/screenshots/mate-marco-session.png"
RAM="${REUNIX_SVR4_RAM:-320}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4781}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26721}"
log="$WORK/mate-marco-session.log"
RC=0

if [ ! -f "$OUT/Xorg" ] || [ ! -f "$OUT/catbig" ]; then
    sh "$ROOT/tools/w3/build-svr4-x11.sh" >&2
fi
if [ ! -f "$OUT/marco" ] || [ ! -f "$OUT/gschemas.compiled" ]; then
    sh "$ROOT/tools/sysv/mate/build-mate.sh" marco >&2
fi
if [ ! -f "$OUT/mate-session" ] || [ ! -f "$OUT/dbus-daemon" ]; then
    sh "$ROOT/tools/sysv/mate/build-mate-settings-daemon.sh" all >&2
fi
if [ ! -f "$OUT/gtk3app" ]; then
    if [ ! -f "$ROOT/build-x86/w3-s4/usr/lib/libgtk-3.a" ]; then
        sh "$ROOT/tools/w3/build-svr4-gtk.sh" all >&2
    fi
    sh "$ROOT/tools/w3/build-svr4-gtk.sh" gtk-demo >&2
fi

for f in Xorg marco mate-session dbus-daemon gschemas.compiled gtk3app marco-wm-probe; do
    if [ ! -f "$OUT/$f" ]; then
        echo "FAIL $f: $OUT/$f not built" >&2
        exit 1
    fi
done
for f in DejaVuSans.ttf fonts.conf; do
    if [ ! -f "$FONTS/$f" ]; then
        echo "FAIL font: $FONTS/$f missing" >&2
        exit 1
    fi
done
if [ ! -f "$THEME" ]; then
    echo "FAIL theme: $THEME missing" >&2
    exit 1
fi

mkdir -p "$WORK" "$TFTP" "$ROOT/docs/screenshots"
rm -rf "$PARTS"
mkdir -p "$PARTS"
split -b 6000000 "$OUT/marco" "$PARTS/marco.part"
split -b 6000000 "$OUT/mate-session" "$PARTS/mate-session.part"
split -b 6000000 "$OUT/gtk3app" "$PARTS/gtk3app.part"

cat > "$PARTS/run-mate-marco-session.sh" <<'RUNEOF'
mkdir -p /usr/bin /usr/share/fonts/reunix /etc/fonts /tmp/fonts-cache \
         /usr/share/glib-2.0/schemas /usr/share/themes/Menta/metacity-1 \
         /usr/share/themes/Simple/metacity-1 /etc/xdg/autostart \
         /usr/share/mate/autostart /tmp/.config/autostart /tmp/.ICE-unix /tmp
cp /f.ttf /usr/share/fonts/reunix/DejaVuSans.ttf
cp /f.conf /etc/fonts/fonts.conf
cp /gs /usr/share/glib-2.0/schemas/gschemas.compiled
cp /t /usr/share/themes/Menta/metacity-1/metacity-theme-1.xml
cp /t /usr/share/themes/Simple/metacity-1/metacity-theme-1.xml
cat > /usr/bin/marco-run <<'EOF'
#!/sbin/sh
exec /usr/bin/marco > /tmp/marco.log 2>&1
EOF
chmod 755 /usr/bin/marco-run
cat > /etc/xdg/autostart/marco.desktop <<'EOF'
[Desktop Entry]
Type=Application
Name=Marco
Exec=/usr/bin/marco-run
X-MATE-Autostart-Phase=WindowManager
X-MATE-Provides=windowmanager
X-MATE-Autostart-Notify=true
EOF
cp /etc/xdg/autostart/marco.desktop /usr/share/mate/autostart/
cp /etc/xdg/autostart/marco.desktop /tmp/.config/autostart/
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
chmod 1777 /tmp/.ICE-unix 2>/dev/null || true
chmod 755 /X /rm.sh 2>/dev/null || true
ps -e > /tmp/ps.out
while read pid tty time cmd; do
    case "$cmd" in
    X|xdm|Xorg|dtwm) kill -9 $pid ;;
    esac
done < /tmp/ps.out
sleep 1
cat /m[0-9]* > /usr/bin/marco
chmod +x /usr/bin/marco
cat /s[0-9]* > /usr/bin/mate-session
chmod +x /usr/bin/mate-session
cp /dd /usr/bin/dbus-daemon
chmod +x /usr/bin/dbus-daemon
cat /g[0-9]* > /usr/bin/gtk3app
chmod +x /usr/bin/gtk3app
cp /pr /usr/bin/marco-wm-probe
chmod +x /usr/bin/marco-wm-probe
DISPLAY=:0; export DISPLAY
XDG_DATA_DIRS=/usr/share; export XDG_DATA_DIRS
XDG_CONFIG_DIRS=/etc/xdg; export XDG_CONFIG_DIRS
GSETTINGS_SCHEMA_DIR=/usr/share/glib-2.0/schemas; export GSETTINGS_SCHEMA_DIR
GSETTINGS_BACKEND=memory; export GSETTINGS_BACKEND
HOME=/tmp; export HOME
XDG_CURRENT_DESKTOP=MATE; export XDG_CURRENT_DESKTOP
ulimit -d unlimited
ulimit -v 700000
ulimit -m unlimited
/X > /tmp/xorg.log 2>&1 &
xorg_pid=$!
n=0
while [ $n -lt 30 ]; do
    grep REUNIX_XORG_READY /tmp/xorg.log >/dev/null 2>&1 && break
    sleep 1
    n=`expr $n + 1`
done
sleep 8
/usr/bin/dbus-daemon --config-file=/tmp/session.conf --nofork > /tmp/dbus.log 2>&1 &
dbus_pid=$!
sleep 2
DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/reunix-bus
export DBUS_SESSION_BUS_ADDRESS
if kill -0 $dbus_pid 2>/dev/null; then echo REUNIX_DBUS_STARTED; else echo REUNIX_DBUS_DIED; cat /tmp/dbus.log; fi
/usr/bin/mate-session --debug > /tmp/session.log 2>&1 &
sess_pid=$!
sleep 34
echo REUNIX_MATE_SESSION_STARTED
if kill -0 $sess_pid 2>/dev/null; then echo REUNIX_MATE_SESSION_ALIVE; else echo REUNIX_MATE_SESSION_DIED; fi
ps -e > /tmp/ps1.out
if grep 'marco' /tmp/ps1.out >/dev/null 2>&1; then echo REUNIX_MARCO_ALIVE_34S; else echo REUNIX_MARCO_DIED_34S; cat /tmp/marco.log; fi
echo REUNIX_SESSION_LOG_BEGIN
sed 's/^/REUNIX_SESSION_LOG: /' /tmp/session.log
sed 's/^/REUNIX_DBUS_LOG: /' /tmp/dbus.log
sed 's/^/REUNIX_XORG_LOG: /' /tmp/xorg.log
echo REUNIX_SESSION_LOG_END
echo REUNIX_MARCO_LOG_BEGIN
sed 's/^/REUNIX_MARCO_LOG: /' /tmp/marco.log
echo REUNIX_MARCO_LOG_END
rm -f /tmp/gtk3app-probed /tmp/gtk3app-painted
/usr/bin/gtk3app --hold 100000 &
app_pid=$!
n=0
while [ ! -f /tmp/gtk3app-probed ] && [ $n -lt 120 ]; do
    sleep 1
    n=`expr $n + 1`
done
n=0
while [ ! -f /tmp/gtk3app-painted ] && [ $n -lt 60 ]; do
    sleep 1
    n=`expr $n + 1`
done
sleep 2
/usr/bin/marco-wm-probe > /tmp/probe.log 2>&1
echo REUNIX_MARCO_PROBE_BEGIN
cat /tmp/probe.log
echo REUNIX_MARCO_PROBE_END
ps -e > /tmp/ps2.out
if grep 'marco' /tmp/ps2.out >/dev/null 2>&1; then echo REUNIX_MARCO_ALIVE_AFTER_PROBE; else echo REUNIX_MARCO_DIED_AFTER_PROBE; cat /tmp/marco.log; fi
if kill -0 $sess_pid 2>/dev/null; then echo REUNIX_MATE_SESSION_ALIVE_AFTER_PROBE; else echo REUNIX_MATE_SESSION_DIED_AFTER_PROBE; fi
echo CAPTURE_MARCO_SESSION_SCREEN
sleep 4
echo W3_S4_RC=0
RUNEOF

set -- --upload "$OUT/Xorg=X" --upload "$PARTS/run-mate-marco-session.sh=rm.sh" \
       --upload "$FONTS/fonts.conf=f.conf" --upload "$FONTS/DejaVuSans.ttf=f.ttf" \
       --upload "$OUT/gschemas.compiled=gs" --upload "$THEME=t" \
       --upload "$OUT/dbus-daemon=dd" --upload "$OUT/marco-wm-probe=pr" \
       --screendump-on "CAPTURE_MARCO_SESSION_SCREEN=$SHOT"
mi=1
for part in "$PARTS"/marco.part*; do set -- "$@" --upload "$part=m$mi"; mi=$((mi + 1)); done
si=1
for part in "$PARTS"/mate-session.part*; do set -- "$@" --upload "$part=s$si"; si=$((si + 1)); done
gi=1
for part in "$PARTS"/gtk3app.part*; do set -- "$@" --upload "$part=g$gi"; gi=$((gi + 1)); done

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

check_marker 'REUNIX_DBUS_STARTED' REUNIX_DBUS_STARTED
check_marker 'REUNIX_MATE_SESSION_STARTED' REUNIX_MATE_SESSION_STARTED
check_marker 'REUNIX_MATE_SESSION_ALIVE' REUNIX_MATE_SESSION_ALIVE
check_marker 'REUNIX_MARCO_ALIVE_34S' REUNIX_MARCO_ALIVE_34S
check_marker 'REUNIX_MARCO_ALIVE_AFTER_PROBE' REUNIX_MARCO_ALIVE_AFTER_PROBE
check_marker 'REUNIX_MATE_SESSION_ALIVE_AFTER_PROBE' REUNIX_MATE_SESSION_ALIVE_AFTER_PROBE
check_marker 'MARCO_PROBE_PASS FOUND' PROBE_FOUND
check_marker 'MARCO_PROBE_PASS REPARENTED' PROBE_REPARENTED
check_marker 'MARCO_PROBE_PASS VIEWABLE' PROBE_VIEWABLE
check_marker 'MARCO_PROBE_PASS DECORATED_GEOMETRY' PROBE_DECORATED
check_marker 'MARCO_PROBE_PASS TITLEBAR_PIXELS' PROBE_TITLEBAR_PIXELS
check_marker 'MARCO_PROBE_PASS MOVE' PROBE_MOVE
check_marker 'MARCO_PROBE_PASS RESIZE' PROBE_RESIZE
check_marker 'MARCO_PROBE_PASS CLIENT_PIXELS' PROBE_CLIENT_PIXELS
check_marker 'MARCO_PROBE_PASS ICONIFY' PROBE_ICONIFY
check_marker 'MARCO_PROBE_PASS RESTORE' PROBE_RESTORE
check_marker 'MARCO_PROBE_PASS CLOSE' PROBE_CLOSE
check_marker 'MARCO_PROBE_OK' MARCO_PROBE_OK
check_marker 'SCREENDUMP .*mate-marco-session.png' SCREENDUMP-mate-marco-session
check_marker 'W3_S4_RC=0' W3_S4_RC=0

if [ ! -s "$SHOT" ]; then
    echo "FAIL screenshot missing: $SHOT" >&2
    RC=1
fi
if [ "$RC" != 0 ]; then
    tail -60 "$log" >&2
fi
exit "$RC"
