#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Soak the full upstream MATE session (mate-session-manager 1.28.2 +
# mate-panel 1.28.8 + marco 1.28.2 + caja 1.28.1 + mate-settings-daemon 1.28.0 +
# dbus-daemon) over the ReUnix X11 server in a private UnixWare 1.0 guest for
# at least 10 minutes, sampling process memory (ps -el SZ, 4 KiB pages) and
# restart PIDs, checking the logs for error floods and probing the desktop at
# the end.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="$ROOT/build-x86/svr4"
FONTS="$ROOT/tools/sysv/fonts"
if [ -f "$OUT/theme.xml" ]; then
    THEME="$OUT/theme.xml"
else
    THEME="$ROOT/tests/kernel/theme-1.xml"
fi
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-mate-soak}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-mate-soak}"
PARTS="$WORK/parts"
SHOT="$ROOT/docs/screenshots/mate-soak.png"
RAM="${REUNIX_SVR4_RAM:-320}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4778}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26718}"
log="$WORK/mate-soak.log"
RC=0

if [ ! -f "$OUT/Xorg" ] || [ ! -f "$OUT/catbig" ]; then
    sh "$ROOT/tools/w3/build-svr4-x11.sh" >&2
fi

need_mate=0
for f in marco mate-panel dbus-daemon gschemas.compiled caja mate-settings-daemon; do
    if [ ! -f "$OUT/$f" ]; then
        need_mate=1
    fi
done
if [ "$need_mate" -eq 1 ]; then
    sh "$ROOT/tools/sysv/mate/build-mate-settings-daemon.sh" all >&2
fi
if [ ! -f "$OUT/gtk3app" ]; then
    echo "building GTK 3 demo app"
    if [ ! -f "$ROOT/build-x86/w3-s4/usr/lib/libgtk-3.a" ]; then
        sh "$ROOT/tools/w3/build-svr4-gtk.sh" all >&2
    fi
    sh "$ROOT/tools/w3/build-svr4-gtk.sh" gtk-demo >&2
fi

for f in Xorg marco mate-session mate-panel dbus-daemon catbig gschemas.compiled caja mate-settings-daemon gtk3app marco-wm-probe; do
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
split -b 6000000 "$OUT/mate-panel" "$PARTS/mate-panel.part"
split -b 6000000 "$OUT/caja" "$PARTS/caja.part"
split -b 6000000 "$OUT/mate-settings-daemon" "$PARTS/mate-settings-daemon.part"
split -b 6000000 "$OUT/gtk3app" "$PARTS/gtk3app.part"

PREFIX="${REUNIX_W3_PREFIX:-$ROOT/build-x86/mate-s4}"
icon_dir="$PARTS/icons"
mkdir -p "$icon_dir"
python3 - "$icon_dir" <<'ICONPY'
import struct, sys, zlib, os

def png(path, color):
    w = h = 48
    raw = b''
    for y in range(h):
        row = bytearray([0])
        for x in range(w):
            if x < 3 or y < 3 or x >= w - 3 or y >= h - 3:
                row.extend((30, 30, 30))
            else:
                row.extend(color)
        raw += bytes(row)
    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)
    out = b'\x89PNG\r\n\x1a\n'
    out += chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
    out += chunk(b'IDAT', zlib.compress(raw, 9))
    out += chunk(b'IEND', b'')
    open(path, 'wb').write(out)

d = sys.argv[1]
png(os.path.join(d, 'folder.png'), (232, 184, 48))
png(os.path.join(d, 'text-x-generic.png'), (64, 144, 224))
png(os.path.join(d, 'test-caja-icon.png'), (224, 64, 96))
png(os.path.join(d, 'image-missing.png'), (192, 192, 192))
png(os.path.join(d, 'image-loading.png'), (192, 192, 192))
ICONPY

cat > "$PARTS/run-mate-session.sh" <<'RUNEOF'
mkdir -p /usr/bin /usr/libexec /usr/share/fonts/reunix /etc/fonts /tmp/fonts-cache /tmp/Desktop \
         /usr/share/glib-2.0/schemas /usr/share/themes/Menta/metacity-1 \
         /usr/share/themes/Simple/metacity-1 /usr/share/applications \
         /usr/share/caja/ui /usr/share/icons/hicolor/48x48/apps \
         /usr/share/icons/hicolor/48x48/status \
         /etc/xdg/autostart /usr/share/mate/autostart /tmp/.config/autostart /tmp
cp /ui1 /usr/share/caja/ui/caja-spatial-window-ui.xml
cp /ui2 /usr/share/caja/ui/caja-directory-view-ui.xml
cp /ui3 /usr/share/caja/ui/caja-shell-ui.xml
cp /ui4 /usr/share/caja/ui/caja-list-view-ui.xml
cp /ui5 /usr/share/caja/ui/caja-icon-view-ui.xml
cp /ui6 /usr/share/caja/ui/caja-desktop-icon-view-ui.xml
cp /ui7 /usr/share/caja/ui/caja-navigation-window-ui.xml
cp /cs1 /usr/share/caja/caja.css
cp /cs2 /usr/share/caja/caja-desktop.css
cp /cs3 /usr/share/caja/a11y-caja-desktop-base.css
cp /ic1 /usr/share/icons/hicolor/48x48/apps/folder.png
cp /ic2 /usr/share/icons/hicolor/48x48/apps/text-x-generic.png
cp /ic3 /usr/share/icons/hicolor/48x48/apps/test-caja-icon.png
cp /ic4 /usr/share/icons/hicolor/48x48/status/image-missing.png
cp /ic5 /usr/share/icons/hicolor/48x48/status/image-loading.png
cp /cd1 /usr/share/applications/caja.desktop
cp /f.ttf /usr/share/fonts/reunix/DejaVuSans.ttf
cp /f.conf /etc/fonts/fonts.conf
cp /gs /usr/share/glib-2.0/schemas/gschemas.compiled
cp /t /usr/share/themes/Menta/metacity-1/metacity-theme-1.xml
cp /t /usr/share/themes/Simple/metacity-1/metacity-theme-1.xml
ls -l /bin/sh /sbin/sh /usr/bin/sh 2>&1 | sed 's/^/REUNIX_SHELLS: /'
cat > /usr/bin/marco-run <<'EOF'
#!/sbin/sh
exec /usr/bin/marco > /tmp/marco.log 2>&1
EOF
cat > /usr/bin/mate-panel-run <<'EOF'
#!/sbin/sh
exec /usr/bin/mate-panel > /tmp/panel.log 2>&1
EOF
cat > /usr/bin/caja-run <<'EOF'
#!/sbin/sh
REUNIX_CAJA_NO_FDBUS=1; export REUNIX_CAJA_NO_FDBUS
REUNIX_CAJA_NO_VOLUME_MONITOR=1; export REUNIX_CAJA_NO_VOLUME_MONITOR
REUNIX_CAJA_NO_DESKTOP_LINK_MONITOR=1; export REUNIX_CAJA_NO_DESKTOP_LINK_MONITOR
REUNIX_CAJA_NO_XDG_WATCH=1; export REUNIX_CAJA_NO_XDG_WATCH
exec /usr/bin/caja --no-desktop --browser --geometry=480x300+620+470 /tmp/Desktop > /tmp/caja.log 2>&1
EOF
cat > /usr/bin/msd-run <<'EOF'
#!/sbin/sh
exec /usr/libexec/mate-settings-daemon > /tmp/msd.log 2>&1
EOF
chmod 755 /usr/bin/marco-run /usr/bin/mate-panel-run /usr/bin/caja-run /usr/bin/msd-run
cat > /etc/xdg/autostart/marco.desktop <<'EOF'
[Desktop Entry]
Type=Application
Name=Marco
Exec=/usr/bin/marco-run
X-MATE-Autostart-Phase=WindowManager
X-MATE-Provides=windowmanager
X-MATE-Autostart-Notify=true
EOF
cat > /etc/xdg/autostart/mate-panel.desktop <<'EOF'
[Desktop Entry]
Type=Application
Name=Panel
Exec=/usr/bin/mate-panel-run
X-MATE-AutoRestart=true
X-MATE-Autostart-Phase=Panel
X-MATE-Provides=panel
X-MATE-Autostart-Notify=true
EOF
cat > /etc/xdg/autostart/caja.desktop <<'EOF'
[Desktop Entry]
Type=Application
Name=Caja
Exec=/usr/bin/caja-run
NoDisplay=true
X-MATE-Autostart-Phase=Desktop
X-MATE-Autostart-Notify=true
X-MATE-AutoRestart=true
EOF
cat > /etc/xdg/autostart/mate-settings-daemon.desktop <<'EOF'
[Desktop Entry]
Type=Application
Name=MATE Settings Daemon
Exec=/usr/bin/msd-run
NoDisplay=true
X-MATE-Autostart-Phase=Initialization
EOF
cp /etc/xdg/autostart/*.desktop /usr/share/mate/autostart/
cp /etc/xdg/autostart/*.desktop /tmp/.config/autostart/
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
ulimit -f 32768
ulimit -d unlimited
ulimit -v 700000
ulimit -m unlimited
mkdir -p /tmp/.ICE-unix 2>/dev/null || true
chmod 1777 /tmp/.ICE-unix 2>/dev/null || true
chmod 755 /X /cb /rm.sh 2>/dev/null || true
ls -l /X | sed 's/^/REUNIX_XORG_FILE: /'
ps -e > /tmp/ps.out
while read pid tty time cmd; do
    case "$cmd" in
    X|xdm|Xorg|dtwm) kill -9 $pid ;;
    esac
done < /tmp/ps.out
sleep 1
cat /m[0-9]* > /usr/bin/marco || echo CAT_MARCO_FAIL
chmod +x /usr/bin/marco
cat /s[0-9]* > /usr/bin/mate-session || echo CAT_SESSION_FAIL
chmod +x /usr/bin/mate-session
cat /p[0-9]* > /usr/bin/mate-panel || echo CAT_PANEL_FAIL
chmod +x /usr/bin/mate-panel
cp /dd /usr/bin/dbus-daemon
chmod +x /usr/bin/dbus-daemon
cat /c[0-9]* > /usr/bin/caja || echo CAT_CAJA_FAIL
chmod +x /usr/bin/caja
cat /d[0-9]* > /usr/libexec/mate-settings-daemon || echo CAT_MSD_FAIL
chmod +x /usr/libexec/mate-settings-daemon
cat /g[0-9]* > /usr/bin/gtk3app || echo CAT_GTK3APP_FAIL
chmod +x /usr/bin/gtk3app
cp /pr /usr/bin/marco-wm-probe
chmod +x /usr/bin/marco-wm-probe
for b in /usr/bin/marco /usr/bin/mate-session /usr/bin/mate-panel /usr/bin/caja /usr/libexec/mate-settings-daemon /usr/bin/gtk3app /usr/bin/marco-wm-probe; do
    echo "REUNIX_BIN $b `wc -c < $b`"
done
DISPLAY=:0; export DISPLAY
XDG_DATA_DIRS=/usr/share; export XDG_DATA_DIRS
XDG_CONFIG_DIRS=/etc/xdg; export XDG_CONFIG_DIRS
GSETTINGS_SCHEMA_DIR=/usr/share/glib-2.0/schemas; export GSETTINGS_SCHEMA_DIR
GSETTINGS_BACKEND=memory; export GSETTINGS_BACKEND
HOME=/tmp; export HOME
XDG_CURRENT_DESKTOP=MATE; export XDG_CURRENT_DESKTOP
/X > /tmp/xorg.log 2>&1 &
xorg_pid=$!
n=0
while [ $n -lt 30 ]; do
    grep REUNIX_XORG_READY /tmp/xorg.log >/dev/null 2>&1 && break
    sleep 1
    n=`expr $n + 1`
done
sleep 5
echo REUNIX_DISPLAY_PRE=$DISPLAY
/usr/bin/dbus-daemon --config-file=/tmp/session.conf --nofork > /tmp/dbus.log 2>&1 &
dbus_pid=$!
sleep 2
DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/reunix-bus
export DBUS_SESSION_BUS_ADDRESS
G_MESSAGES_DEBUG=all; export G_MESSAGES_DEBUG
ls -l /etc/xdg/autostart | sed 's/^/REUNIX_AUTOSTART_FILE: /'
if kill -0 $dbus_pid 2>/dev/null; then echo REUNIX_DBUS_STARTED; else echo REUNIX_DBUS_DIED; cat /tmp/dbus.log; fi
/usr/bin/mate-session --debug > /tmp/session.log 2>&1 &
sess_pid=$!
sleep 20
n=0
while [ $n -lt 40 ]; do
    ps -e > /tmp/ps2.out
    if grep 'caja' /tmp/ps2.out >/dev/null 2>&1 && \
       grep 'mate-pan' /tmp/ps2.out >/dev/null 2>&1 && \
       grep 'marco' /tmp/ps2.out >/dev/null 2>&1 && \
       grep 'mate-set' /tmp/ps2.out >/dev/null 2>&1; then
        break
    fi
    sleep 1
    n=`expr $n + 1`
done
sleep 20
echo REUNIX_MATE_SESSION_STARTED
if kill -0 $sess_pid 2>/dev/null; then echo REUNIX_MATE_SESSION_ALIVE; else echo REUNIX_MATE_SESSION_DIED; fi
ps -e > /tmp/ps2.out
missing_procs=""
for proc in dbus-daemon mate-session mate-panel caja mate-settings-daemon marco; do
    pattern="$proc"
    case "$proc" in
        dbus-daemon) pattern="dbus-dae" ;;
        mate-session) pattern="mate-ses" ;;
        mate-panel) pattern="mate-pan" ;;
        mate-settings-daemon) pattern="mate-set" ;;
    esac
    if grep "$pattern" /tmp/ps2.out >/dev/null 2>&1; then
        case "$proc" in
            marco) echo REUNIX_AUTOSTART_OK_MARCO ;;
            mate-panel) echo REUNIX_AUTOSTART_OK_PANEL ;;
            caja) echo REUNIX_AUTOSTART_OK_CAJA ;;
            mate-settings-daemon) echo REUNIX_AUTOSTART_OK_MSD ;;
        esac
    else
        missing_procs="$missing_procs $proc"
    fi
done
if [ -n "$missing_procs" ]; then
    echo "REUNIX_PROCESS_MISSING:$missing_procs"
fi
sed 's/^/REUNIX_PS: /' /tmp/ps2.out
ls -l /dev/ticotsord /dev/tcp /dev/ticlts /dev/ptmx 2>&1 | sed 's/^/REUNIX_DEV: /'
echo REUNIX_MATE_SESSION_LOG_BEGIN
sed 's/^/REUNIX_SESSION_LOG: /' /tmp/session.log
sed 's/^/REUNIX_DBUS_LOG: /' /tmp/dbus.log
sed 's/^/REUNIX_MARCO_LOG: /' /tmp/marco.log
sed 's/^/REUNIX_PANEL_LOG: /' /tmp/panel.log
sed 's/^/REUNIX_CAJA_LOG: /' /tmp/caja.log
sed 's/^/REUNIX_MSD_LOG: /' /tmp/msd.log
sed 's/^/REUNIX_XORG_LOG: /' /tmp/xorg.log
sed 's/^/REUNIX_DISPLAY: /' <<EOF
$DISPLAY
EOF
echo REUNIX_MATE_SESSION_LOG_END
ps -el > /tmp/soak-ps.out
for name in dbus-dae mate-ses marco mate-pan caja mate-set; do
    pline=`grep " $name\$" /tmp/soak-ps.out`
    if [ -z "$pline" ]; then
        echo "REUNIX_SOAK_MISSING name=$name"
    else
        set -- $pline
        spid=$4
        shift 9
        echo "REUNIX_SOAK_START name=$name pid=$spid sz=$1"
    fi
done
for f in /tmp/session.log /tmp/dbus.log /tmp/marco.log /tmp/panel.log /tmp/caja.log /tmp/msd.log /tmp/xorg.log; do
    n=`wc -l < $f 2>/dev/null`
    echo "REUNIX_SOAK_LOGSTART file=$f lines=$n"
done
SOAK_SECS=660
SOAK_INTERVAL=30
soak_t=0
while [ "$soak_t" -lt "$SOAK_SECS" ]; do
    sleep "$SOAK_INTERVAL"
    soak_t=`expr $soak_t + $SOAK_INTERVAL`
    ps -el > /tmp/soak-ps.out
    for name in dbus-dae mate-ses marco mate-pan caja mate-set; do
        pline=`grep " $name\$" /tmp/soak-ps.out`
        if [ -z "$pline" ]; then
            echo "REUNIX_SOAK_DEAD t=$soak_t name=$name"
        else
            set -- $pline
            spid=$4
            shift 9
            echo "REUNIX_SOAK_SAMPLE t=$soak_t name=$name pid=$spid sz=$1"
        fi
    done
done
ps -el > /tmp/soak-ps-end.out
for name in dbus-dae mate-ses marco mate-pan caja mate-set; do
    pline=`grep " $name\$" /tmp/soak-ps-end.out`
    if [ -z "$pline" ]; then
        echo "REUNIX_SOAK_END_MISSING name=$name"
    else
        set -- $pline
        spid=$4
        shift 9
        echo "REUNIX_SOAK_END name=$name pid=$spid sz=$1"
    fi
done
for f in /tmp/session.log /tmp/dbus.log /tmp/marco.log /tmp/panel.log /tmp/caja.log /tmp/msd.log /tmp/xorg.log; do
    n=`wc -l < $f 2>/dev/null`
    echo "REUNIX_SOAK_LOGEND file=$f lines=$n"
done
for f in /tmp/marco.log /tmp/panel.log /tmp/caja.log /tmp/msd.log /tmp/dbus.log /tmp/xorg.log; do
    e=`egrep -c "CRITICAL|ERROR|WARNING|Segmentation|abort|fatal" $f 2>/dev/null`
    echo "REUNIX_SOAK_ERRORS file=$f count=$e"
done
echo REUNIX_SOAK_DONE
rm -f /tmp/gtk3app-probed /tmp/gtk3app-painted
/usr/bin/gtk3app --hold 100000 > /tmp/gtk3app.log 2>&1 &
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
sleep 5
/usr/bin/marco-wm-probe > /tmp/probe.log 2>&1
echo REUNIX_MARCO_PROBE_BEGIN
cat /tmp/probe.log
echo REUNIX_MARCO_PROBE_END
sed 's/^/REUNIX_GTK3APP_LOG: /' /tmp/gtk3app.log
ps -ef > /tmp/ps3.out
if grep 'marco' /tmp/ps3.out >/dev/null 2>&1; then echo REUNIX_MARCO_ALIVE_AFTER_PROBE; else echo REUNIX_MARCO_DIED; cat /tmp/marco.log; fi
if kill -0 $sess_pid 2>/dev/null; then echo REUNIX_MATE_SESSION_ALIVE_AFTER_PROBE; else echo REUNIX_MATE_SESSION_DIED; fi
echo CAPTURE_MATE_SOAK_SCREEN
sleep 4
echo W3_S4_RC=0
RUNEOF

set -- --upload "$OUT/Xorg=X" --upload "$PARTS/run-mate-session.sh=rm.sh" \
       --upload "$FONTS/fonts.conf=f.conf" --upload "$FONTS/DejaVuSans.ttf=f.ttf" \
       --upload "$OUT/catbig=cb" --upload "$OUT/gschemas.compiled=gs" \
       --upload "$THEME=t" --upload "$OUT/dbus-daemon=dd" \
       --upload "$OUT/marco-wm-probe=pr" \
       --upload "$PREFIX/usr/share/caja/ui/caja-spatial-window-ui.xml=ui1" \
       --upload "$PREFIX/usr/share/caja/ui/caja-directory-view-ui.xml=ui2" \
       --upload "$PREFIX/usr/share/caja/ui/caja-shell-ui.xml=ui3" \
       --upload "$PREFIX/usr/share/caja/ui/caja-list-view-ui.xml=ui4" \
       --upload "$PREFIX/usr/share/caja/ui/caja-icon-view-ui.xml=ui5" \
       --upload "$PREFIX/usr/share/caja/ui/caja-desktop-icon-view-ui.xml=ui6" \
       --upload "$PREFIX/usr/share/caja/ui/caja-navigation-window-ui.xml=ui7" \
       --upload "$PREFIX/usr/share/caja/caja.css=cs1" \
       --upload "$PREFIX/usr/share/caja/caja-desktop.css=cs2" \
       --upload "$PREFIX/usr/share/caja/a11y-caja-desktop-base.css=cs3" \
       --upload "$icon_dir/folder.png=ic1" \
       --upload "$icon_dir/text-x-generic.png=ic2" \
       --upload "$icon_dir/test-caja-icon.png=ic3" \
       --upload "$icon_dir/image-missing.png=ic4" \
       --upload "$icon_dir/image-loading.png=ic5" \
       --upload "$PREFIX/usr/share/applications/caja.desktop=cd1" \
       --screendump-on "CAPTURE_MATE_SOAK_SCREEN=$SHOT"
mi=1
for part in "$PARTS"/marco.part*; do set -- "$@" --upload "$part=m$mi"; mi=$((mi + 1)); done
si=1
for part in "$PARTS"/mate-session.part*; do set -- "$@" --upload "$part=s$si"; si=$((si + 1)); done
pi=1
for part in "$PARTS"/mate-panel.part*; do set -- "$@" --upload "$part=p$pi"; pi=$((pi + 1)); done
ci=1
for part in "$PARTS"/caja.part*; do set -- "$@" --upload "$part=c$ci"; ci=$((ci + 1)); done
di=1
for part in "$PARTS"/mate-settings-daemon.part*; do set -- "$@" --upload "$part=d$di"; di=$((di + 1)); done
gi=1
for part in "$PARTS"/gtk3app.part*; do set -- "$@" --upload "$part=g$gi"; gi=$((gi + 1)); done

export REUNIX_LOGIN_TIMEOUT="${REUNIX_LOGIN_TIMEOUT:-400}"
export REUNIX_PROBE_CMD_TIMEOUT="${REUNIX_PROBE_CMD_TIMEOUT:-1800}"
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
check_marker 'REUNIX_AUTOSTART_OK_MARCO' REUNIX_AUTOSTART_OK_MARCO
check_marker 'REUNIX_AUTOSTART_OK_PANEL' REUNIX_AUTOSTART_OK_PANEL
check_marker 'REUNIX_AUTOSTART_OK_CAJA' REUNIX_AUTOSTART_OK_CAJA
check_marker 'REUNIX_AUTOSTART_OK_MSD' REUNIX_AUTOSTART_OK_MSD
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
check_marker 'REUNIX_SOAK_DONE' SOAK_DONE
check_marker 'SCREENDUMP .*mate-soak.png' SCREENDUMP-mate-soak
check_marker 'W3_S4_RC=0' W3_S4_RC=0
if grep -q 'REUNIX_SOAK_DEAD' "$log" || grep -q 'REUNIX_SOAK_END_MISSING' "$log"; then
    echo "FAIL soak process died: $(grep -m1 -E 'REUNIX_SOAK_DEAD|REUNIX_SOAK_END_MISSING' "$log")" >&2
    RC=1
fi
if ! python3 - "$log" "$ROOT" <<'SOAKCHECK'
import os, re, sys
text = open(sys.argv[1]).read()
root = sys.argv[2]
lines = text.splitlines()
starts = {}
ends = {}
samples = {}
for line in lines:
    m = re.search(r'REUNIX_SOAK_START name=(\S+) pid=(\d+) sz=(\d+)', line)
    if m:
        starts[m.group(1)] = (int(m.group(2)), int(m.group(3)))
    m = re.search(r'REUNIX_SOAK_SAMPLE t=(\d+) name=(\S+) pid=(\d+) sz=(\d+)', line)
    if m:
        samples.setdefault(int(m.group(1)), {})[m.group(2)] = (int(m.group(3)), int(m.group(4)))
    m = re.search(r'REUNIX_SOAK_END name=(\S+) pid=(\d+) sz=(\d+)', line)
    if m:
        ends[m.group(1)] = (int(m.group(2)), int(m.group(3)))
names = ['dbus-dae', 'mate-ses', 'marco', 'mate-pan', 'caja', 'mate-set']
ok = True
if len(starts) < 6:
    print('FAIL soak baseline missing:', sorted(starts))
    ok = False
ts = sorted(samples)
print('SOAK samples=%d span=%ds' % (len(ts), (ts[-1] - ts[0]) if len(ts) > 1 else 0))
if len(ts) < 19:
    print('FAIL soak too short: %d samples' % len(ts))
    ok = False
for name in names:
    series = []
    for t in ts:
        row = samples[t]
        if name not in row:
            print('FAIL soak missing sample for %s at t=%d' % (name, t))
            ok = False
            continue
        series.append(row[name])
    if not series:
        ok = False
        continue
    pids = sorted(set(p[0] for p in series))
    szs = [p[1] for p in series]
    print('SOAK name=%s pids=%s sz_pages_start=%s sz_pages_min=%s sz_pages_max=%s sz_pages_end=%s delta_pages=%s' % (
        name, ','.join(str(p) for p in pids), szs[0], min(szs), max(szs), szs[-1], szs[-1] - szs[0]))
    if len(pids) != 1:
        print('FAIL soak pid changed for %s: %s' % (name, pids))
        ok = False
    if ends.get(name, (None, None))[0] != pids[0]:
        print('FAIL soak end pid differs for %s' % name)
        ok = False
for name in names:
    if name not in starts:
        print('FAIL soak start missing for %s' % name)
logstart = {}
logend = {}
for line in lines:
    m = re.search(r'REUNIX_SOAK_LOGSTART file=(\S+) lines=(\d+)', line)
    if m:
        logstart[m.group(1)] = int(m.group(2))
    m = re.search(r'REUNIX_SOAK_LOGEND file=(\S+) lines=(\d+)', line)
    if m:
        logend[m.group(1)] = int(m.group(2))
for f in sorted(logstart):
    d = logend.get(f, 0) - logstart[f]
    print('SOAK log=%s lines_start=%d lines_end=%d delta=%d' % (f, logstart[f], logend.get(f, 0), d))
    if d > 500:
        print('FAIL soak log flood: %s grew %d lines' % (f, d))
        ok = False
errs = re.findall(r'REUNIX_SOAK_ERRORS file=(\S+) count=(\d+)', text)
print('SOAK error_counts=' + ','.join('%s:%s' % (f, c) for f, c in errs))
binmap = {
    '/usr/bin/marco': 'build-x86/svr4/marco',
    '/usr/bin/mate-session': 'build-x86/svr4/mate-session',
    '/usr/bin/mate-panel': 'build-x86/svr4/mate-panel',
    '/usr/bin/caja': 'build-x86/svr4/caja',
    '/usr/libexec/mate-settings-daemon': 'build-x86/svr4/mate-settings-daemon',
    '/usr/bin/gtk3app': 'build-x86/svr4/gtk3app',
    '/usr/bin/marco-wm-probe': 'build-x86/svr4/marco-wm-probe',
}
for path, size in re.findall(r'REUNIX_BIN (\S+) (\d+)', text):
    want = os.path.getsize(os.path.join(root, binmap[path])) if path in binmap else None
    print('SOAK bin=%s guest_size=%s host_size=%s' % (path, size, want))
    if want is not None and int(size) != want:
        print('FAIL soak uploaded binary truncated: %s guest=%s host=%s' % (path, size, want))
        ok = False
sys.exit(0 if ok else 1)
SOAKCHECK
then
    RC=1
fi
if grep -q 'REUNIX_PROCESS_MISSING:' "$log"; then
    echo "FAIL missing live processes:$(grep -m1 'REUNIX_PROCESS_MISSING:' "$log" | sed 's/.*REUNIX_PROCESS_MISSING://')" >&2
    RC=1
fi

rm -f "${SHOT%.png}.ppm"
if [ ! -s "$SHOT" ]; then
    echo "FAIL screenshot missing: $SHOT" >&2
    RC=1
fi
if [ "$RC" != 0 ]; then
    tail -60 "$log" >&2
fi
exit "$RC"
