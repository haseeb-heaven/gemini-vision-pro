#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Boot a private UnixWare 1.0 (AT&T SVR4.2) guest, start a real MATE session
# (mate-session-manager 1.28.2 + mate-panel 1.28.8 + marco 1.28.2), then launch
# upstream pluma 1.28.1 and mate-terminal 1.28.3 (static 32-bit builds over
# GTK 3 / gtksourceview-4 / libpeas / vte 0.70.6) inside it and screendump
# each window:
#   pluma         -> opens a text file and shows its contents
#   mate-terminal -> opens an interactive shell prompt that runs real commands
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="$ROOT/build-x86/svr4"
FONTS="$ROOT/tools/sysv/fonts"
THEME="$OUT/theme.xml"
[ -f "$THEME" ] || THEME="$ROOT/tests/kernel/theme-1.xml"
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-mate-apps}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-mate-apps}"
PARTS="$WORK/parts"
PLUMA_SHOT="$ROOT/docs/screenshots/mate-pluma.png"
TERM_SHOT="$ROOT/docs/screenshots/mate-terminal.png"
RAM="${REUNIX_SVR4_RAM:-320}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4781}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26721}"
log="$WORK/mate-apps.log"
RC=0

need_apps=0
for f in pluma mate-terminal pluma-terminal-gschemas.compiled pluma-terminal-data.tar; do
    [ -f "$OUT/$f" ] || need_apps=1
done
if [ "$need_apps" -eq 1 ]; then
    sh "$ROOT/tools/sysv/mate/build-pluma-terminal.sh" all >&2
fi
for f in Xorg catbig dbus-daemon mate-session mate-panel marco caja \
         mate-settings-daemon pluma mate-terminal \
         pluma-terminal-gschemas.compiled pluma-terminal-data.tar; do
    if [ ! -f "$OUT/$f" ]; then
        echo "FAIL $f: $OUT/$f not built" >&2
        exit 1
    fi
done

mkdir -p "$WORK" "$TFTP" "$ROOT/docs/screenshots"
rm -rf "$PARTS"
mkdir -p "$PARTS"
split -b 6000000 "$OUT/marco" "$PARTS/marco.part"
split -b 6000000 "$OUT/mate-session" "$PARTS/mate-session.part"
split -b 6000000 "$OUT/mate-panel" "$PARTS/mate-panel.part"
split -b 6000000 "$OUT/caja" "$PARTS/caja.part"
split -b 6000000 "$OUT/mate-settings-daemon" "$PARTS/mate-settings-daemon.part"
split -b 5500000 "$OUT/pluma" "$PARTS/pluma.part"
split -b 5500000 "$OUT/mate-terminal" "$PARTS/terminal.part"
cp "$OUT/pluma-terminal-data.tar" "$PARTS/data.tar"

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
ICONPY

cat > "$PARTS/run-mate-apps.sh" <<'RUNEOF'
trap '' PIPE
mkdir -p /usr/bin /usr/libexec /usr/share/fonts/reunix /etc/fonts /tmp/fonts-cache /tmp/Desktop \
         /usr/share/glib-2.0/schemas /usr/share/themes/Menta/metacity-1 \
         /usr/share/themes/Simple/metacity-1 /usr/share/applications \
         /usr/share/caja/ui /usr/share/icons/hicolor/48x48/apps \
         /etc/xdg/autostart /usr/share/mate/autostart /tmp/.config/autostart /tmp
chmod 1777 /tmp/.ICE-unix 2>/dev/null || true
mkdir -p /tmp/.ICE-unix 2>/dev/null || true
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
cp /cd1 /usr/share/applications/caja.desktop
cp /f.ttf /usr/share/fonts/reunix/DejaVuSans.ttf
cp /f.conf /etc/fonts/fonts.conf
cp /gs /usr/share/glib-2.0/schemas/gschemas.compiled
cp /t /usr/share/themes/Menta/metacity-1/metacity-theme-1.xml
cp /t /usr/share/themes/Simple/metacity-1/metacity-theme-1.xml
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
ulimit -f 65536
ulimit -d unlimited
ulimit -v 700000
ulimit -m unlimited
ulimit -n 256
chmod 755 /X /cb /rm.sh 2>/dev/null || true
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
cat /pa[0-9]* > /usr/bin/pluma || echo CAT_PLUMA_FAIL
chmod +x /usr/bin/pluma
cat /te[0-9]* > /usr/bin/mate-terminal || echo CAT_TERMINAL_FAIL
chmod +x /usr/bin/mate-terminal
cd /usr/share && tar xf /data.tar || echo DATA_TAR_FAIL; cd /
DISPLAY=:0; export DISPLAY
XDG_DATA_DIRS=/usr/share; export XDG_DATA_DIRS
XDG_CONFIG_DIRS=/etc/xdg; export XDG_CONFIG_DIRS
GSETTINGS_SCHEMA_DIR=/usr/share/glib-2.0/schemas; export GSETTINGS_SCHEMA_DIR
GSETTINGS_BACKEND=memory; export GSETTINGS_BACKEND
HOME=/tmp; export HOME
XDG_CONFIG_HOME=/tmp/.config; export XDG_CONFIG_HOME
XDG_CURRENT_DESKTOP=MATE; export XDG_CURRENT_DESKTOP
GDK_BACKEND=x11; export GDK_BACKEND
G_APPLICATION_NON_UNIQUE=1; export G_APPLICATION_NON_UNIQUE
LANG=C; export LANG
/X > /tmp/xorg.log 2>&1 &
xorg_pid=$!
n=0
while [ $n -lt 30 ]; do
    grep REUNIX_XORG_READY /tmp/xorg.log >/dev/null 2>&1 && break
    sleep 1
    n=`expr $n + 1`
done
sleep 5
/usr/bin/dbus-daemon --config-file=/tmp/session.conf --nofork > /tmp/dbus.log 2>&1 &
dbus_pid=$!
sleep 2
DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/reunix-bus
export DBUS_SESSION_BUS_ADDRESS
if kill -0 $dbus_pid 2>/dev/null; then echo REUNIX_DBUS_STARTED; else echo REUNIX_DBUS_DIED; cat /tmp/dbus.log; fi
/usr/bin/mate-session --debug > /tmp/session.log 2>&1 &
sess_pid=$!
sleep 36
echo REUNIX_MATE_SESSION_STARTED
if kill -0 $sess_pid 2>/dev/null; then echo REUNIX_MATE_SESSION_ALIVE; else echo REUNIX_MATE_SESSION_DIED; fi
ps -e > /tmp/ps2.out
sed 's/^/REUNIX_PS: /' /tmp/ps2.out
sleep 8

printf 'ReUnix editor proof\nAT&T System V R4.2 / UnixWare 1.0\npluma 1.28.1 inside the MATE session\n' > /tmp/reunix-pluma.txt
/usr/bin/pluma /tmp/reunix-pluma.txt > /tmp/pluma.log 2>&1 &
pluma_pid=$!
sleep 60
if kill -0 $pluma_pid 2>/dev/null; then echo REUNIX_PLUMA_ALIVE; else echo REUNIX_PLUMA_DIED; wait $pluma_pid; echo REUNIX_PLUMA_EXIT=$?; fi
echo CAPTURE_PLUMA_SCREEN
sleep 5
if kill -0 $pluma_pid 2>/dev/null; then echo REUNIX_PLUMA_ALIVE_LATE; else echo REUNIX_PLUMA_DIED_LATE; fi
kill -9 $pluma_pid 2>/dev/null || true
sleep 2

ps -e > /tmp/ps3.out
while read pid tty time cmd; do
    case "$cmd" in
    pluma) kill -9 $pid ;;
    esac
done < /tmp/ps3.out
sleep 3
cat > /tmp/reunix-term-demo.sh <<'DEMO'
#!/bin/sh
PS1='reunix# '
export PS1
echo "ReUnix UnixWare 1.0 MATE terminal"
/bin/sh -i <<'CMDS'
uname -a
id
echo REUNIX_TERM_DEMO > /tmp/reunix-term-ran
ls -d /usr/share/pluma
sleep 300
CMDS
DEMO
chmod 755 /tmp/reunix-term-demo.sh
/usr/bin/mate-terminal --disable-factory --geometry=80x24+10+10 -e /tmp/reunix-term-demo.sh > /tmp/terminal.log 2>&1 &
term_pid=$!
n=0
while [ $n -lt 90 ]; do
    [ -f /tmp/reunix-term-ran ] && break
    sleep 1
    n=`expr $n + 1`
done
sleep 5
if kill -0 $term_pid 2>/dev/null; then echo REUNIX_TERMINAL_ALIVE; else echo REUNIX_TERMINAL_DIED; wait $term_pid; echo REUNIX_TERMINAL_EXIT=$?; fi
echo CAPTURE_TERMINAL_SCREEN
sleep 5
if kill -0 $term_pid 2>/dev/null; then echo REUNIX_TERMINAL_ALIVE_LATE; else echo REUNIX_TERMINAL_DIED_LATE; wait $term_pid; echo REUNIX_TERMINAL_EXIT_LATE=$?; fi
kill -9 $term_pid 2>/dev/null || true
echo REUNIX_TERM_RAN_FILE
cat /tmp/reunix-term-ran 2>&1
ps -ef > /tmp/ps4.out
echo REUNIX_MATE_APPS_LOG_BEGIN
sed 's/^/REUNIX_PLUMA_LOG: /' /tmp/pluma.log
sed 's/^/REUNIX_TERMINAL_LOG: /' /tmp/terminal.log
sed 's/^/REUNIX_SESSION_LOG: /' /tmp/session.log
echo REUNIX_MATE_APPS_LOG_END
echo W3_S4_RC=0
RUNEOF

set -- --upload "$OUT/Xorg=X" --upload "$OUT/catbig=cb" \
       --upload "$OUT/dbus-daemon=dd" \
       --upload "$OUT/pluma-terminal-gschemas.compiled=gs" \
       --upload "$OUT/pluma-terminal-data.tar=data.tar" \
       --upload "$FONTS/fonts.conf=f.conf" --upload "$FONTS/DejaVuSans.ttf=f.ttf" \
       --upload "$THEME=t" --upload "$PARTS/run-mate-apps.sh=rm.sh" \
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
       --upload "$PREFIX/usr/share/applications/caja.desktop=cd1" \
       --screendump-on "CAPTURE_PLUMA_SCREEN=$PLUMA_SHOT" \
       --screendump-on "CAPTURE_TERMINAL_SCREEN=$TERM_SHOT"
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
ai=1
for part in "$PARTS"/pluma.part*; do set -- "$@" --upload "$part=pa$ai"; ai=$((ai + 1)); done
ti=1
for part in "$PARTS"/terminal.part*; do set -- "$@" --upload "$part=te$ti"; ti=$((ti + 1)); done

export REUNIX_LOGIN_TIMEOUT="${REUNIX_LOGIN_TIMEOUT:-400}"
export REUNIX_PROBE_CMD_TIMEOUT="${REUNIX_PROBE_CMD_TIMEOUT:-900}"
if python3 "$ROOT/tests/sysv/w3-s4-probe.py" --tftp "$TFTP" --work "$WORK/guest" \
        --mon-port "$MON_PORT" --telnet-port "$TELNET_PORT" --ram "$RAM" \
        "$@" --command "sh /rm.sh" --expect W3_S4_RC=0 > "$log" 2>&1; then
    :
else
    RC=1
fi
rm -rf "$WORK/guest" "$TFTP" "$PARTS"

check_marker() {
    if grep -aEq "$1" "$log"; then
        echo "PASS $2"
    else
        echo "FAIL $2" >&2
        RC=1
    fi
}

check_marker 'REUNIX_DBUS_STARTED' REUNIX_DBUS_STARTED
check_marker 'REUNIX_MATE_SESSION_ALIVE' REUNIX_MATE_SESSION_ALIVE
check_marker 'REUNIX_PLUMA_ALIVE' REUNIX_PLUMA_ALIVE
check_marker 'REUNIX_PLUMA_ALIVE_LATE' REUNIX_PLUMA_ALIVE_LATE
check_marker 'REUNIX_TERMINAL_ALIVE' REUNIX_TERMINAL_ALIVE
check_marker 'REUNIX_TERMINAL_ALIVE_LATE' REUNIX_TERMINAL_ALIVE_LATE
check_marker 'SCREENDUMP .*mate-pluma.png' SCREENDUMP-pluma
check_marker 'SCREENDUMP .*mate-terminal.png' SCREENDUMP-terminal
check_marker 'W3_S4_RC=0' W3_S4_RC=0

for pair in "mate-pluma:$PLUMA_SHOT" "mate-terminal:$TERM_SHOT"; do
    name="${pair%%:*}"
    shot="${pair#*:}"
    if [ ! -s "$shot" ]; then
        echo "FAIL screenshot missing: $shot" >&2
        RC=1
    fi
    ppm="${shot%.png}.ppm"
    if [ -s "$ppm" ] && python3 - "$ppm" <<'HOSTPX'
import sys
data = open(sys.argv[1], 'rb').read()
head = data.split(b'\n', 3)
w, h = map(int, head[1].split())
px = head[3]
bright = 0
for i in range(0, w * h * 3, 3):
    r, g, b = px[i], px[i+1], px[i+2]
    lum = (r * 30 + g * 59 + b * 11) // 100
    if lum > 120:
        bright += 1
sys.exit(0 if bright > 5000 else 1)
HOSTPX
    then
        echo "PASS PIXELS-$name"
    else
        echo "FAIL PIXELS-$name: framebuffer lacks window content" >&2
        RC=1
    fi
    rm -f "$ppm"
done

if [ "$RC" != 0 ]; then
    tail -80 "$log" >&2
fi
exit "$RC"
