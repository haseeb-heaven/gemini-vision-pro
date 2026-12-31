#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Boot the UnixWare 1.0 guest, start the ReUnix X server, a session bus,
# the XSETTINGS bridge, marco, the real mate-panel 1.28.8 (menu-bar,
# launcher, window-list, clock and workspace-switcher applets linked
# statically into the panel) and a GTK 3 window, prove the panel stays alive
# and captures docs/screenshots/mate-panel.png.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="$ROOT/build-x86/svr4"
PREFIX="${REUNIX_W3_PREFIX:-$ROOT/build-x86/mate-s4}"
FONTS="$ROOT/tools/sysv/fonts"
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-mate-panel}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-mate-panel}"
SHOT="$ROOT/docs/screenshots/mate-panel.png"
RAM="${REUNIX_SVR4_RAM:-512}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4791}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26731}"
MATE_WORK="${REUNIX_MATE_WORK:-$HOME/.capy/work/reunix-mate}"
log="$WORK/mate-panel.log"
RC=0

for f in Xorg mate-panel dbus-daemon marco reunix-settings-bridge gtk3app; do
    if [ ! -f "$OUT/$f" ]; then
        echo "FAIL $f: $OUT/$f not built (run tools/sysv/mate/build-mate-settings-daemon.sh all)" >&2
        exit 1
    fi
done
for f in DejaVuSans.ttf fonts.conf; do
    if [ ! -f "$FONTS/$f" ]; then
        echo "FAIL font: $FONTS/$f missing" >&2
        exit 1
    fi
done
if [ ! -d "$PREFIX/usr/share/icons/menta" ] || [ ! -d "$PREFIX/usr/share/icons/mate" ]; then
    echo "FAIL icons: $PREFIX/usr/share/icons missing (run tools/sysv/mate/build-mate-settings-daemon.sh all)" >&2
    exit 1
fi
if [ ! -f "$OUT/gschemas.compiled" ]; then
    echo "FAIL schemas: $OUT/gschemas.compiled missing" >&2
    exit 1
fi
THEME_DIR="$OUT/appearance/usr/share/themes/Menta"
if [ ! -d "$THEME_DIR" ]; then
    echo "FAIL theme: $THEME_DIR missing (run tools/sysv/mate/build-appearance.sh all)" >&2
    exit 1
fi

mkdir -p "$WORK" "$TFTP" "$ROOT/docs/screenshots"
rm -rf "$WORK/payload" "$WORK/icons"
mkdir -p "$WORK/payload/etc/xdg/menus" "$WORK/payload/usr/share/desktop-directories" \
         "$WORK/payload/usr/share/applications" "$WORK/payload/usr/share/mate-panel/layouts" \
         "$WORK/payload/usr/share/mate-panel/applets" "$WORK/payload/usr/share/themes" \
         "$WORK/payload/usr/share/glib-2.0/schemas" "$WORK/payload/usr/share/fonts/reunix" \
         "$WORK/payload/etc/fonts"

MENUS_SRC="$MATE_WORK/work/mate-menus-1.28.1"
if [ ! -d "$MENUS_SRC/layout" ]; then
    if [ ! -f "$MATE_WORK/sources/mate-menus-1.28.1.tar.xz" ]; then
        sh "$ROOT/tools/sysv/mate/fetch-sources.sh"
    fi
    tar xJf "$MATE_WORK/sources/mate-menus-1.28.1.tar.xz" -C "$WORK" \
        mate-menus-1.28.1/layout mate-menus-1.28.1/desktop-directories
    MENUS_SRC="$WORK/mate-menus-1.28.1"
fi
cp "$MENUS_SRC/layout/"*.menu "$WORK/payload/etc/xdg/menus/"
for f in "$MENUS_SRC/desktop-directories/"*.directory.in; do
    [ -f "$f" ] || continue
    cp "$f" "$WORK/payload/usr/share/desktop-directories/$(basename "$f" .in)"
done
cp "$PREFIX/usr/share/applications/caja.desktop" "$WORK/payload/usr/share/applications/"
cat > "$WORK/payload/usr/share/applications/xterm.desktop" <<'DESKTOPEOF'
[Desktop Entry]
Type=Application
Name=Terminal
Comment=AT&T Unix xterm terminal emulator
Exec=/usr/X/bin/xterm
Icon=utilities-terminal
Terminal=false
Categories=MATE;System;TerminalEmulator;
StartupNotify=true
DESKTOPEOF
cat > "$WORK/payload/usr/share/applications/vi.desktop" <<'DESKTOPEOF'
[Desktop Entry]
Type=Application
Name=Editor
Comment=AT&T Unix vi editor
Exec=/usr/bin/vi
Icon=accessories-text-editor
Terminal=true
Categories=MATE;Utility;TextEditor;
StartupNotify=false
DESKTOPEOF
cp "$PREFIX/usr/share/mate-panel/applets/"*.mate-panel-applet "$WORK/payload/usr/share/mate-panel/applets/"
cp "$OUT/gschemas.compiled" "$WORK/payload/usr/share/glib-2.0/schemas/gschemas.compiled"
cp -a "$THEME_DIR" "$WORK/payload/usr/share/themes/Menta"
cp "$FONTS/DejaVuSans.ttf" "$WORK/payload/usr/share/fonts/reunix/DejaVuSans.ttf"
cp "$FONTS/fonts.conf" "$WORK/payload/etc/fonts/fonts.conf"
APPEARANCE="$OUT/appearance"
if [ -d "$APPEARANCE/etc/dconf" ]; then
    mkdir -p "$WORK/payload/etc/dconf"
    cp -a "$APPEARANCE/etc/dconf/." "$WORK/payload/etc/dconf/"
fi
if [ -d "$APPEARANCE/usr/share/backgrounds" ]; then
    mkdir -p "$WORK/payload/usr/share/backgrounds"
    cp -a "$APPEARANCE/usr/share/backgrounds/." "$WORK/payload/usr/share/backgrounds/"
fi
if [ -d "$APPEARANCE/usr/share/reunix" ]; then
    mkdir -p "$WORK/payload/usr/share/reunix"
    cp -a "$APPEARANCE/usr/share/reunix/." "$WORK/payload/usr/share/reunix/"
fi
cat > "$WORK/payload/usr/share/mate-panel/layouts/default.layout" <<'LAYOUTEOF'
[Toplevel top]
expand=true
orientation=bottom
size=32

[Object menu-bar]
object-type=menu-bar
toplevel-id=top
position=0
locked=true

[Object files]
object-type=launcher
launcher-location=/usr/share/applications/caja.desktop
toplevel-id=top
position=150
locked=true

[Object terminal]
object-type=launcher
launcher-location=/usr/share/applications/xterm.desktop
toplevel-id=top
position=200
locked=true

[Object editor]
object-type=launcher
launcher-location=/usr/share/applications/vi.desktop
toplevel-id=top
position=250
locked=true

[Object window-list]
object-type=applet
applet-iid=WnckletFactory::WindowListApplet
toplevel-id=top
position=300
locked=true

[Object workspace-switcher]
object-type=applet
applet-iid=WnckletFactory::WorkspaceSwitcherApplet
toplevel-id=top
position=140
panel-right-stick=true
locked=true

[Object clock]
object-type=applet
applet-iid=ClockAppletFactory::ClockApplet
toplevel-id=top
position=0
panel-right-stick=true
locked=true
LAYOUTEOF
tar --format=ustar -czf "$WORK/payload.tar.gz" -C "$WORK/payload" .

mkdir -p "$WORK/icons/usr/share/icons/mate" "$WORK/icons/usr/share/icons/menta"
cp "$PREFIX/usr/share/icons/mate/index.theme" "$WORK/icons/usr/share/icons/mate/"
for sz in 16x16 22x22 24x24 32x32 48x48; do
    cp -a "$PREFIX/usr/share/icons/mate/$sz" "$WORK/icons/usr/share/icons/mate/"
done
cp -a "$PREFIX/usr/share/icons/menta/." "$WORK/icons/usr/share/icons/menta/"
tar --format=ustar -czf "$WORK/icons.tar.gz" -C "$WORK/icons" .

gzip -c "$OUT/mate-panel" > "$WORK/panel.gz"
gzip -c "$OUT/marco" > "$WORK/marco.gz"
gzip -c "$OUT/gtk3app" > "$WORK/gtk3app.gz"

cat > "$WORK/run-mate-panel.sh" <<'RUNEOF'
cd /
ulimit -f 131072
ulimit -d unlimited
ulimit -v 700000
ulimit -s 65536
mkdir -p /usr/local/mate/bin /work /tmp/fonts-cache /tmp/.ICE-unix
chmod 1777 /tmp/.ICE-unix
/opt/bin/tar xzf /panel-env.tar.gz -C / 2>/dev/null
/opt/bin/tar xzf /icons.tar.gz -C /
/usr/bin/gzip -dc /panel.gz > /usr/local/mate/bin/mate-panel
/usr/bin/gzip -dc /marco.gz > /usr/local/mate/bin/marco
/usr/bin/gzip -dc /gtk3app.gz > /usr/local/mate/bin/gtk3app
cp /dbus-daemon /usr/local/mate/bin/dbus-daemon
cp /reunix-settings-bridge /usr/local/mate/bin/reunix-settings-bridge
chmod 755 /usr/local/mate/bin/mate-panel /usr/local/mate/bin/marco /usr/local/mate/bin/dbus-daemon /usr/local/mate/bin/reunix-settings-bridge /usr/local/mate/bin/gtk3app
echo 0123456789abcdef0123456789abcdef > /etc/machine-id
ps -e > /tmp/ps.out
while read pid tty tm cmd; do
  case "$cmd" in
    X|xdm|Xorg|dtlogin|marco|mate-panel|gtk3app) kill -9 $pid 2>/dev/null ;;
  esac
done < /tmp/ps.out
sleep 1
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
LANG=C; export LANG
XDG_DATA_DIRS=/usr/share:/usr/local/share; export XDG_DATA_DIRS
XDG_CONFIG_DIRS=/etc/xdg; export XDG_CONFIG_DIRS
XDG_CURRENT_DESKTOP=MATE; export XDG_CURRENT_DESKTOP
GSETTINGS_SCHEMA_DIR=/usr/share/glib-2.0/schemas; export GSETTINGS_SCHEMA_DIR
GSETTINGS_BACKEND=memory; export GSETTINGS_BACKEND
GTK_THEME=Menta; export GTK_THEME
/Xorg > /work/xorg.log 2>&1 &
n=0
while [ $n -lt 30 ]; do
    grep REUNIX_XORG_READY /work/xorg.log >/dev/null 2>&1 && break
    sleep 1
    n=`expr $n + 1`
done
if grep REUNIX_XORG_READY /work/xorg.log >/dev/null 2>&1; then echo REUNIX_XORG_READY; else echo REUNIX_XORG_FAILED; fi
rm -f /tmp/reunix-bus
/usr/local/mate/bin/dbus-daemon --config-file=/tmp/session.conf --nofork > /work/dbus.log 2>&1 &
sleep 2
DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/reunix-bus; export DBUS_SESSION_BUS_ADDRESS
/usr/local/mate/bin/reunix-settings-bridge > /work/bridge.log 2>&1 &
sleep 2
/usr/local/mate/bin/marco > /work/marco.log 2>&1 &
sleep 3
( /usr/local/mate/bin/mate-panel > /work/panel.log 2>&1; echo PANEL_EXIT=$? > /work/panel.status ) &
panel_pid=$!
sleep 8
/usr/local/mate/bin/gtk3app --hold 60000 > /work/gtk3app.log 2>&1 &
app_pid=$!
sleep 10
if kill -0 $panel_pid 2>/dev/null; then echo REUNIX_PANEL_ALIVE; else echo REUNIX_PANEL_DEAD; fi
ps -e > /work/ps1.out
if grep 'Failed to load applet' /work/panel.log >/dev/null 2>&1; then
    echo REUNIX_PANEL_APPLET_LOAD_FAIL
else
    echo REUNIX_PANEL_APPLETS_OK
fi
cpu=`ps -e | awk '/mate-pan/ {print $3; exit}'`
echo REUNIX_PANEL_CPU $cpu
sleep 12
if kill -0 $panel_pid 2>/dev/null; then echo REUNIX_PANEL_ALIVE_LATE; else echo REUNIX_PANEL_DEAD_LATE; fi
if kill -0 $app_pid 2>/dev/null; then echo REUNIX_GTK3_CLIENT_ALIVE; else echo REUNIX_GTK3_CLIENT_DEAD; fi
echo CAPTURE_PANEL
sleep 2
echo ===PANEL_LOG
tail -20 /work/panel.log
echo ===END
echo W3_S4_RC=0
RUNEOF

export REUNIX_LOGIN_TIMEOUT="${REUNIX_LOGIN_TIMEOUT:-400}"
if python3 "$ROOT/tests/sysv/w3-s4-probe.py" --tftp "$TFTP" --work "$WORK/guest" \
        --mon-port "$MON_PORT" --telnet-port "$TELNET_PORT" --ram "$RAM" \
        --upload "$OUT/Xorg=Xorg" --upload "$WORK/run-mate-panel.sh=run-mate-panel.sh" \
        --upload "$WORK/payload.tar.gz=panel-env.tar.gz" --upload "$WORK/icons.tar.gz=icons.tar.gz" \
        --upload "$WORK/panel.gz=panel.gz" --upload "$WORK/marco.gz=marco.gz" \
        --upload "$WORK/gtk3app.gz=gtk3app.gz" --upload "$OUT/dbus-daemon=dbus-daemon" \
        --upload "$OUT/reunix-settings-bridge=reunix-settings-bridge" \
        --screendump-on "CAPTURE_PANEL=$SHOT" \
        --command "sh /run-mate-panel.sh" --expect W3_S4_RC=0 > "$log" 2>&1; then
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

check_marker 'REUNIX_XORG_READY' REUNIX_XORG_READY
check_marker 'REUNIX_PANEL_ALIVE' REUNIX_PANEL_ALIVE
check_marker 'REUNIX_PANEL_ALIVE_LATE' REUNIX_PANEL_ALIVE_LATE
check_marker 'REUNIX_PANEL_APPLETS_OK' REUNIX_PANEL_APPLETS_OK
check_marker 'REUNIX_GTK3_CLIENT_ALIVE' REUNIX_GTK3_CLIENT_ALIVE
check_marker 'REUNIX_PANEL_CPU [0-9]+:0[0-9]' REUNIX_PANEL_CPU_IDLE
check_marker 'SCREENDUMP .*mate-panel.png' SCREENDUMP-mate-panel.png
check_marker 'W3_S4_RC=0' W3_S4_RC=0

if [ ! -s "$SHOT" ]; then
    echo "FAIL screenshot missing: $SHOT" >&2
    RC=1
fi
if [ "$RC" != 0 ]; then
    tail -30 "$log" >&2
fi
exit "$RC"
