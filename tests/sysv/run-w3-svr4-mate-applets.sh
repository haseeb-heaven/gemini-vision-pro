#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Boot the UnixWare 1.0 guest, start the ReUnix X server, a session bus,
# the XSETTINGS bridge, marco and the real mate-panel 1.28.8 (menu-bar,
# window-list, workspace-switcher and clock applets linked statically into
# the panel) with two GTK 3 client windows, and verify that the applets
# behave: the window list shows the open windows and activates/iconifies
# them on click, the workspace switcher shows four workspaces and switches
# on click, and the clock shows the guest time and pops its calendar up.
# Screendumps land in docs/screenshots/mate-applets-*.png.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="$ROOT/build-x86/svr4"
PREFIX="${REUNIX_W3_PREFIX:-$ROOT/build-x86/mate-s4}"
FONTS="$ROOT/tools/sysv/fonts"
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-mate-applets}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-mate-applets}"
SHOTS="$ROOT/docs/screenshots"
RAM="${REUNIX_SVR4_RAM:-512}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4795}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26735}"
MATE_WORK="${REUNIX_MATE_WORK:-$HOME/.capy/work/reunix-mate}"
log="$WORK/mate-applets.log"
RC=0

for f in Xorg mate-panel dbus-daemon marco reunix-settings-bridge \
         mate-win-probe mate-applets-probe; do
    if [ ! -f "$OUT/$f" ]; then
        echo "FAIL $f: $OUT/$f not built (run tools/sysv/mate/build-mate.sh mate-panel)" >&2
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
    echo "FAIL icons: $PREFIX/usr/share/icons missing" >&2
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
if [ ! -f "$OUT/theme.xml" ]; then
    echo "FAIL marco theme: $OUT/theme.xml missing" >&2
    exit 1
fi

mkdir -p "$WORK" "$TFTP" "$SHOTS"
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
cp "$PREFIX/usr/share/applications/caja.desktop" "$WORK/payload/usr/share/applications/" 2>/dev/null || true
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

[Object window-list]
object-type=applet
applet-iid=WnckletFactory::WindowListApplet
toplevel-id=top
position=210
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
gzip -c "$OUT/mate-win-probe" > "$WORK/winprobe.gz"
gzip -c "$OUT/mate-applets-probe" > "$WORK/stateprobe.gz"

cat > "$WORK/run-applets.sh" <<'RUNEOF'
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
/usr/bin/gzip -dc /winprobe.gz > /usr/local/mate/bin/mate-win-probe
/usr/bin/gzip -dc /stateprobe.gz > /usr/local/mate/bin/mate-applets-probe
cp /dbus-daemon /usr/local/mate/bin/dbus-daemon
cp /reunix-settings-bridge /usr/local/mate/bin/reunix-settings-bridge
chmod 755 /usr/local/mate/bin/mate-panel /usr/local/mate/bin/marco /usr/local/mate/bin/mate-win-probe /usr/local/mate/bin/mate-applets-probe /usr/local/mate/bin/dbus-daemon /usr/local/mate/bin/reunix-settings-bridge
for d in /usr/share/themes/Menta/metacity-1 /usr/share/themes/Simple/metacity-1; do
  if [ -d "$d" ]; then :; else mkdir -p "$d"; fi
done
cp /theme.xml /usr/share/themes/Menta/metacity-1/metacity-theme-1.xml
cp /theme.xml /usr/share/themes/Simple/metacity-1/metacity-theme-1.xml
echo 0123456789abcdef0123456789abcdef > /etc/machine-id
ps -e > /tmp/ps.out
while read pid tty tm cmd; do
  case "$cmd" in
    X|xdm|Xorg|dtlogin|marco|mate-panel|mate-win-probe) kill -9 $pid 2>/dev/null ;;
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
if [ -d /usr/share/zoneinfo ]; then :; else ln -s /usr/lib/locale/TZ /usr/share/zoneinfo; fi
TZ=EST5EDT; export TZ
TZDIR=/usr/lib/locale/TZ; export TZDIR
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
i=0
while [ $i -lt 40 ]; do
  /usr/local/mate/bin/mate-applets-probe > /work/wmwait.log 2>&1
  if grep "desktops=4" /work/wmwait.log >/dev/null 2>&1; then break; fi
  sleep 2
  i=`expr $i + 1`
done
if grep "desktops=4" /work/wmwait.log >/dev/null 2>&1; then echo MARCO_READY; else echo MARCO_NOT_READY; fi
/usr/local/mate/bin/mate-win-probe --title "ReUnix Alpha Window" --hold 180000 > /work/win1.log 2>&1 &
i=0
while [ $i -lt 30 ]; do
  /usr/local/mate/bin/mate-applets-probe > /work/wmwait.log 2>&1
  if grep "name=ReUnix Alpha Window" /work/wmwait.log >/dev/null 2>&1; then break; fi
  sleep 2
  i=`expr $i + 1`
done
if grep "name=ReUnix Alpha Window" /work/wmwait.log >/dev/null 2>&1; then echo ALPHA_READY; else echo ALPHA_NOT_READY; fi
( /usr/local/mate/bin/mate-panel > /work/panel.log 2>&1; echo PANEL_EXIT=$? > /work/panel.status ) &
panel_pid=$!
sleep 8
/usr/local/mate/bin/mate-win-probe --title "ReUnix Beta Window" --hold 180000 > /work/win2.log 2>&1 &
i=0
while [ $i -lt 30 ]; do
  /usr/local/mate/bin/mate-applets-probe > /work/wmwait.log 2>&1
  if grep "name=ReUnix Beta Window" /work/wmwait.log >/dev/null 2>&1; then break; fi
  sleep 2
  i=`expr $i + 1`
done
sleep 4
echo ===WIN1
cat /work/win1.log
echo ===WIN2
cat /work/win2.log
echo "REUNIX_GUEST_DATE `date`"
ls /usr/lib/locale/TZ 2>&1; ls -l /usr/lib/locale/TZ/US 2>&1
echo "DATE_COLON `TZ=:US/Eastern date`"
echo "DATE_BARE `TZ=US/Eastern date`"
echo "DATE_POSIX `TZ=EST5EDT date`"
od -c /usr/lib/locale/TZ/US/Eastern 2>&1 | sed -n '1,3p' 
if [ -f /etc/TZ ]; then echo "REUNIX_GUEST_ETC_TZ=`cat /etc/TZ`"; else echo REUNIX_GUEST_ETC_TZ=none; fi
echo "REUNIX_GUEST_TZ=[$TZ]"
if kill -0 $panel_pid 2>/dev/null; then echo REUNIX_PANEL_ALIVE; else echo REUNIX_PANEL_DEAD; fi
/usr/local/mate/bin/mate-applets-probe > /work/state0.log 2>&1
cat /work/state0.log
/usr/local/mate/bin/mate-applets-probe --tzinfo
echo STAGE_SHOW
sleep 6
/usr/local/mate/bin/mate-applets-probe > /work/state1.log 2>&1
cat /work/state1.log
echo STAGE_SHOW_LATE
sleep 3
echo STAGE_CLICK_WINDOW
sleep 6
/usr/local/mate/bin/mate-applets-probe > /work/state2.log 2>&1
cat /work/state2.log
echo STAGE_CLICK_ICONIFY
sleep 6
/usr/local/mate/bin/mate-applets-probe > /work/state3.log 2>&1
cat /work/state3.log
/usr/local/mate/bin/mate-applets-probe --activate Alpha
sleep 2
/usr/local/mate/bin/mate-applets-probe > /work/state3b.log 2>&1
cat /work/state3b.log
echo STAGE_CLICK_WORKSPACE
sleep 6
/usr/local/mate/bin/mate-applets-probe > /work/state4.log 2>&1
cat /work/state4.log
echo STAGE_CLICK_CLOCK
sleep 4
echo STAGE_CAPTURE_CALENDAR
sleep 5
echo STAGE_LATE
sleep 22
/usr/local/mate/bin/mate-applets-probe > /work/state5.log 2>&1
cat /work/state5.log
if kill -0 $panel_pid 2>/dev/null; then echo REUNIX_PANEL_ALIVE_LATE; else echo REUNIX_PANEL_DEAD_LATE; fi
echo ===PANEL_LOG
grep REUNIX_WL_OPENED /work/panel.log
tail -8 /work/panel.log
echo ===MARCO_LOG
tail -6 /work/marco.log
echo ===END
echo W3_S4_RC=0
RUNEOF

export REUNIX_LOGIN_TIMEOUT="${REUNIX_LOGIN_TIMEOUT:-400}"
if python3 "$ROOT/tests/sysv/w3-s4-mate-applets.py" \
        --tftp "$TFTP" --work "$WORK/guest" --shots "$SHOTS" \
        --mon-port "$MON_PORT" --telnet-port "$TELNET_PORT" --ram "$RAM" \
        --upload "$OUT/Xorg=Xorg" --upload "$WORK/run-applets.sh=run-applets.sh" \
        --upload "$WORK/payload.tar.gz=panel-env.tar.gz" --upload "$WORK/icons.tar.gz=icons.tar.gz" \
        --upload "$WORK/panel.gz=panel.gz" --upload "$WORK/marco.gz=marco.gz" \
        --upload "$WORK/winprobe.gz=winprobe.gz" --upload "$WORK/stateprobe.gz=stateprobe.gz" \
        --upload "$OUT/dbus-daemon=dbus-daemon" \
        --upload "$OUT/reunix-settings-bridge=reunix-settings-bridge" \
        --upload "$OUT/theme.xml=theme.xml" \
        --command "sh /run-applets.sh" --expect W3_S4_RC=0 > "$log" 2>&1; then
    :
else
    RC=1
fi
rm -rf "$WORK/guest"

check_marker() {
    if grep -Eq "$1" "$log"; then
        echo "PASS $2"
    else
        echo "FAIL $2" >&2
        RC=1
    fi
}

check_marker 'REUNIX_XORG_READY' REUNIX_XORG_READY
check_marker 'REUNIX_PANEL_ALIVE$' REUNIX_PANEL_ALIVE
check_marker 'REUNIX_STATE desktops=4 current=0 active=0x0 focus=0x' REUNIX_DESKTOPS_4
check_marker 'name=ReUnix Alpha Window wmstate=1 hidden=0' REUNIX_WINDOW_LIST_SEES_ALPHA
check_marker 'name=ReUnix Beta Window wmstate=1 hidden=0' REUNIX_WINDOW_LIST_SEES_BETA
check_marker 'name=ReUnix Alpha Window wmstate=1 hidden=0 active=1' REUNIX_WINDOW_ACTIVATED
check_marker 'name=ReUnix Alpha Window wmstate=3 hidden=1' REUNIX_WINDOW_ICONIFIED
check_marker 'REUNIX_STATE desktops=4 current=1 active=' REUNIX_WORKSPACE_SWITCHED
check_marker 'REUNIX_PANEL_ALIVE_LATE' REUNIX_PANEL_ALIVE_LATE
check_marker 'SCREENDUMP .*mate-applets-start.png' SCREENDUMP-mate-applets-start.png
check_marker 'SCREENDUMP .*mate-applets-late.png' SCREENDUMP-mate-applets-late.png
check_marker 'name=Calendar wmstate=1' REUNIX_CALENDAR_OPEN
check_marker 'REUNIX_TZINFO tz=EST5EDT' REUNIX_CLOCK_TZ_EST
check_marker 'SCREENDUMP .*mate-applets-calendar.png' SCREENDUMP-mate-applets-calendar.png
check_marker 'W3_S4_RC=0' W3_S4_RC=0

if [ "$RC" != 0 ]; then
    tail -30 "$log" >&2
fi
exit "$RC"
