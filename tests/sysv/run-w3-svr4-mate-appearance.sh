#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Boot a private UnixWare 1.0 (AT&T SVR4.2) guest, install the staged MATE
# desktop appearance set (icon theme, Menta GTK 3 theme, wallpaper and the
# GSettings defaults), start the GSettings XSETTINGS bridge and the MATE
# session, and prove that g_settings_set/get works through the default GLib
# keyfile backend and that GTK applies the Menta theme and menta icon theme
# from GSettings (issue #573).
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="${REUNIX_SVR4_OUT:-$ROOT/build-x86/svr4}"
FONTS="$ROOT/tools/sysv/fonts"
THEME="$ROOT/tests/kernel/theme-1.xml"
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-mate-appearance}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-mate-appearance}"
PARTS="$WORK/parts"
SHOT="${REUNIX_SVR4_SHOT:-$ROOT/docs/screenshots/mate-appearance.png}"
RAM="${REUNIX_SVR4_RAM:-320}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4773}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26713}"
log="$WORK/mate-appearance.log"
RC=0

if [ ! -f "$OUT/Xorg" ] || [ ! -f "$OUT/catbig" ]; then
    sh "$ROOT/tools/w3/build-svr4-x11.sh" >&2
fi

need_mate=0
for f in marco mate-session mate-panel dbus-daemon; do
    if [ ! -f "$OUT/$f" ]; then
        need_mate=1
    fi
done
if [ "$need_mate" -eq 1 ]; then
    sh "$ROOT/tools/sysv/mate/build-mate.sh" session >&2
fi

if [ ! -f "$OUT/mate-appearance-probe" ] || \
        [ ! -f "$OUT/reunix-settings-bridge" ] || \
        [ ! -f "$OUT/appearance/usr/share/glib-2.0/schemas/gschemas.compiled" ]; then
    sh "$ROOT/tools/sysv/mate/build-appearance.sh" all >&2
fi

for f in Xorg marco mate-session mate-panel dbus-daemon catbig mate-appearance-probe reunix-settings-bridge; do
    if [ ! -f "$OUT/$f" ]; then
        echo "FAIL $f: $OUT/$f not built" >&2
        exit 1
    fi
done
if [ ! -f "$OUT/appearance/usr/share/icons/mate/24x24/places/start-here.png" ] || \
        [ ! -f "$OUT/appearance/usr/share/themes/Menta/gtk-3.0/gtk.css" ] || \
        [ ! -f "$OUT/appearance/usr/share/backgrounds/reunix/Flow.png" ]; then
    echo "FAIL appearance assets: $OUT/appearance not staged" >&2
    exit 1
fi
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
pad_tar() {
    size=$(wc -c < "$1" | awk '{print $1}')
    rem=$((size % 10240))
    if [ "$rem" -ne 0 ]; then
        dd if=/dev/zero bs=1 count=$((10240 - rem)) >> "$1" 2>/dev/null
    fi
}
COPYFILE_DISABLE=1 tar --format=ustar --no-xattrs -cf "$PARTS/appearance.tar" \
    -C "$OUT/appearance" \
    --exclude 'usr/share/icons/mate/scalable' \
    --exclude 'usr/share/icons/mate/scalable-up-to-32' \
    --exclude 'usr/share/icons/mate/256x256' \
    --exclude 'usr/share/icons/mate/96x96' \
    --exclude 'usr/share/icons/mate/64x64' \
    --exclude 'usr/share/icons/mate/8x8' \
    usr etc
pad_tar "$PARTS/appearance.tar"
split -b 6000000 "$PARTS/appearance.tar" "$PARTS/app.part"
rm -f "$PARTS/appearance.tar"
mkdir -p "$PARTS/extra/usr/bin"
cp "$OUT/Xorg" "$PARTS/extra/X"
cp "$OUT/catbig" "$PARTS/extra/cb"
cp "$OUT/dbus-daemon" "$PARTS/extra/dd"
cp "$FONTS/fonts.conf" "$PARTS/extra/f.conf"
cp "$FONTS/DejaVuSans.ttf" "$PARTS/extra/f.ttf"
cp "$THEME" "$PARTS/extra/t"
cp "$OUT/mate-appearance-probe" "$PARTS/extra/usr/bin/mate-appearance-probe"
cp "$OUT/reunix-settings-bridge" "$PARTS/extra/b"
COPYFILE_DISABLE=1 tar --format=ustar --no-xattrs -cf "$PARTS/extra.tar" -C "$PARTS/extra" .
pad_tar "$PARTS/extra.tar"
split -b 6000000 "$PARTS/extra.tar" "$PARTS/extra.part"
rm -f "$PARTS/extra.tar"
split -b 6000000 "$OUT/marco" "$PARTS/marco.part"
split -b 6000000 "$OUT/mate-session" "$PARTS/mate-session.part"
split -b 6000000 "$OUT/mate-panel" "$PARTS/mate-panel.part"

cat > "$PARTS/run-mate-appearance.sh" <<'RUNEOF'
mkdir -p /usr/bin /usr/share/fonts/reunix /etc/fonts /tmp/fonts-cache \
         /usr/share/themes/Simple/metacity-1 /usr/share/applications /tmp \
         /usr/share/glib-2.0/schemas /usr/share/icons /usr/share/themes \
         /usr/share/backgrounds /etc/dconf/profile /etc/dconf/db/reunix.d
ulimit -f 32768
cat /a* > /tmp/appearance.tar
cat /h* > /tmp/extra.tar
cd /
tar xf /tmp/appearance.tar
tar xf /tmp/extra.tar
if [ -f /usr/share/icons/mate/index.theme ]; then
    echo REUNIX_APPEARANCE_TAR_OK
else
    echo REUNIX_APPEARANCE_TAR_FAILED
fi
rm -f /tmp/appearance.tar /tmp/extra.tar
chmod +x /X /cb /dd /b /usr/bin/mate-appearance-probe
cp /f.ttf /usr/share/fonts/reunix/DejaVuSans.ttf
cp /f.conf /etc/fonts/fonts.conf
cp /t /usr/share/themes/Simple/metacity-1/metacity-theme-1.xml
cat > /usr/share/applications/marco.desktop <<'DESKEOF'
[Desktop Entry]
Type=Application
Name=Marco
Exec=/usr/bin/marco
X-MATE-Autostart-Phase=WindowManager
X-MATE-Provides=windowmanager
X-MATE-Autostart-Notify=true
DESKEOF
cat > /usr/share/applications/mate-panel.desktop <<'DESKEOF'
[Desktop Entry]
Type=Application
Name=Panel
Exec=/usr/bin/mate-panel
X-MATE-AutoRestart=true
X-MATE-Autostart-Phase=Panel
X-MATE-Provides=panel
X-MATE-Autostart-Notify=true
DESKEOF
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
ulimit -d unlimited
ulimit -v 300000
ulimit -m unlimited
ps -ef > /tmp/ps.out
while read uid pid ppid c stime tty time cmd; do
    case "$cmd" in
    /usr/X/bin/X*|/usr/X/bin/xdm*) kill -9 $pid ;;
    esac
done < /tmp/ps.out
sleep 1
/cb /usr/bin/marco /m1 /m2 || echo CATBIG_MARCO_FAIL
chmod +x /usr/bin/marco
/cb /usr/bin/mate-session /s1 /s2 || echo CATBIG_SESSION_FAIL
chmod +x /usr/bin/mate-session
/cb /usr/bin/mate-panel /p1 /p2 || echo CATBIG_PANEL_FAIL
chmod +x /usr/bin/mate-panel
cp /dd /usr/bin/dbus-daemon
chmod +x /usr/bin/dbus-daemon
DISPLAY=:0; export DISPLAY
XDG_DATA_DIRS=/usr/share; export XDG_DATA_DIRS
XDG_CONFIG_DIRS=/etc/xdg; export XDG_CONFIG_DIRS
GSETTINGS_SCHEMA_DIR=/usr/share/glib-2.0/schemas; export GSETTINGS_SCHEMA_DIR
HOME=/tmp; export HOME
XDG_CONFIG_HOME=/tmp/.config; export XDG_CONFIG_HOME
XDG_CURRENT_DESKTOP=MATE; export XDG_CURRENT_DESKTOP
for f in /usr/share/icons/hicolor/index.theme \
         /usr/share/icons/mate/index.theme \
         /usr/share/icons/mate/24x24/places/start-here.png \
         /usr/share/icons/menta/index.theme \
         /usr/share/themes/Menta/gtk-3.0/gtk.css \
         /usr/share/backgrounds/reunix/Flow.png \
         /usr/share/glib-2.0/schemas/gschemas.compiled \
         /etc/dconf/profile/user; do
    if [ -f "$f" ]; then
        echo "REUNIX_APPEARANCE_FILE $f"
    else
        echo "REUNIX_APPEARANCE_MISSING $f"
    fi
done
/X > /tmp/xorg.log 2>&1 &
xorg_pid=$!
sleep 2
/b > /tmp/bridge.log 2>&1 &
bridge_pid=$!
sleep 1
if kill -0 $bridge_pid 2>/dev/null; then echo REUNIX_SETTINGS_BRIDGE_ALIVE; else echo REUNIX_SETTINGS_BRIDGE_DIED; fi
/usr/bin/dbus-daemon --config-file=/tmp/session.conf --nofork > /tmp/dbus.log 2>&1 &
dbus_pid=$!
sleep 1
DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/reunix-bus
export DBUS_SESSION_BUS_ADDRESS
if kill -0 $dbus_pid 2>/dev/null; then echo REUNIX_DBUS_STARTED; else echo REUNIX_DBUS_DIED; cat /tmp/dbus.log; fi
/usr/bin/mate-session --debug > /tmp/session.log 2>&1 &
sess_pid=$!
sleep 6
echo REUNIX_MATE_SESSION_STARTED
/usr/bin/marco > /tmp/marco.log 2>&1 &
marco_pid=$!
/usr/bin/mate-panel > /tmp/panel.log 2>&1 &
panel_pid=$!
sleep 7
if kill -0 $sess_pid 2>/dev/null; then echo REUNIX_MATE_SESSION_ALIVE; else echo REUNIX_MATE_SESSION_DIED; fi
if kill -0 $marco_pid 2>/dev/null; then echo REUNIX_MARCO_ALIVE; else echo REUNIX_MARCO_DIED; fi
if kill -0 $panel_pid 2>/dev/null; then echo REUNIX_PANEL_ALIVE; else echo REUNIX_PANEL_DIED; fi
/usr/bin/mate-appearance-probe
echo REUNIX_APPEARANCE_PROBE_RC=$?
echo REUNIX_MATE_APPEARANCE_LOG_BEGIN
sed 's/^/REUNIX_SESSION_LOG: /' /tmp/session.log
sed 's/^/REUNIX_MARCO_LOG: /' /tmp/marco.log
sed 's/^/REUNIX_PANEL_LOG: /' /tmp/panel.log
sed 's/^/REUNIX_BRIDGE_LOG: /' /tmp/bridge.log
echo REUNIX_MATE_APPEARANCE_LOG_END
echo CAPTURE_MATE_APPEARANCE_SCREEN
sleep 4
echo W3_S4_RC=0
RUNEOF

set -- --upload "$PARTS/run-mate-appearance.sh=rm.sh" \
       --screendump-on "CAPTURE_MATE_APPEARANCE_SCREEN=$SHOT"
ai=1
for part in "$PARTS"/app.part*; do set -- "$@" --upload "$part=a$ai"; ai=$((ai + 1)); done
hi=1
for part in "$PARTS"/extra.part*; do set -- "$@" --upload "$part=h$hi"; hi=$((hi + 1)); done
mi=1
for part in "$PARTS"/marco.part*; do set -- "$@" --upload "$part=m$mi"; mi=$((mi + 1)); done
si=1
for part in "$PARTS"/mate-session.part*; do set -- "$@" --upload "$part=s$si"; si=$((si + 1)); done
pi=1
for part in "$PARTS"/mate-panel.part*; do set -- "$@" --upload "$part=p$pi"; pi=$((pi + 1)); done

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

check_marker 'REUNIX_APPEARANCE_FILE /usr/share/icons/hicolor/index.theme' APPEARANCE-hicolor-index
check_marker 'REUNIX_APPEARANCE_FILE /usr/share/icons/mate/index.theme' APPEARANCE-mate-index
check_marker 'REUNIX_APPEARANCE_FILE /usr/share/icons/mate/24x24/places/start-here.png' APPEARANCE-icon-file
check_marker 'REUNIX_APPEARANCE_FILE /usr/share/icons/menta/index.theme' APPEARANCE-menta-index
check_marker 'REUNIX_APPEARANCE_FILE /usr/share/themes/Menta/gtk-3.0/gtk.css' APPEARANCE-theme-file
check_marker 'REUNIX_APPEARANCE_FILE /usr/share/backgrounds/reunix/Flow.png' APPEARANCE-background
check_marker 'REUNIX_APPEARANCE_FILE /usr/share/glib-2.0/schemas/gschemas.compiled' APPEARANCE-schemas
check_marker 'REUNIX_APPEARANCE_FILE /etc/dconf/profile/user' APPEARANCE-dconf-profile
if grep -q 'REUNIX_APPEARANCE_MISSING' "$log"; then
    echo "FAIL APPEARANCE-missing-file" >&2
    RC=1
else
    echo "PASS APPEARANCE-no-missing-file"
fi
check_marker 'REUNIX_APPEARANCE_BACKEND env=\(unset\) type=GKeyfileSettingsBackend' APPEARANCE-backend-keyfile
check_marker 'REUNIX_APPEARANCE_GSETTINGS_OK' APPEARANCE-gsettings-defaults
check_marker 'REUNIX_APPEARANCE_SET keyfile=.* exists=1 value=DejaVu Sans 11' APPEARANCE-gsettings-set-persists
check_marker 'REUNIX_APPEARANCE_SET_OK' APPEARANCE-gsettings-set
check_marker 'REUNIX_APPEARANCE_GTK_THEME theme=Menta icon-theme=menta' APPEARANCE-gtk-theme-applied
check_marker 'REUNIX_APPEARANCE_GTK_ICON name=start-here loaded=1' APPEARANCE-gtk-icon-applied
check_marker 'REUNIX_SETTINGS_BRIDGE_ALIVE' REUNIX_SETTINGS_BRIDGE_ALIVE
check_marker 'REUNIX_APPEARANCE_ICON name=start-here file=/usr/share/icons/.* exists=1' APPEARANCE-icon-resolves
check_marker 'REUNIX_APPEARANCE_THEME name=Menta .*loaded=1' APPEARANCE-theme-resolves
check_marker 'REUNIX_APPEARANCE_OK' APPEARANCE-probe-ok
check_marker 'REUNIX_APPEARANCE_PROBE_RC=0' APPEARANCE-probe-rc
check_marker 'REUNIX_MATE_SESSION_ALIVE' REUNIX_MATE_SESSION_ALIVE
check_marker 'REUNIX_MARCO_ALIVE' REUNIX_MARCO_ALIVE
check_marker 'REUNIX_PANEL_ALIVE' REUNIX_PANEL_ALIVE
check_marker 'SCREENDUMP .*mate-appearance.png' SCREENDUMP-mate-appearance
check_marker 'W3_S4_RC=0' W3_S4_RC=0

if [ ! -s "$SHOT" ]; then
    echo "FAIL screenshot missing: $SHOT" >&2
    RC=1
fi
if [ "$RC" != 0 ]; then
    tail -80 "$log" >&2
fi
exit "$RC"
