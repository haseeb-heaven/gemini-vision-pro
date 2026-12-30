#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Run upstream caja 1.28.1 (static 32-bit build) over the ReUnix X11 server in
# a private UnixWare 1.0 guest.  This currently checks only build/launch
# liveness and captures the screen; it does not assert that desktop icons or
# folder contents rendered, because the guest GTask/main-loop issue is still
# open.  In the current guest caja exits after two GModule warnings, so the
# liveness checks below fail honestly until that is fixed.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="$ROOT/build-x86/svr4"
PREFIX="$ROOT/build-x86/mate-s4"
FONTS="$ROOT/tools/sysv/fonts"
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-caja}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-caja}"
PARTS="$WORK/parts"
SHOT="$ROOT/docs/screenshots/caja-desktop.png"
SHOT_FOLDER="$ROOT/docs/screenshots/caja-folder.png"
RAM="${REUNIX_SVR4_RAM:-320}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4772}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26712}"
log="$WORK/caja.log"
RC=0

if [ ! -f "$OUT/Xorg" ] || [ ! -f "$OUT/catbig" ]; then
    sh "$ROOT/tools/w3/build-svr4-x11.sh" >&2
fi
if [ ! -f "$OUT/caja" ] || [ ! -f "$PREFIX/usr/share/caja/ui/caja-desktop-icon-view-ui.xml" ]; then
    sh "$ROOT/tools/sysv/mate/build-caja.sh" >&2
fi

for f in Xorg caja catbig dbus-daemon gschemas.compiled; do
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

mkdir -p "$WORK" "$TFTP" "$ROOT/docs/screenshots"
rm -rf "$PARTS"
mkdir -p "$PARTS"
split -b 6000000 "$OUT/caja" "$PARTS/caja.part"
icon_dir="$PARTS/icons"
mkdir -p "$icon_dir"
python3 - "$icon_dir" <<'PYEOF'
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
PYEOF

cat > "$PARTS/run-caja.sh" <<'RUNEOF'
mkdir -p /usr/bin /usr/share/fonts/reunix /etc/fonts /tmp/fonts-cache \
         /usr/share/glib-2.0/schemas /usr/share/caja/ui /usr/share/applications \
         /usr/share/icons/hicolor/48x48/apps /tmp/Desktop/Projects
cp /f.ttf /usr/share/fonts/reunix/DejaVuSans.ttf
cp /f.conf /etc/fonts/fonts.conf
cp /gs /usr/share/glib-2.0/schemas/gschemas.compiled
cp /caja.desktop /usr/share/applications/caja.desktop
cp /ui1 /usr/share/caja/ui/caja-spatial-window-ui.xml
cp /ui2 /usr/share/caja/ui/caja-directory-view-ui.xml
cp /ui3 /usr/share/caja/ui/caja-shell-ui.xml
cp /ui4 /usr/share/caja/ui/caja-list-view-ui.xml
cp /ui5 /usr/share/caja/ui/caja-icon-view-ui.xml
cp /ui6 /usr/share/caja/ui/caja-desktop-icon-view-ui.xml
cp /ui7 /usr/share/caja/ui/caja-navigation-window-ui.xml
cp /css1 /usr/share/caja/caja.css
cp /css2 /usr/share/caja/caja-desktop.css
cp /css3 /usr/share/caja/a11y-caja-desktop-base.css
cp /ico1 /usr/share/icons/hicolor/48x48/apps/folder.png
cp /ico2 /usr/share/icons/hicolor/48x48/apps/text-x-generic.png
cp /ico3 /usr/share/icons/hicolor/48x48/apps/test-caja-icon.png
cat > /tmp/Desktop/readme.txt <<'TXT'
ReUnix MATE desktop icon test file.
TXT
cat > /tmp/Desktop/Editor.desktop <<'DESK'
[Desktop Entry]
Type=Application
Name=Editor
Exec=/bin/true
Icon=test-caja-icon
Terminal=false
DESK
chmod 755 /X /cb /dd
ulimit -d unlimited
ulimit -v 262144
ps -ef > /tmp/ps.out
while read uid pid ppid c stime tty time cmd; do
    case "$cmd" in
    /usr/X/bin/X*|/usr/X/bin/xdm*) kill -9 $pid ;;
    esac
done < /tmp/ps.out
sleep 1
/cb /usr/bin/caja cajaparts || echo CATBIG_CAJA_FAIL
chmod +x /usr/bin/caja
cp /dd /usr/bin/dbus-daemon
chmod +x /usr/bin/dbus-daemon
mkdir -p /tmp/.config/caja /tmp/.config/mate /tmp/.local/share /tmp/.cache
touch /tmp/reunix-dbg.log
chmod 755 /tmp/.config /tmp/.config/caja
cat > /tmp/.config/user-dirs.dirs <<'XDGEOF'
XDG_DESKTOP_DIR="$HOME/Desktop"
XDG_TEMPLATES_DIR="$HOME/Templates"
XDGEOF
DISPLAY=:0; export DISPLAY
XDG_DATA_DIRS=/usr/share; export XDG_DATA_DIRS
XDG_CONFIG_DIRS=/etc/xdg; export XDG_CONFIG_DIRS
GSETTINGS_SCHEMA_DIR=/usr/share/glib-2.0/schemas; export GSETTINGS_SCHEMA_DIR
GSETTINGS_BACKEND=memory; export GSETTINGS_BACKEND
HOME=/tmp; export HOME
XDG_CURRENT_DESKTOP=MATE; export XDG_CURRENT_DESKTOP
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
/X > /tmp/xorg.log 2>&1 &
xorg_pid=$!
sleep 3
if kill -0 $xorg_pid 2>/dev/null; then echo REUNIX_XORG_ALIVE; else echo REUNIX_XORG_DIED; fi
/usr/bin/dbus-daemon --config-file=/tmp/session.conf --nofork > /tmp/dbus.log 2>&1 &
dbus_pid=$!
sleep 1
DBUS_SESSION_BUS_ADDRESS=invalid
export DBUS_SESSION_BUS_ADDRESS
REUNIX_CAJA_NO_FDBUS=1; export REUNIX_CAJA_NO_FDBUS
REUNIX_CAJA_NO_VOLUME_MONITOR=1; export REUNIX_CAJA_NO_VOLUME_MONITOR
REUNIX_CAJA_NO_DESKTOP_LINK_MONITOR=1; export REUNIX_CAJA_NO_DESKTOP_LINK_MONITOR
REUNIX_CAJA_NO_XDG_WATCH=1; export REUNIX_CAJA_NO_XDG_WATCH
/usr/bin/caja --force-desktop > /tmp/caja-desktop.log 2>&1 &
caja_pid=$!
sleep 25
sed 's/^/REUNIX_DBG1: /' /tmp/reunix-dbg.log 2>/dev/null
if kill -0 $caja_pid 2>/dev/null; then echo REUNIX_CAJA_ALIVE; else echo REUNIX_CAJA_DIED; fi
ps -ef | sed 's/^/REUNIX_PS: /'
echo CAPTURE_CAJA_DESKTOP
sleep 3
kill -9 $caja_pid 2>/dev/null || true
sleep 2
/usr/bin/caja --no-desktop --browser --geometry=560x380 /tmp/Desktop/Projects > /tmp/caja-folder.log 2>&1 &
folder_pid=$!
sleep 15
sed 's/^/REUNIX_DBG2: /' /tmp/reunix-dbg.log 2>/dev/null
if kill -0 $folder_pid 2>/dev/null; then echo REUNIX_CAJA_ALIVE_AFTER_FOLDER; else echo REUNIX_CAJA_DIED_AFTER_FOLDER; fi
echo CAPTURE_CAJA_FOLDER
sleep 3
echo REUNIX_CAJA_LOG_BEGIN
sed 's/^/REUNIX_XORG_LOG: /' /tmp/xorg.log
sed 's/^/REUNIX_CAJA_DESKTOP_LOG: /' /tmp/caja-desktop.log
sed 's/^/REUNIX_CAJA_FOLDER_LOG: /' /tmp/caja-folder.log
sed 's/^/REUNIX_DBUS_LOG: /' /tmp/dbus.log
sed 's/^/REUNIX_DBG: /' /tmp/reunix-dbg.log 2>/dev/null
echo REUNIX_CAJA_LOG_END
echo W3_S4_RC=0
RUNEOF
# Reassemble the split caja parts with catbig inside the guest.
partlist=""
n=1
for part in "$PARTS"/caja.part*; do
    cp "$part" "$TFTP/c$n"
    partlist="$partlist /c$n"
    n=$((n + 1))
done
sed -i.bak -e "s|cajaparts|$partlist|" "$PARTS/run-caja.sh"
rm -f "$PARTS/run-caja.sh.bak"

export REUNIX_LOGIN_TIMEOUT="${REUNIX_LOGIN_TIMEOUT:-400}"
# Rebuild the argument vector cleanly with the caja parts included.
set -- --upload "$OUT/Xorg=X" --upload "$OUT/catbig=cb" \
       --upload "$OUT/dbus-daemon=dd" --upload "$OUT/gschemas.compiled=gs" \
       --upload "$FONTS/fonts.conf=f.conf" --upload "$FONTS/DejaVuSans.ttf=f.ttf" \
       --upload "$PARTS/run-caja.sh=rc.sh" \
       --upload "$PREFIX/usr/share/applications/caja.desktop=caja.desktop" \
       --upload "$PREFIX/usr/share/caja/ui/caja-spatial-window-ui.xml=ui1" \
       --upload "$PREFIX/usr/share/caja/ui/caja-directory-view-ui.xml=ui2" \
       --upload "$PREFIX/usr/share/caja/ui/caja-shell-ui.xml=ui3" \
       --upload "$PREFIX/usr/share/caja/ui/caja-list-view-ui.xml=ui4" \
       --upload "$PREFIX/usr/share/caja/ui/caja-icon-view-ui.xml=ui5" \
       --upload "$PREFIX/usr/share/caja/ui/caja-desktop-icon-view-ui.xml=ui6" \
       --upload "$PREFIX/usr/share/caja/ui/caja-navigation-window-ui.xml=ui7" \
       --upload "$PREFIX/usr/share/caja/caja.css=css1" \
       --upload "$PREFIX/usr/share/caja/caja-desktop.css=css2" \
       --upload "$PREFIX/usr/share/caja/a11y-caja-desktop-base.css=css3" \
       --upload "$icon_dir/folder.png=ico1" \
       --upload "$icon_dir/text-x-generic.png=ico2" \
       --upload "$icon_dir/test-caja-icon.png=ico3" \
       --screendump-on "CAPTURE_CAJA_DESKTOP=$SHOT" \
       --screendump-on "CAPTURE_CAJA_FOLDER=$SHOT_FOLDER"
i=1
for part in "$PARTS"/caja.part*; do
    set -- "$@" --upload "$part=c$i"
    i=$((i + 1))
done

if python3 "$ROOT/tests/sysv/w3-s4-probe.py" --tftp "$TFTP" --work "$WORK/guest" \
        --mon-port "$MON_PORT" --telnet-port "$TELNET_PORT" --ram "$RAM" \
        "$@" --command "sh /rc.sh" --expect W3_S4_RC=0 > "$log" 2>&1; then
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

check_marker 'REUNIX_CAJA_ALIVE' REUNIX_CAJA_ALIVE
check_marker 'SCREENDUMP .*caja-desktop.png' SCREENDUMP-caja-desktop
check_marker 'REUNIX_CAJA_ALIVE_AFTER_FOLDER' REUNIX_CAJA_ALIVE_AFTER_FOLDER
check_marker 'SCREENDUMP .*caja-folder.png' SCREENDUMP-caja-folder
check_marker 'W3_S4_RC=0' W3_S4_RC=0

if [ ! -s "$SHOT" ]; then
    echo "FAIL screenshot missing: $SHOT" >&2
    RC=1
fi
if [ ! -s "$SHOT_FOLDER" ]; then
    echo "FAIL screenshot missing: $SHOT_FOLDER" >&2
    RC=1
fi
if [ "$RC" != 0 ]; then
    tail -80 "$log" >&2
fi
exit "$RC"
