#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Run a real upstream MATE session (mate-session-manager 1.28.2 +
# mate-panel 1.28.8 + marco 1.28.2, static 32-bit builds) over the ReUnix X11
# server in a private UnixWare 1.0 guest, and capture the screen.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="$ROOT/build-x86/svr4"
FONTS="$ROOT/tools/sysv/fonts"
if [ -f "$OUT/theme.xml" ]; then
    THEME="$OUT/theme.xml"
else
    THEME="$ROOT/tests/kernel/theme-1.xml"
fi
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-mate-session}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-mate-session}"
PARTS="$WORK/parts"
SHOT="$ROOT/docs/screenshots/mate-session.png"
DESKTOP_SHOT="$ROOT/docs/screenshots/mate-desktop.png"
RAM="${REUNIX_SVR4_RAM:-512}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4771}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26711}"
log="$WORK/mate-session.log"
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

MENTA_DIR="$OUT/appearance/usr/share/themes/Menta/metacity-1"
if [ ! -f "$MENTA_DIR/metacity-theme-3.xml" ] || [ ! -f "$MENTA_DIR/close_focused_normal.png" ]; then
    echo "staging Menta GTK + metacity appearance assets"
    sh "$ROOT/tools/sysv/mate/build-appearance.sh" assets >&2
fi
for f in "$MENTA_DIR/metacity-theme-3.xml" "$MENTA_DIR/close_focused_normal.png" \
         "$MENTA_DIR/minimize_focused_normal.png"; do
    if [ ! -f "$f" ]; then
        echo "FAIL Menta theme asset missing: $f" >&2
        exit 1
    fi
done
COPYFILE_DISABLE=1 tar --format=ustar --no-xattrs -cf "$PARTS/menta-theme.tar" \
    -C "$OUT/appearance/usr/share/themes/Menta" metacity-1

# Menta / mate-backgrounds Flow.png as an 800x600 raw RGB wallpaper for
# reunix-wallpaper, plus the 48x48 Mate icon theme for the desktop icons.
APPEAR="$OUT/appearance"
if [ ! -f "$APPEAR/usr/share/backgrounds/reunix/Flow.png" ]; then
    sh "$ROOT/tools/sysv/mate/build-appearance.sh" assets >&2
fi
FLOW="$APPEAR/usr/share/backgrounds/reunix/Flow.png"
[ -f "$FLOW" ] || { echo "FAIL wallpaper asset missing: $FLOW" >&2; exit 1; }
if [ ! -f "$OUT/reunix-wallpaper" ]; then
    echo "building reunix-wallpaper"
    REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$ROOT/build-x86/sysroot-s4" \
        "$ROOT/tools/w3/i386-reunix-cc" -w -std=c11 -O2 \
        "$ROOT/tools/sysv/mate/reunix-wallpaper.c" \
        -o "$OUT/reunix-wallpaper" -lX11 >&2
fi
if command -v magick >/dev/null 2>&1; then
    magick "$FLOW" -resize 800x600! -depth 8 "rgb:$PARTS/wall.rgb"
else
    convert "$FLOW" -resize 800x600! -depth 8 "rgb:$PARTS/wall.rgb"
fi
MATE_ICONS="$APPEAR/usr/share/icons/mate"
[ -d "$MATE_ICONS/48x48" ] || { echo "FAIL mate icon theme missing: $MATE_ICONS" >&2; exit 1; }
icons_root="$PARTS/iconsroot"
mkdir -p "$icons_root/Mate"
cp -R "$MATE_ICONS/48x48" "$icons_root/Mate/48x48"
cat > "$icons_root/Mate/index.theme" <<'IDXEOF'
[Icon Theme]
Name=Mate
Comment=MATE icon theme 48x48 (ReUnix desktop test)
Inherits=hicolor
Directories=48x48/actions,48x48/animations,48x48/apps,48x48/categories,48x48/devices,48x48/emblems,48x48/emotes,48x48/mimetypes,48x48/places,48x48/status

[48x48/actions]
Size=48
Type=Fixed
Context=Actions

[48x48/animations]
Size=48
Type=Fixed
Context=Animations

[48x48/apps]
Size=48
Type=Fixed
Context=Applications

[48x48/categories]
Size=48
Type=Fixed
Context=Categories

[48x48/devices]
Size=48
Type=Fixed
Context=Devices

[48x48/emblems]
Size=48
Type=Fixed
Context=Emblems

[48x48/emotes]
Size=48
Type=Fixed
Context=Emotes

[48x48/mimetypes]
Size=48
Type=Fixed
Context=MimeTypes

[48x48/places]
Size=48
Type=Fixed
Context=Places

[48x48/status]
Size=48
Type=Fixed
Context=Status
IDXEOF
(cd "$icons_root" && COPYFILE_DISABLE=1 tar --format ustar --uid 0 --gid 0 \
    -czf "$PARTS/mate-icons.tar.gz" Mate)

for f in "$PREFIX/usr/share/mate-panel/applets"/*.mate-panel-applet; do
    if [ ! -f "$f" ]; then
        echo "FAIL mate-panel applet metadata missing in $PREFIX/usr/share/mate-panel/applets (run tools/sysv/mate/build-mate.sh mate-panel)" >&2
        exit 1
    fi
done
cat > "$PARTS/default.layout" <<'LAYOUTEOF'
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

cat > "$PARTS/run-mate-session.sh" <<'RUNEOF'
mkdir -p /usr/bin /usr/libexec /usr/share/fonts/reunix /etc/fonts /tmp/fonts-cache /tmp/Desktop/Project \
         /usr/share/glib-2.0/schemas /usr/share/themes/Menta/metacity-1 \
         /usr/share/themes/Simple/metacity-1 /usr/share/applications \
         /usr/share/caja/ui /usr/share/icons/hicolor/48x48/apps \
         /usr/share/icons/hicolor/48x48/status \
         /etc/xdg/autostart /usr/share/mate/autostart /tmp/.config/autostart /tmp \
         /usr/share/backgrounds/reunix /tmp/.config/gtk-3.0 /usr/share/icons /tmp/.config/glib-2.0/settings \
         /usr/share/mate-panel/applets /usr/share/mate-panel/layouts
cp /panel.layout /usr/share/mate-panel/layouts/default.layout
for f in /ap[0-9]*; do [ -f "$f" ] && cp "$f" /usr/share/mate-panel/applets/; done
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
mkdir -p /usr/share/themes/Menta
cd /usr/share/themes/Menta
tar xf /tm.tar
cd /
if [ -f /usr/share/themes/Menta/metacity-1/metacity-theme-3.xml ] && \
   [ -f /usr/share/themes/Menta/metacity-1/close_focused_normal.png ]; then
    echo REUNIX_MENTA_THEME_OK
else
    echo REUNIX_MENTA_THEME_MISSING
fi
cp /t /usr/share/themes/Simple/metacity-1/metacity-theme-1.xml
cp /wallpaper /usr/bin/reunix-wallpaper
chmod 755 /usr/bin/reunix-wallpaper
cp /wall.rgb /usr/share/backgrounds/reunix/wall.rgb
cp /flow.png /usr/share/backgrounds/reunix/Flow.png
( cd /usr/share/icons && /usr/bin/gzip -dc /icons.tar.gz | tar xf - 2>/dev/null ) || echo REUNIX_MATE_DESKTOP_ICONS_EXTRACT_FAIL
if [ -f /usr/share/icons/Mate/48x48/apps/system-file-manager.png ] && \
   [ -f /usr/share/icons/Mate/48x48/devices/drive-harddisk.png ] && \
   [ -f /usr/share/icons/Mate/48x48/mimetypes/text-x-generic.png ]; then
    echo REUNIX_MATE_DESKTOP_ICON_THEME_OK
else
    echo REUNIX_MATE_DESKTOP_ICON_THEME_MISSING
fi
cat > /tmp/.config/gtk-3.0/settings.ini <<'GTKEOF'
[Settings]
gtk-icon-theme-name=Mate
gtk-font-name=DejaVu Sans 10
gtk-enable-animations=0
GTKEOF
cp /appearance.keyfile /tmp/.config/glib-2.0/settings/keyfile
cat > /tmp/.config/user-dirs.dirs <<'XDGEOF'
XDG_DESKTOP_DIR="$HOME/Desktop"
XDGEOF
for f in /U*.desktop; do [ -f "$f" ] && cp "$f" /tmp/Desktop/; done
chmod 755 /tmp/Desktop/*.desktop 2>/dev/null || true
echo "ReUnix desktop file" > /tmp/Desktop/Desktop-Notes.txt
echo "ReUnix desktop folder file" > /tmp/Desktop/Project/README.txt
n_launch=`ls /tmp/Desktop/*.desktop 2>/dev/null | wc -l`
if [ "$n_launch" -ge 6 ] && [ -f /tmp/Desktop/Desktop-Notes.txt ] && \
   [ -f /tmp/Desktop/Project/README.txt ]; then
    echo "REUNIX_MATE_DESKTOP_ICONS_STAGED launchers=$n_launch"
else
    echo "REUNIX_MATE_DESKTOP_ICONS_MISSING launchers=$n_launch"
fi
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
GSETTINGS_BACKEND=keyfile; export GSETTINGS_BACKEND
exec /usr/bin/caja --force-desktop --no-default-window > /tmp/caja.log 2>&1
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
stop_stock_x() {
    ps -ef > /tmp/ps.out 2>/dev/null || ps -e > /tmp/ps.out
    while read uid pid ppid c stime tty time cmd; do
        case "$cmd" in
        /usr/X/bin/*|*xdm*|X|xdm|Xorg|dtwm) kill -9 "$pid" 2>/dev/null ;;
        esac
    done < /tmp/ps.out
}
stop_stock_x
sleep 1
stop_stock_x
if [ -f /usr/X/bin/xdm ]; then mv /usr/X/bin/xdm /usr/X/bin/xdm.reunix-off; fi
if [ -f /usr/X/bin/X ]; then mv /usr/X/bin/X /usr/X/bin/X.reunix-off; fi
stop_stock_x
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
DISPLAY=:0; export DISPLAY
XDG_DATA_DIRS=/usr/share; export XDG_DATA_DIRS
XDG_CONFIG_DIRS=/etc/xdg; export XDG_CONFIG_DIRS
GSETTINGS_SCHEMA_DIR=/usr/share/glib-2.0/schemas; export GSETTINGS_SCHEMA_DIR
GSETTINGS_BACKEND=memory; export GSETTINGS_BACKEND
HOME=/tmp; export HOME
XDG_CURRENT_DESKTOP=MATE; export XDG_CURRENT_DESKTOP
# Keep the default MATE image session resolution (1920x1080); the probe reads the screen size.
unset REUNIX_VBE_MODE 2>/dev/null || true
/X > /tmp/xorg.log 2>&1 &
xorg_pid=$!
( n=0
  while [ $n -lt 45 ]; do
      sleep 2
      stop_stock_x
      n=`expr $n + 1`
  done ) </dev/null >/dev/null 2>&1 &
n=0
while [ $n -lt 30 ]; do
    grep REUNIX_XORG_READY /tmp/xorg.log >/dev/null 2>&1 && break
    sleep 1
    n=`expr $n + 1`
done
sleep 5
echo REUNIX_DISPLAY_PRE=$DISPLAY
/usr/bin/reunix-wallpaper --hold 600 > /tmp/wallpaper.log 2>&1 &
wallpid=$!
sleep 1
if kill -0 $wallpid 2>/dev/null; then
    echo REUNIX_MATE_DESKTOP_WALLPAPER_OK
else
    echo REUNIX_MATE_DESKTOP_WALLPAPER_FAIL
    sed 's/^/REUNIX_WALLPAPER_LOG: /' /tmp/wallpaper.log | sed -n '1,5p'
fi
rm -f /tmp/reunix-bus
/usr/bin/dbus-daemon --config-file=/tmp/session.conf --nofork > /tmp/dbus.log 2>&1 &
dbus_pid=$!
sleep 2
if ! kill -0 $dbus_pid 2>/dev/null; then
    rm -f /tmp/reunix-bus
    /usr/bin/dbus-daemon --config-file=/tmp/session.conf --nofork > /tmp/dbus.log 2>&1 &
    dbus_pid=$!
    sleep 2
fi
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
sleep 45
if ps -e > /tmp/ps40.out 2>&1 && grep 'caja' /tmp/ps40.out >/dev/null 2>&1; then
    echo REUNIX_MATE_DESKTOP_CAJA_ALIVE_40S
else
    echo REUNIX_MATE_DESKTOP_CAJA_DEAD_40S
    sed 's/^/REUNIX_CAJA40_LOG: /' /tmp/caja.log | tail -12
fi
echo REUNIX_MATE_SESSION_STARTED
if kill -0 $sess_pid 2>/dev/null; then echo REUNIX_MATE_SESSION_ALIVE; else echo REUNIX_MATE_SESSION_DIED; fi
if kill -0 $sess_pid 2>/dev/null; then echo REUNIX_MATE_SESSION_ALIVE_60S; fi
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
sleep 2
echo CAPTURE_PANEL_BEFORE
sleep 4
sleep 15
echo CAPTURE_MATE_DESKTOP
sleep 3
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
echo REUNIX_MARCO_PROBE_BEGIN
/usr/bin/marco-wm-probe
echo REUNIX_MARCO_PROBE_END
sed 's/^/REUNIX_GTK3APP_LOG: /' /tmp/gtk3app.log
ps -ef > /tmp/ps3.out
if grep 'marco' /tmp/ps3.out >/dev/null 2>&1; then echo REUNIX_MARCO_ALIVE_AFTER_PROBE; else echo REUNIX_MARCO_DIED; cat /tmp/marco.log; fi
if kill -0 $sess_pid 2>/dev/null; then echo REUNIX_MATE_SESSION_ALIVE_AFTER_PROBE; else echo REUNIX_MATE_SESSION_DIED; fi
echo CAPTURE_MATE_SCREEN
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
       --upload "$PARTS/menta-theme.tar=tm.tar" \
       --monitor-on "MARCO_PROBE_ALT_START=qmp:down alt tab" \
       --monitor-on "MARCO_PROBE_STEP switchnow=qmp:up tab alt" \
       --screendump-on "CAPTURE_PANEL_BEFORE=$ROOT/docs/screenshots/mate-panel-before.png" \
       --screendump-on "MARCO_PROBE_STEP decorated=$ROOT/docs/screenshots/marco-menta.png" \
       --screendump-on "MARCO_PROBE_STEP maximized=$ROOT/docs/screenshots/marco-maximized.png" \
       --screendump-on "MARCO_PROBE_STEP switcher=$ROOT/docs/screenshots/marco-alt-tab.png" \
       --upload "$OUT/reunix-wallpaper=wallpaper" \
       --upload "$PARTS/wall.rgb=wall.rgb" \
       --upload "$FLOW=flow.png" \
       --upload "$PARTS/mate-icons.tar.gz=icons.tar.gz" \
       --upload "$ROOT/tools/sysv/mate/keyfile/00-reunix-mate-appearance.keyfile=appearance.keyfile" \
       --upload "$PARTS/default.layout=panel.layout" \
       --screendump-on "CAPTURE_MATE_DESKTOP=$DESKTOP_SHOT" \
       --screendump-on "CAPTURE_MATE_SCREEN=$SHOT"
api=1
for f in "$PREFIX/usr/share/mate-panel/applets"/*.mate-panel-applet; do
    set -- "$@" --upload "$f=ap$api"
    api=$((api + 1))
done
ui=1
for f in "$ROOT/tools/sysv/mate/apps/desktop/"U*.desktop; do
    set -- "$@" --upload "$f=$(basename "$f")"
    ui=$((ui + 1))
done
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
check_marker 'REUNIX_MENTA_THEME_OK' REUNIX_MENTA_THEME_OK
check_marker 'REUNIX_MATE_SESSION_STARTED' REUNIX_MATE_SESSION_STARTED
check_marker 'REUNIX_MATE_SESSION_ALIVE' REUNIX_MATE_SESSION_ALIVE
check_marker 'REUNIX_MATE_SESSION_ALIVE_60S' REUNIX_MATE_SESSION_ALIVE_60S
check_marker 'REUNIX_AUTOSTART_OK_MARCO' REUNIX_AUTOSTART_OK_MARCO
check_marker 'REUNIX_AUTOSTART_OK_PANEL' REUNIX_AUTOSTART_OK_PANEL
check_marker 'REUNIX_AUTOSTART_OK_CAJA' REUNIX_AUTOSTART_OK_CAJA
check_marker 'REUNIX_AUTOSTART_OK_MSD' REUNIX_AUTOSTART_OK_MSD
check_marker 'REUNIX_MATE_DESKTOP_ICON_THEME_OK' REUNIX_MATE_DESKTOP_ICON_THEME_OK
check_marker 'REUNIX_MATE_DESKTOP_ICONS_STAGED' REUNIX_MATE_DESKTOP_ICONS_STAGED
check_marker 'REUNIX_MATE_DESKTOP_WALLPAPER_OK' REUNIX_MATE_DESKTOP_WALLPAPER_OK
check_marker 'REUNIX_MATE_DESKTOP_CAJA_ALIVE_40S' REUNIX_MATE_DESKTOP_CAJA_ALIVE_40S
check_marker 'SCREENDUMP .*mate-desktop.png' SCREENDUMP-mate-desktop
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
check_marker 'MARCO_PROBE_PASS TITLEBAR_DECORATION' PROBE_TITLEBAR_DECORATION
check_marker 'MARCO_PROBE_PASS TITLEBAR_MENTA_GRADIENT' PROBE_TITLEBAR_MENTA_GRADIENT
check_marker 'MARCO_PROBE_PASS TITLEBAR_BUTTONS' PROBE_TITLEBAR_BUTTONS
check_marker 'MARCO_PROBE_PASS MAXIMIZE' PROBE_MAXIMIZE
check_marker 'MARCO_PROBE_PASS RESTORE_MAX' PROBE_RESTORE_MAX
check_marker 'MARCO_PROBE_PASS SECOND_WINDOW_FOCUS' PROBE_SECOND_WINDOW_FOCUS
check_marker 'MARCO_PROBE_PASS CLIENT_LIST' PROBE_CLIENT_LIST
check_marker 'MARCO_PROBE_PASS KEY_DELIVERY' PROBE_KEY_DELIVERY
check_marker 'MARCO_PROBE_PASS ALT_TAB_SWITCHER' PROBE_ALT_TAB_SWITCHER
check_marker 'MARCO_PROBE_PASS ALT_TAB_SWITCH' PROBE_ALT_TAB_SWITCH
check_marker 'MARCO_PROBE_PASS CLOSE' PROBE_CLOSE
check_marker 'MARCO_PROBE_OK' MARCO_PROBE_OK
check_marker 'SCREENDUMP .*mate-session.png' SCREENDUMP-mate-session
check_marker 'W3_S4_RC=0' W3_S4_RC=0
if grep -q 'REUNIX_PROCESS_MISSING:' "$log"; then
    echo "FAIL missing live processes:$(grep -m1 'REUNIX_PROCESS_MISSING:' "$log" | sed 's/.*REUNIX_PROCESS_MISSING://')" >&2
    RC=1
fi

rm -f "${SHOT%.png}.ppm"
if [ ! -s "$SHOT" ]; then
    echo "FAIL screenshot missing: $SHOT" >&2
    RC=1
fi

PANEL_BEFORE="$ROOT/docs/screenshots/mate-panel-before.png"
if [ -s "$PANEL_BEFORE" ] && [ -s "$SHOT" ]; then
    if python3 - "$PANEL_BEFORE" "$SHOT" <<'PANELPY'
import struct
import sys
import zlib


def read_png_rgb(path):
    data = open(path, 'rb').read()
    if not data.startswith(b'\x89PNG\r\n\x1a\n'):
        return None
    pos = 8
    idat = b''
    w = h = 0
    while pos + 8 <= len(data):
        ln, tag = struct.unpack('>I4s', data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if tag == b'IHDR':
            w, h = struct.unpack('>II', body[:8])
            if body[8] != 8 or body[9] != 2:
                return None
        elif tag == b'IDAT':
            idat += body
        elif tag == b'IEND':
            break
    raw = zlib.decompress(idat)
    stride = w * 3
    rows = []
    prev = bytearray(stride)
    p = 0
    for _ in range(h):
        ft = raw[p]
        p += 1
        row = bytearray(raw[p:p + stride])
        p += stride
        if ft == 1:
            for i in range(3, stride):
                row[i] = (row[i] + row[i - 3]) & 0xff
        elif ft == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xff
        elif ft == 3:
            for i in range(stride):
                a = row[i - 3] if i >= 3 else 0
                row[i] = (row[i] + ((a + prev[i]) >> 1)) & 0xff
        elif ft == 4:
            for i in range(stride):
                a = row[i - 3] if i >= 3 else 0
                b = prev[i]
                c = prev[i - 3] if i >= 3 else 0
                pa = abs(b - c)
                pb = abs(a - c)
                pc = abs(a + b - 2 * c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (row[i] + pr) & 0xff
        rows.append(row)
        prev = row
    return w, h, rows


a = read_png_rgb(sys.argv[1])
b = read_png_rgb(sys.argv[2])
if a is None or b is None or a[0] != b[0] or a[1] != b[1]:
    sys.exit(1)
w, h = a[0], a[1]
changed = 0
for y in range(max(0, h - 36), h):
    ra, rb = a[2][y], b[2][y]
    for x in range(130, w - 130):
        o = x * 3
        if abs(ra[o] - rb[o]) + abs(ra[o + 1] - rb[o + 1]) + \
                abs(ra[o + 2] - rb[o + 2]) > 30:
            changed += 1
print("PANEL_WINDOW_LIST_DIFF %d" % changed)
sys.exit(0 if changed >= 200 else 1)
PANELPY
    then
        echo "PASS PANEL-window-list"
    else
        echo "FAIL PANEL-window-list: panel task area did not change when a window opened" >&2
        RC=1
    fi
else
    echo "FAIL PANEL-window-list: before/final screenshots missing" >&2
    RC=1
fi

if [ "$RC" != 0 ]; then
    tail -60 "$log" >&2
fi
exit "$RC"
