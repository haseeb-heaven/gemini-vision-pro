#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Run upstream caja 1.28.1 in desktop mode over the ReUnix X11 server in a
# private UnixWare 1.0 (AT&T SVR4.2) guest: paint the Menta / mate-backgrounds
# Flow.png wallpaper on the root window, render the U application launchers
# and ~/Desktop files with the Mate 48x48 icon theme, and capture the desktop.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="${REUNIX_SVR4_OUT:-$ROOT/build-x86/svr4}"
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-mate-desktop}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-mate-desktop}"
PARTS="$WORK/parts"
FONTS="$ROOT/tools/sysv/fonts"
SHOT="$ROOT/docs/screenshots/mate-desktop.png"
if [ -f "$OUT/theme.xml" ]; then
    THEME="$OUT/theme.xml"
else
    THEME="$ROOT/tests/kernel/theme-1.xml"
fi
RAM="${REUNIX_SVR4_RAM:-320}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4776}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26716}"
log="$WORK/mate-desktop.log"
RC=0
PREFIX="${REUNIX_W3_PREFIX:-$ROOT/build-x86/mate-s4}"

if [ ! -f "$OUT/Xorg" ] || [ ! -f "$OUT/catbig" ]; then
    sh "$ROOT/tools/w3/build-svr4-x11.sh" >&2
fi
if [ ! -f "$OUT/dbus-daemon" ]; then
    sh "$ROOT/tools/sysv/mate/build-mate.sh" session >&2
fi
if [ ! -f "$OUT/caja" ]; then
    sh "$ROOT/tools/sysv/mate/build-caja.sh" >&2
fi
if [ ! -f "$OUT/appearance/usr/share/backgrounds/reunix/Flow.png" ]; then
    sh "$ROOT/tools/sysv/mate/build-appearance.sh" assets >&2
fi
if [ ! -f "$OUT/reunix-wallpaper" ]; then
    REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$ROOT/build-x86/sysroot-s4" \
        "$ROOT/tools/w3/i386-reunix-cc" -w -std=c11 -O2 \
        "$ROOT/tools/sysv/mate/reunix-wallpaper.c" \
        -o "$OUT/reunix-wallpaper" -lX11 >&2
fi
for f in Xorg dbus-daemon caja marco gschemas.compiled reunix-wallpaper; do
    [ -f "$OUT/$f" ] || { echo "FAIL $f: $OUT/$f not built" >&2; exit 1; }
done
for f in DejaVuSans.ttf fonts.conf; do
    [ -f "$FONTS/$f" ] || { echo "FAIL font: $FONTS/$f missing" >&2; exit 1; }
done

mkdir -p "$WORK" "$TFTP" "$ROOT/docs/screenshots"
rm -rf "$PARTS"
mkdir -p "$PARTS"

# 800x600 raw RGB wallpaper from the Menta / mate-backgrounds Flow.png asset.
FLOW="$OUT/appearance/usr/share/backgrounds/reunix/Flow.png"
if command -v magick >/dev/null 2>&1; then
    magick "$FLOW" -resize 800x600! -depth 8 "rgb:$PARTS/wall.rgb"
else
    convert "$FLOW" -resize 800x600! -depth 8 "rgb:$PARTS/wall.rgb"
fi

# Mate 48x48 icon theme that renders the desktop icons at their intended size.
MATE_ICONS="$OUT/appearance/usr/share/icons/mate"
[ -d "$MATE_ICONS/48x48" ] || { echo "FAIL mate icon theme missing" >&2; exit 1; }
mkdir -p "$PARTS/icons/Mate"
cp -R "$MATE_ICONS/48x48" "$PARTS/icons/Mate/48x48"
cat > "$PARTS/icons/Mate/index.theme" <<'IDXEOF'
[Icon Theme]
Name=Mate
Comment=MATE icon theme 48x48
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
(cd "$PARTS/icons" && COPYFILE_DISABLE=1 tar --format ustar --uid 0 --gid 0 \
    -cf "$PARTS/mate-icons.tar" Mate)

# caja data (UI templates, CSS) staged by build-caja.sh.
(cd "$PREFIX/usr/share" && COPYFILE_DISABLE=1 tar --format ustar --uid 0 --gid 0 \
    -cf "$PARTS/caja-share.tar" caja)

# TFTP uploads are capped at 8 MiB; split caja and reassemble it in the guest.
(cd "$PARTS" && split -b 6000000 "$OUT/caja" caja.part)
(cd "$PARTS" && split -b 6000000 "$OUT/marco" marco.part)

cat > "$PARTS/run-mate-desktop.sh" <<'RUNEOF'
mkdir -p /usr/bin /usr/share/backgrounds/reunix /usr/share/icons \
         /tmp/Desktop/Project /tmp/.config/gtk-3.0 /tmp/.config/glib-2.0/settings \
         /usr/share/glib-2.0/schemas \
         /etc/fonts /usr/share/fonts/reunix /usr/share/caja \
         /usr/share/themes/Menta/metacity-1 /usr/share/themes/Simple/metacity-1
cp /wp /usr/bin/reunix-wallpaper; chmod 755 /usr/bin/reunix-wallpaper
cp /wall.rgb /usr/share/backgrounds/reunix/wall.rgb
cp /dbus /usr/bin/dbus-daemon; chmod 755 /usr/bin/dbus-daemon
ulimit -f 65536
rm -f /usr/bin/caja
cat /c0 /c1 /c2 > /usr/bin/caja || echo REUNIX_MATE_DESKTOP_CAJA_PART_FAIL
chmod 755 /usr/bin/caja
cat /m0 /m1 > /usr/bin/marco || echo REUNIX_MATE_DESKTOP_MARCO_PART_FAIL
chmod 755 /usr/bin/marco
cp /gs /usr/share/glib-2.0/schemas/gschemas.compiled
cp /f.ttf /usr/share/fonts/reunix/DejaVuSans.ttf
cp /f.conf /etc/fonts/fonts.conf
cp /t /usr/share/themes/Menta/metacity-1/metacity-theme-1.xml
cp /t /usr/share/themes/Simple/metacity-1/metacity-theme-1.xml
( cd /usr/share && tar xf /caja-share.tar ) || echo REUNIX_MATE_DESKTOP_CAJA_DATA_FAIL
( cd /usr/share/icons && tar xf /icons.tar ) || echo REUNIX_MATE_DESKTOP_ICONS_EXTRACT_FAIL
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
ulimit -v 700000
ulimit -n 256
DISPLAY=:0; export DISPLAY
HOME=/tmp; export HOME
XDG_DATA_DIRS=/usr/share; export XDG_DATA_DIRS
XDG_CONFIG_DIRS=/etc/xdg; export XDG_CONFIG_DIRS
XDG_CURRENT_DESKTOP=MATE; export XDG_CURRENT_DESKTOP
GSETTINGS_SCHEMA_DIR=/usr/share/glib-2.0/schemas; export GSETTINGS_SCHEMA_DIR
GSETTINGS_BACKEND=memory; export GSETTINGS_BACKEND
GDK_BACKEND=x11; export GDK_BACKEND
LANG=C; export LANG
chmod 755 /X /rm.sh 2>/dev/null || true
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
/X > /tmp/xorg.log 2>&1 &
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
/usr/bin/marco --replace > /tmp/marco.log 2>&1 &
sleep 2
sed 's/^/REUNIX_MARCO_LOG: /' /tmp/marco.log | sed -n '1,10p'
ps -ef | grep marco | sed 's/^/REUNIX_MARCO_PS: /'
/usr/bin/reunix-wallpaper --hold 600 > /tmp/wallpaper.log 2>&1 &
wallpid=$!
sleep 1
if kill -0 $wallpid 2>/dev/null; then
    echo REUNIX_MATE_DESKTOP_WALLPAPER_OK
else
    echo REUNIX_MATE_DESKTOP_WALLPAPER_FAIL
    sed 's/^/REUNIX_WALLPAPER_LOG: /' /tmp/wallpaper.log | sed -n '1,5p'
fi
sleep 2
echo CAPTURE_MATE_WALLPAPER
sleep 2
/usr/bin/dbus-daemon --config-file=/tmp/session.conf --nofork > /tmp/dbus.log 2>&1 &
sleep 1
DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/reunix-bus; export DBUS_SESSION_BUS_ADDRESS
REUNIX_CAJA_NO_FDBUS=1
REUNIX_CAJA_NO_VOLUME_MONITOR=1
REUNIX_CAJA_NO_DESKTOP_LINK_MONITOR=1
REUNIX_CAJA_NO_XDG_WATCH=1
GSETTINGS_BACKEND=keyfile
export REUNIX_CAJA_NO_FDBUS REUNIX_CAJA_NO_VOLUME_MONITOR
export REUNIX_CAJA_NO_DESKTOP_LINK_MONITOR REUNIX_CAJA_NO_XDG_WATCH
export GSETTINGS_BACKEND
/usr/bin/caja --force-desktop --no-default-window > /tmp/caja.log 2>&1 &
cpid=$!
n=0
while [ $n -lt 45 ]; do
    sleep 1
    n=`expr $n + 1`
done
if kill -0 $cpid 2>/dev/null; then
    echo REUNIX_MATE_DESKTOP_CAJA_ALIVE_40S
else
    echo REUNIX_MATE_DESKTOP_CAJA_DEAD_40S
fi
sleep 5
echo CAPTURE_MATE_DESKTOP
sleep 3
sed 's/^/REUNIX_CAJA_LOG: /' /tmp/caja.log | sed -n '1,25p'
ps -ef | grep caja | sed 's/^/REUNIX_CAJA_PS: /'
echo W3_S4_RC=0
RUNEOF

set -- --upload "$OUT/Xorg=X" --upload "$PARTS/run-mate-desktop.sh=rm.sh" \
       --upload "$FONTS/fonts.conf=f.conf" --upload "$FONTS/DejaVuSans.ttf=f.ttf" \
       --upload "$OUT/dbus-daemon=dbus" \
       --upload "$OUT/gschemas.compiled=gs" --upload "$THEME=t" \
       --upload "$OUT/reunix-wallpaper=wp" \
       --upload "$PARTS/wall.rgb=wall.rgb" \
       --upload "$PARTS/mate-icons.tar=icons.tar" \
       --upload "$PARTS/caja-share.tar=caja-share.tar" \
       --upload "$ROOT/tools/sysv/mate/keyfile/00-reunix-mate-appearance.keyfile=appearance.keyfile" \
       --screendump-on "CAPTURE_MATE_WALLPAPER=$ROOT/docs/screenshots/mate-wallpaper.png" \
       --screendump-on "CAPTURE_MATE_DESKTOP=$SHOT"
n=0
for f in "$PARTS/caja.part"*; do
    set -- "$@" --upload "$f=c$n"
    n=$((n + 1))
done
n=0
for f in "$PARTS/marco.part"*; do
    set -- "$@" --upload "$f=m$n"
    n=$((n + 1))
done
for f in "$ROOT/tools/sysv/mate/apps/desktop/"U*.desktop; do
    set -- "$@" --upload "$f=$(basename "$f")"
done

export REUNIX_LOGIN_TIMEOUT="${REUNIX_LOGIN_TIMEOUT:-400}"
export REUNIX_PROBE_CMD_TIMEOUT="${REUNIX_PROBE_CMD_TIMEOUT:-600}"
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

check_marker 'REUNIX_MATE_DESKTOP_ICON_THEME_OK' REUNIX_MATE_DESKTOP_ICON_THEME_OK
check_marker 'REUNIX_MATE_DESKTOP_ICONS_STAGED' REUNIX_MATE_DESKTOP_ICONS_STAGED
check_marker 'REUNIX_MATE_DESKTOP_WALLPAPER_OK' REUNIX_MATE_DESKTOP_WALLPAPER_OK
check_marker 'REUNIX_MATE_DESKTOP_CAJA_ALIVE_40S' REUNIX_MATE_DESKTOP_CAJA_ALIVE_40S
check_marker 'SCREENDUMP .*mate-desktop.png' SCREENDUMP-mate-desktop
check_marker 'W3_S4_RC=0' W3_S4_RC=0

rm -f "${SHOT%.png}.ppm"
if [ ! -s "$SHOT" ]; then
    echo "FAIL screenshot missing: $SHOT" >&2
    RC=1
fi
if [ "$RC" != 0 ]; then
    tail -60 "$log" >&2
fi
exit "$RC"
