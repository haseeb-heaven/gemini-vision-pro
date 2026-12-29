#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Run the upstream MATE window manager (marco 1.28.2, static 32-bit build) on
# the ReUnix X11 server in a private UnixWare 1.0 guest, launch the ReUnix
# Notes GTK 3 app under it, verify marco stays alive and capture the screen.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="$ROOT/build-x86/svr4"
FONTS="$ROOT/tools/sysv/fonts"
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-marco}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-marco}"
PARTS="$WORK/parts"
SHOT="$ROOT/docs/screenshots/marco-wm.png"
RAM="${REUNIX_SVR4_RAM:-320}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4761}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26701}"
log="$WORK/marco.log"
RC=0

if [ ! -f "$OUT/Xorg" ] || [ ! -f "$OUT/marco-wm-probe" ] || [ ! -f "$OUT/catbig" ]; then
    echo "building SVR4 X11 server and probes"
    sh "$ROOT/tools/w3/build-svr4-x11.sh"
fi
if [ ! -f "$OUT/gtk3app" ]; then
    echo "building GTK 3 chain and demo app"
    sh "$ROOT/tools/w3/build-svr4-gtk.sh" all
    sh "$ROOT/tools/w3/build-svr4-gtk.sh" gtk-demo
fi
if [ ! -f "$OUT/marco" ] || [ ! -f "$OUT/theme.xml" ] || [ ! -f "$OUT/gschemas.compiled" ]; then
    echo "building marco window manager"
    sh "$ROOT/tools/sysv/mate/build-mate.sh" marco
fi

for f in Xorg marco gtk3app marco-wm-probe catbig gschemas.compiled theme.xml; do
    if [ ! -f "$OUT/$f" ]; then
        echo "FAIL $f: $OUT/$f not built (run tools/sysv/mate/build-mate.sh marco and tools/w3/build-svr4-gtk.sh gtk-demo)" >&2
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
split -b 6000000 "$OUT/marco" "$PARTS/marco.part"
split -b 6000000 "$OUT/gtk3app" "$PARTS/gtk3app.part"
cat > "$PARTS/run-marco.sh" <<'RUNEOF'
mkdir -p /usr/share/fonts/reunix /etc/fonts /tmp/fonts-cache
cp /f.ttf /usr/share/fonts/reunix/DejaVuSans.ttf
chmod 644 /usr/share/fonts/reunix/DejaVuSans.ttf
cp /f.conf /etc/fonts/fonts.conf
mkdir -p /usr/share/glib-2.0/schemas
cp /gs /usr/share/glib-2.0/schemas/gschemas.compiled
mkdir -p /usr/share/themes/Menta/metacity-1 /usr/share/themes/Simple/metacity-1
cp /t /usr/share/themes/Menta/metacity-1/metacity-theme-1.xml
cp /t /usr/share/themes/Simple/metacity-1/metacity-theme-1.xml
XDG_DATA_DIRS=/usr/share
export XDG_DATA_DIRS
GSETTINGS_SCHEMA_DIR=/usr/share/glib-2.0/schemas
GSETTINGS_BACKEND=memory
HOME=/tmp
export GSETTINGS_SCHEMA_DIR GSETTINGS_BACKEND HOME
/cb /marco /m1 /m2 || echo CATBIG_MARCO_FAIL
chmod +x /marco
/cb /gtk3app /g1 /g2 || echo CATBIG_APP_FAIL
chmod +x /gtk3app
ulimit -f 32768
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
/X > /tmp/xorg.log 2>&1 &
xorg_pid=$!
sleep 2
/marco > /tmp/marco.log 2>&1 &
marco_pid=$!
sleep 4
echo MARCO_STARTED
if kill -0 $marco_pid 2>/dev/null; then echo MARCO_ALIVE_EARLY; else echo MARCO_DIED_EARLY; cat /tmp/marco.log; fi
rm -f /tmp/gtk3app-probed /tmp/gtk3app-painted
/gtk3app --hold 100000 &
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
echo CAPTURE_MARCO_SCREEN
if kill -0 $marco_pid 2>/dev/null; then echo MARCO_ALIVE_LATE; else echo MARCO_DIED; fi
cat /tmp/marco.log
if kill -0 $xorg_pid 2>/dev/null; then echo XORG_ALIVE; else echo XORG_DIED; fi
cat /tmp/xorg.log
chmod +x /p
/p > /tmp/probe.log 2>&1
cat /tmp/probe.log
if kill -0 $xorg_pid 2>/dev/null; then echo XORG_ALIVE_AFTER; else echo XORG_DIED_AFTER; cat /tmp/xorg.log; fi
if kill -0 $marco_pid 2>/dev/null; then echo MARCO_ALIVE_AFTER; else echo MARCO_DIED_AFTER; fi
wait $app_pid
echo W3_S4_RC=0
RUNEOF

set -- --upload "$OUT/Xorg=X" --upload "$OUT/marco-wm-probe=p" --upload "$PARTS/run-marco.sh=rm.sh" \
       --upload "$FONTS/fonts.conf=f.conf" \
       --upload "$FONTS/DejaVuSans.ttf=f.ttf" \
       --upload "$OUT/catbig=cb" --upload "$OUT/gschemas.compiled=gs" \
       --upload "$OUT/theme.xml=t" \
       --screendump-on "CAPTURE_MARCO_SCREEN=$SHOT"
set -- "$@" --upload "$PARTS/marco.partaa=m1" --upload "$PARTS/marco.partab=m2"
set -- "$@" --upload "$PARTS/gtk3app.partaa=g1" --upload "$PARTS/gtk3app.partab=g2"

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

check_marker 'MARCO_STARTED' MARCO_STARTED
check_marker 'MARCO_ALIVE_EARLY' MARCO_ALIVE_EARLY
check_marker 'REUNIX_GTK3_APP_OK' REUNIX_GTK3_APP_OK
check_marker 'MARCO_ALIVE_LATE' MARCO_ALIVE_LATE
check_marker 'SCREENDUMP .*marco-wm.png' SCREENDUMP-marco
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
check_marker 'W3_S4_RC=0' W3_S4_RC=0

if [ ! -s "$SHOT" ]; then
    echo "FAIL screenshot missing: $SHOT" >&2
    RC=1
fi
PPM="${SHOT%.png}.ppm"
if [ -s "$PPM" ] && python3 - "$PPM" <<'HOSTPX'
import sys
data = open(sys.argv[1], 'rb').read()
head = data.split(b'\n', 3)
w, h = map(int, head[1].split())
px = head[3]
bright = 0
desktop = 0
for i in range(0, w * h * 3, 3):
    r, g, b = px[i], px[i+1], px[i+2]
    lum = (r * 30 + g * 59 + b * 11) // 100
    if lum > 200:
        bright += 1
    if 15 <= r <= 60 and 20 <= g <= 65 and 25 <= b <= 75:
        desktop += 1
sys.exit(0 if bright > 5000 and desktop > 1000 else 1)
HOSTPX
then
    echo "PASS PIXELS-marco"
else
    echo "FAIL PIXELS-marco: framebuffer lacks decorated window content" >&2
    RC=1
fi
if [ "$RC" != 0 ]; then
    tail -40 "$log" >&2
fi
exit "$RC"
