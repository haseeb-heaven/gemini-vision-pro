#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Run the upstream MATE editor and terminal (pluma 1.28.1 and mate-terminal
# 1.28.3, static 32-bit builds over GTK 3 / gtksourceview-4 / libpeas / vte
# 0.70.6) in a private UnixWare 1.0 guest, verify each stays alive and capture
# a screenshot of each window.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="$ROOT/build-x86/svr4"
FONTS="$ROOT/tools/sysv/fonts"
THEME="$ROOT/tests/kernel/theme-1.xml"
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

if [ ! -f "$OUT/Xorg" ] || [ ! -f "$OUT/catbig" ]; then
    sh "$ROOT/tools/w3/build-svr4-x11.sh" >&2
fi

need_apps=0
for f in pluma mate-terminal pluma-terminal-gschemas.compiled pluma-terminal-data.tar; do
    if [ ! -f "$OUT/$f" ]; then
        need_apps=1
    fi
done
if [ "$need_apps" -eq 1 ]; then
    sh "$ROOT/tools/sysv/mate/build-pluma-terminal.sh" all >&2
fi

if [ ! -f "$OUT/x11keep" ]; then
    SYSROOT="$ROOT/build-x86/sysroot-s4"
    REUNIX_SYSROOT="$SYSROOT" REUNIX_W3_PREFIX="$ROOT/build-x86/mate-s4" \
        "$ROOT/tools/w3/i386-reunix-cc" -Os -o "$OUT/x11keep" \
        "$ROOT/tests/sysv/x11-keepalive.c" "$SYSROOT/usr/lib/libX11.a"
fi
for f in Xorg pluma mate-terminal catbig pluma-terminal-gschemas.compiled \
         pluma-terminal-data.tar; do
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
split -b 6000000 "$OUT/pluma" "$PARTS/pluma.part"
split -b 6000000 "$OUT/mate-terminal" "$PARTS/terminal.part"
split -b 6000000 "$OUT/Xorg" "$PARTS/xorg.part"
split -b 6000000 "$OUT/catbig" "$PARTS/catbig.part"

cat > "$PARTS/run-mate-apps.sh" <<'RUNEOF'
mkdir -p /usr/bin /usr/share/fonts/reunix /etc/fonts /tmp/fonts-cache \
         /usr/share/glib-2.0/schemas /usr/share/themes/Menta/metacity-1 \
         /usr/share/themes/Simple/metacity-1 /tmp
cp /f.ttf /usr/share/fonts/reunix/DejaVuSans.ttf
cp /f.conf /etc/fonts/fonts.conf
cp /gs /usr/share/glib-2.0/schemas/gschemas.compiled
cp /t /usr/share/themes/Menta/metacity-1/metacity-theme-1.xml
cp /t /usr/share/themes/Simple/metacity-1/metacity-theme-1.xml
cd /usr/share && tar xf /data.tar || echo DATA_TAR_FAIL; cd /
tar tf /data.tar > /tmp/diag.log 2>&1; head -3 /tmp/diag.log > /tmp/diag2.log
ls -l /usr/share/pluma/ui/pluma-ui.xml >> /tmp/diag.log 2>&1
ls -l /usr/share/applications/pluma.desktop >> /tmp/diag.log 2>&1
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
/cb /usr/bin/pluma /p1 /p2 || echo CATBIG_PLUMA_FAIL
chmod +x /usr/bin/pluma
/cb /usr/bin/mate-terminal /m1 /m2 || echo CATBIG_TERMINAL_FAIL
chmod +x /usr/bin/mate-terminal
cp /dd /usr/bin/dbus-daemon
chmod +x /usr/bin/dbus-daemon
DISPLAY=:0; export DISPLAY
XDG_DATA_DIRS=/usr/share; export XDG_DATA_DIRS
XDG_CONFIG_DIRS=/etc/xdg; export XDG_CONFIG_DIRS
GSETTINGS_SCHEMA_DIR=/usr/share/glib-2.0/schemas; export GSETTINGS_SCHEMA_DIR
GSETTINGS_BACKEND=memory; export GSETTINGS_BACKEND
HOME=/tmp; export HOME
XDG_CURRENT_DESKTOP=MATE; export XDG_CURRENT_DESKTOP
G_APPLICATION_NON_UNIQUE=1; export G_APPLICATION_NON_UNIQUE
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
sleep 2
/usr/bin/dbus-daemon --config-file=/tmp/session.conf --nofork > /tmp/dbus.log 2>&1 &
dbus_pid=$!
sleep 1
DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/reunix-bus
export DBUS_SESSION_BUS_ADDRESS
if kill -0 $dbus_pid 2>/dev/null; then echo REUNIX_DBUS_STARTED; else echo REUNIX_DBUS_DIED; cat /tmp/dbus.log; fi
printf 'ReUnix editor test\npluma and mate-terminal on AT&T System V\n' > /tmp/reunix-pluma.txt
/usr/bin/pluma --version > /tmp/pluma-version.log 2>&1
echo REUNIX_PLUMA_VERSION_RC=$?
sed 's/^/REUNIX_PLUMA_VERSION: /' /tmp/pluma-version.log
/usr/bin/mate-terminal --version > /tmp/terminal-version.log 2>&1
echo REUNIX_TERMINAL_VERSION_RC=$?
sed 's/^/REUNIX_TERMINAL_VERSION: /' /tmp/terminal-version.log
cp /k /x11keep; chmod +x /x11keep
/x11keep > /tmp/x11keep.log 2>&1 &
keep_pid=$!
sleep 1
/usr/bin/pluma > /tmp/pluma.log 2>&1 &
pluma_pid=$!
sleep 70
if kill -0 $pluma_pid 2>/dev/null; then echo REUNIX_PLUMA_ALIVE; else echo REUNIX_PLUMA_DIED; wait $pluma_pid; echo REUNIX_PLUMA_EXIT=$?; fi
echo CAPTURE_PLUMA_SCREEN
sleep 4
if kill -0 $pluma_pid 2>/dev/null; then echo REUNIX_PLUMA_ALIVE_LATE; else echo REUNIX_PLUMA_DIED_LATE; fi
kill $pluma_pid 2>/dev/null || true
sleep 2
/usr/bin/mate-terminal --disable-factory > /tmp/terminal.log 2>&1 &
term_pid=$!
sleep 25
if kill -0 $term_pid 2>/dev/null; then echo REUNIX_TERMINAL_ALIVE; else echo REUNIX_TERMINAL_DIED; wait $term_pid; echo REUNIX_TERMINAL_EXIT=$?; fi
echo CAPTURE_TERMINAL_SCREEN
sleep 4
if kill -0 $term_pid 2>/dev/null; then echo REUNIX_TERMINAL_ALIVE_LATE; else echo REUNIX_TERMINAL_DIED_LATE; wait $term_pid; echo REUNIX_TERMINAL_EXIT_LATE=$?; fi
kill $term_pid 2>/dev/null || true
ps -ef > /tmp/ps2.out
sed 's/^/REUNIX_PS: /' /tmp/ps2.out
echo REUNIX_MATE_APPS_LOG_BEGIN
sed 's/^/REUNIX_PLUMA_LOG: /' /tmp/pluma.log
sed 's/^/REUNIX_TERMINAL_LOG: /' /tmp/terminal.log
sed 's/^/REUNIX_DBUS_LOG: /' /tmp/dbus.log
echo REUNIX_MATE_APPS_LOG_END
echo W3_S4_RC=0
RUNEOF

set -- --upload "$OUT/Xorg=X" --upload "$OUT/catbig=cb" --upload "$OUT/x11keep=k" \
       --upload "$OUT/dbus-daemon=dd" \
       --upload "$FONTS/fonts.conf=f.conf" --upload "$FONTS/DejaVuSans.ttf=f.ttf" \
       --upload "$OUT/pluma-terminal-gschemas.compiled=gs" \
       --upload "$OUT/pluma-terminal-data.tar=data.tar" \
       --upload "$THEME=t" --upload "$PARTS/run-mate-apps.sh=rm.sh" \
       --screendump-on "CAPTURE_PLUMA_SCREEN=$PLUMA_SHOT" \
       --screendump-on "CAPTURE_TERMINAL_SCREEN=$TERM_SHOT"
pi=1
for part in "$PARTS"/pluma.part*; do set -- "$@" --upload "$part=p$pi"; pi=$((pi + 1)); done
ti=1
for part in "$PARTS"/terminal.part*; do set -- "$@" --upload "$part=m$ti"; ti=$((ti + 1)); done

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

check_marker 'REUNIX_DBUS_STARTED' REUNIX_DBUS_STARTED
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
done

if [ "$RC" != 0 ]; then
    tail -60 "$log" >&2
fi
exit "$RC"
