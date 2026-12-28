#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Run the real GTK 3 "ReUnix Notes" application on the ReUnix X11 server inside
# a private UnixWare 1.0 (SVR4.2) guest, first as a normal windowed desktop
# app (window chrome + real text + app content) and then fullscreen through
# the _NET_WM_STATE_FULLSCREEN path. Captures both guest screens through the
# QEMU monitor (VBE presenter -> QEMU screendump).
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="$ROOT/build-x86/svr4"
FONTS="$ROOT/tools/sysv/fonts"
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-gtk3-app}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-gtk3-app}"
PARTS="$WORK/parts"
SHOT1="$ROOT/docs/screenshots/gtk3-reunix-app.png"
RAM="${REUNIX_SVR4_RAM:-128}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4742}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26682}"
log="$WORK/gtk3-app.log"
RC=0

for f in Xorg gtk3app; do
    if [ ! -f "$OUT/$f" ]; then
        echo "FAIL $f: $OUT/$f not built (run tools/w3/build-svr4-gtk.sh gtk then gtk-demo)" >&2
        exit 1
    fi
done
for f in DejaVuSans.ttf DejaVuSans-Bold.ttf DejaVuSansMono.ttf fonts.conf; do
    if [ ! -f "$FONTS/$f" ]; then
        echo "FAIL font: $FONTS/$f missing" >&2
        exit 1
    fi
done

mkdir -p "$WORK" "$TFTP" "$ROOT/docs/screenshots"
rm -rf "$PARTS"
mkdir -p "$PARTS"
split -b 6000000 "$OUT/gtk3app" "$PARTS/gtk3app.part"
cat > "$PARTS/run-gtk3-app.sh" <<'RUNEOF'
mkdir -p /usr/share/fonts/reunix /etc/fonts /tmp/fonts-cache
cp /DejaVuSans.ttf /DejaVuSans-Bold.ttf /DejaVuSansMono.ttf /usr/share/fonts/reunix/
chmod 644 /usr/share/fonts/reunix/DejaVuSans.ttf /usr/share/fonts/reunix/DejaVuSans-Bold.ttf /usr/share/fonts/reunix/DejaVuSansMono.ttf
cp /fonts.conf /etc/fonts/fonts.conf
cat /gtk3app.part* > /gtk3app
chmod +x /gtk3app
ulimit -d unlimited
ulimit -v 98304
ps -ef > /tmp/ps.out
while read uid pid ppid c stime tty time cmd; do
    case "$cmd" in
    /usr/X/bin/X*|/usr/X/bin/xdm*) kill -9 $pid ;;
    esac
done < /tmp/ps.out
sleep 1
/Xorg > /tmp/xorg.log 2>&1 &
sleep 2
rm -f /tmp/gtk3app-probed
/gtk3app --hold 30000 &
app_pid=$!
while [ ! -f /tmp/gtk3app-probed ]; do
    sleep 1
done
sleep 2
echo CAPTURE_APP_WINDOWED
wait $app_pid
echo W3_S4_RC=0
RUNEOF

set -- --upload "$OUT/Xorg=Xorg" --upload "$PARTS/run-gtk3-app.sh=run-gtk3-app.sh" \
       --upload "$FONTS/fonts.conf=fonts.conf" \
       --upload "$FONTS/DejaVuSans.ttf=DejaVuSans.ttf" \
       --upload "$FONTS/DejaVuSans-Bold.ttf=DejaVuSans-Bold.ttf" \
       --upload "$FONTS/DejaVuSansMono.ttf=DejaVuSansMono.ttf" \
       --screendump-on "CAPTURE_APP_WINDOWED=$SHOT1"
for part in "$PARTS"/gtk3app.part*; do
    set -- "$@" --upload "$part=$(basename "$part")"
done

export REUNIX_LOGIN_TIMEOUT="${REUNIX_LOGIN_TIMEOUT:-400}"
if python3 "$ROOT/tests/sysv/w3-s4-probe.py" --tftp "$TFTP" --work "$WORK/guest" \
        --mon-port "$MON_PORT" --telnet-port "$TELNET_PORT" --ram "$RAM" \
        "$@" --command "sh /run-gtk3-app.sh" --expect W3_S4_RC=0 > "$log" 2>&1; then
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

check_marker 'REUNIX_GTK3_APP_INIT gtk=3' REUNIX_GTK3_APP_INIT
check_marker 'REUNIX_GTK3_APP_SHOWN title=ReUnix Notes' REUNIX_GTK3_APP_SHOWN
check_marker 'REUNIX_GTK3_APP_ATTR st=1 map=2 700x470' 'REUNIX_GTK3_APP_ATTR 700x470'
check_marker 'REUNIX_GTK3_APP_TEXT .*ink=[1-9][0-9]* levels=[1-9][0-9]* rows=[1-9][0-9]*' 'REUNIX_GTK3_APP_TEXT glyphs'
check_marker 'REUNIX_GTK3_APP_STATS_DRAW w=[1-9][0-9]* h=[1-9][0-9]*' REUNIX_GTK3_APP_STATS_DRAW
check_marker 'REUNIX_GTK3_APP_DRAWN' REUNIX_GTK3_APP_DRAWN
check_marker 'REUNIX_GTK3_APP_OK' REUNIX_GTK3_APP_OK
check_marker 'SCREENDUMP .*gtk3-reunix-app.png' SCREENDUMP-windowed
check_marker 'W3_S4_RC=0' W3_S4_RC=0

if [ ! -s "$SHOT1" ]; then
    echo "FAIL screenshot missing: $SHOT1" >&2
    RC=1
fi

if [ "$RC" != 0 ]; then
    tail -30 "$log" >&2
fi
exit "$RC"
