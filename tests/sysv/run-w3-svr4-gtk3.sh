#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Run the real GTK 3 demo window on the ReUnix AT&T System V desktop: start
# build-x86/svr4/Xorg inside a private UnixWare 1.0 (SVR4.2) guest, run the
# GTK 3 demo window, and verify the ReUnix X11 server has the mapped GTK
# window with readable pixels (XGetWindowAttributes, XQueryTree, XGetImage).
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="$ROOT/build-x86/svr4"
FONTS="$ROOT/tools/sysv/fonts"
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-gtk3}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-gtk3}"
PARTS="$WORK/parts"
RAM="${REUNIX_SVR4_RAM:-128}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4741}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26681}"
log="$WORK/gtk3.log"
RC=0

for f in Xorg gtk3demo; do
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

mkdir -p "$WORK" "$TFTP"
rm -rf "$PARTS"
mkdir -p "$PARTS"
# UnixWare's root filesystem caps a file at 8 MiB; split the static demo and
# reassemble it inside the guest.
split -b 6000000 "$OUT/gtk3demo" "$PARTS/gtk3demo.part"
cat > "$PARTS/run-gtk3.sh" <<'RUNEOF'
mkdir -p /usr/share/fonts/reunix /etc/fonts /tmp/fonts-cache
cp /DejaVuSans.ttf /DejaVuSans-Bold.ttf /DejaVuSansMono.ttf /usr/share/fonts/reunix/
chmod 644 /usr/share/fonts/reunix/DejaVuSans.ttf /usr/share/fonts/reunix/DejaVuSans-Bold.ttf /usr/share/fonts/reunix/DejaVuSansMono.ttf
cp /fonts.conf /etc/fonts/fonts.conf
cat /gtk3demo.part* > /gtk3demo
chmod +x /gtk3demo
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
/gtk3demo --hold 40000 &
demo_pid=$!
sleep 22
echo CAPTURE_GTK3_DEMO
wait $demo_pid
echo W3_S4_RC=$?
RUNEOF

set -- --upload "$OUT/Xorg=Xorg" --upload "$PARTS/run-gtk3.sh=run-gtk3.sh" \
       --upload "$FONTS/fonts.conf=fonts.conf" \
       --upload "$FONTS/DejaVuSans.ttf=DejaVuSans.ttf" \
       --upload "$FONTS/DejaVuSans-Bold.ttf=DejaVuSans-Bold.ttf" \
       --upload "$FONTS/DejaVuSansMono.ttf=DejaVuSansMono.ttf" \
       --screendump-on "CAPTURE_GTK3_DEMO=$ROOT/docs/evidence/gtk3-demo-800x600.png"
for part in "$PARTS"/gtk3demo.part*; do
    set -- "$@" --upload "$part=$(basename "$part")"
done

export REUNIX_LOGIN_TIMEOUT="${REUNIX_LOGIN_TIMEOUT:-400}"
if python3 "$ROOT/tests/sysv/w3-s4-probe.py" --tftp "$TFTP" --work "$WORK/guest" \
        --mon-port "$MON_PORT" --telnet-port "$TELNET_PORT" --ram "$RAM" \
        "$@" --command "sh /run-gtk3.sh" --expect W3_S4_RC=0 > "$log" 2>&1; then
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

check_marker 'REUNIX_GTK3_INIT gtk=3' REUNIX_GTK3_INIT
check_marker 'REUNIX_GTK3_WINDOW_SHOWN' REUNIX_GTK3_WINDOW_SHOWN
check_marker 'REUNIX_GTK3_DRAW area=[0-9]+x[0-9]+' REUNIX_GTK3_DRAW
check_marker 'REUNIX_GTK3_ATTR st=1 map=2' 'REUNIX_GTK3_ATTR st=1 map=2'
check_marker 'REUNIX_GTK3_TREE st=1' 'REUNIX_GTK3_TREE st=1'
check_marker 'REUNIX_GTK3_PIXELS .*nonblack=[1-9][0-9]*' 'REUNIX_GTK3_PIXELS nonblack'
check_marker 'REUNIX_GTK3_AREA .*blue=[1-9][0-9]* gold=[1-9][0-9]*' 'REUNIX_GTK3_AREA blue+gold'
check_marker 'REUNIX_GTK3_GLYPHS .*ink=[1-9][0-9]* levels=[1-9][0-9]* rows=[1-9][0-9]*' 'REUNIX_GTK3_GLYPHS text pixels'
check_marker 'REUNIX_GTK3_DEMO_OK' REUNIX_GTK3_DEMO_OK
check_marker 'W3_S4_RC=0' W3_S4_RC=0

if [ "$RC" != 0 ]; then
    tail -20 "$log" >&2
fi
exit "$RC"
