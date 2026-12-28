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
RAM="${REUNIX_SVR4_RAM:-128}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4761}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26701}"
log="$WORK/marco.log"
RC=0

for f in Xorg marco gtk3app; do
    if [ ! -f "$OUT/$f" ]; then
        echo "FAIL $f: $OUT/$f not built (run tools/sysv/mate/build-mate.sh marco and tools/w3/build-svr4-gtk.sh gtk-demo)" >&2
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
split -b 6000000 "$OUT/marco" "$PARTS/marco.part"
split -b 6000000 "$OUT/gtk3app" "$PARTS/gtk3app.part"
cat > "$PARTS/run-marco.sh" <<'RUNEOF'
mkdir -p /usr/share/fonts/reunix /etc/fonts /tmp/fonts-cache
cp /DejaVuSans.ttf /DejaVuSans-Bold.ttf /DejaVuSansMono.ttf /usr/share/fonts/reunix/
chmod 644 /usr/share/fonts/reunix/DejaVuSans.ttf /usr/share/fonts/reunix/DejaVuSans-Bold.ttf /usr/share/fonts/reunix/DejaVuSansMono.ttf
cp /fonts.conf /etc/fonts/fonts.conf
cat /marco.part* > /marco
chmod +x /marco
cat /gtk3app.part* > /gtk3app
chmod +x /gtk3app
ulimit -d unlimited
ulimit -v 131072
ps -ef > /tmp/ps.out
while read uid pid ppid c stime tty time cmd; do
    case "$cmd" in
    /usr/X/bin/X*|/usr/X/bin/xdm*) kill -9 $pid ;;
    esac
done < /tmp/ps.out
sleep 1
/Xorg > /tmp/xorg.log 2>&1 &
xorg_pid=$!
sleep 2
/marco > /tmp/marco.log 2>&1 &
marco_pid=$!
sleep 4
echo MARCO_STARTED
if kill -0 $marco_pid 2>/dev/null; then echo MARCO_ALIVE_EARLY; fi
rm -f /tmp/gtk3app-probed
/gtk3app --hold 30000 &
app_pid=$!
n=0
while [ ! -f /tmp/gtk3app-probed ] && [ $n -lt 30 ]; do
    sleep 1
    n=`expr $n + 1`
done
sleep 4
echo CAPTURE_MARCO_SCREEN
if kill -0 $marco_pid 2>/dev/null; then echo MARCO_ALIVE_LATE; else echo MARCO_DIED; fi
cat /tmp/marco.log
if kill -0 $xorg_pid 2>/dev/null; then echo XORG_ALIVE; else echo XORG_DIED; fi
cat /tmp/xorg.log
wait $app_pid
echo W3_S4_RC=0
RUNEOF

set -- --upload "$OUT/Xorg=Xorg" --upload "$PARTS/run-marco.sh=run-marco.sh" \
       --upload "$FONTS/fonts.conf=fonts.conf" \
       --upload "$FONTS/DejaVuSans.ttf=DejaVuSans.ttf" \
       --upload "$FONTS/DejaVuSans-Bold.ttf=DejaVuSans-Bold.ttf" \
       --upload "$FONTS/DejaVuSansMono.ttf=DejaVuSansMono.ttf" \
       --screendump-on "CAPTURE_MARCO_SCREEN=$SHOT"
for part in "$PARTS"/marco.part* "$PARTS"/gtk3app.part*; do
    set -- "$@" --upload "$part=$(basename "$part")"
done

export REUNIX_LOGIN_TIMEOUT="${REUNIX_LOGIN_TIMEOUT:-400}"
if python3 "$ROOT/tests/sysv/w3-s4-probe.py" --tftp "$TFTP" --work "$WORK/guest" \
        --mon-port "$MON_PORT" --telnet-port "$TELNET_PORT" --ram "$RAM" \
        "$@" --command "sh /run-marco.sh" --expect W3_S4_RC=0 > "$log" 2>&1; then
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
check_marker 'W3_S4_RC=0' W3_S4_RC=0

if [ ! -s "$SHOT" ]; then
    echo "FAIL screenshot missing: $SHOT" >&2
    RC=1
fi
if [ "$RC" != 0 ]; then
    tail -40 "$log" >&2
fi
exit "$RC"
