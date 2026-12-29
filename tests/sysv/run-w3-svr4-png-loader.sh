#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Run the gdk-pixbuf PNG loader and a GTK 3 PNG icon window on the ReUnix X11
# server inside a private UnixWare 1.0 (SVR4.2) guest: decode a raster PNG
# with gdk-pixbuf, render it in a GTK 3 window, and verify the X server
# pixels hold the icon colors read back with XGetImage.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="$ROOT/build-x86/svr4"
FONTS="$ROOT/tools/sysv/fonts"
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-png-loader}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-png-loader}"
PARTS="$WORK/parts"
RAM="${REUNIX_SVR4_RAM:-128}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4743}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26683}"
log="$WORK/png-loader.log"
RC=0

for f in Xorg gtk3icon; do
    if [ ! -f "$OUT/$f" ]; then
        echo "FAIL $f: $OUT/$f not built (run tools/w3/build-svr4-gtk.sh gtk-demo)" >&2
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

python3 - "$PARTS/icon.png" <<'PYEOF'
import struct
import sys
import zlib

w = 64
h = 64
rows = []
for y in range(h):
    row = bytearray([0])
    for x in range(w):
        if y < 32 and x < 32:
            row += bytes((255, 0, 0, 255))
        elif y >= 32 and x >= 32:
            row += bytes((0, 0, 255, 255))
        else:
            row += bytes((255, 255, 255, 255))
    rows.append(bytes(row))


def chunk(tag, body):
    return (struct.pack('>I', len(body)) + tag + body +
            struct.pack('>I', zlib.crc32(tag + body) & 0xffffffff))


png = b'\x89PNG\r\n\x1a\n'
png += chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 6, 0, 0, 0))
png += chunk(b'IDAT', zlib.compress(b''.join(rows), 9))
png += chunk(b'IEND', b'')
with open(sys.argv[1], 'wb') as f:
    f.write(png)
PYEOF

split -b 6000000 "$OUT/gtk3icon" "$PARTS/gtk3icon.part"
cat > "$PARTS/run-png-loader.sh" <<'RUNEOF'
mkdir -p /usr/share/fonts/reunix /etc/fonts /tmp/fonts-cache
cp /DejaVuSans.ttf /DejaVuSans-Bold.ttf /DejaVuSansMono.ttf /usr/share/fonts/reunix/
chmod 644 /usr/share/fonts/reunix/DejaVuSans.ttf /usr/share/fonts/reunix/DejaVuSans-Bold.ttf /usr/share/fonts/reunix/DejaVuSansMono.ttf
cp /fonts.conf /etc/fonts/fonts.conf
ulimit -f unlimited
cat /gtk3icon.part* > /gtk3icon
chmod +x /gtk3icon
chmod 644 /icon.png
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
/gtk3icon --png /icon.png --hold 14000
echo W3_S4_RC=$?
RUNEOF

set -- --upload "$OUT/Xorg=Xorg" --upload "$PARTS/run-png-loader.sh=run-png-loader.sh" \
       --upload "$PARTS/icon.png=icon.png" \
       --upload "$FONTS/fonts.conf=fonts.conf" \
       --upload "$FONTS/DejaVuSans.ttf=DejaVuSans.ttf" \
       --upload "$FONTS/DejaVuSans-Bold.ttf=DejaVuSans-Bold.ttf" \
       --upload "$FONTS/DejaVuSansMono.ttf=DejaVuSansMono.ttf"
for part in "$PARTS"/gtk3icon.part*; do
    set -- "$@" --upload "$part=$(basename "$part")"
done

export REUNIX_LOGIN_TIMEOUT="${REUNIX_LOGIN_TIMEOUT:-400}"
if python3 "$ROOT/tests/sysv/w3-s4-probe.py" --tftp "$TFTP" --work "$WORK/guest" \
        --mon-port "$MON_PORT" --telnet-port "$TELNET_PORT" --ram "$RAM" \
        "$@" --command "sh /run-png-loader.sh" --expect W3_S4_RC=0 > "$log" 2>&1; then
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

check_marker 'REUNIX_PNG_DECODE format=png w=64 h=64 info=64x64 channels=4 alpha=1 red=1024 blue=1024' 'gdk-pixbuf PNG decode'
check_marker 'REUNIX_PNG_DECODE_OK' 'gdk-pixbuf PNG loader ok'
check_marker 'REUNIX_GTK3_ICON_SET path=/icon.png' 'GTK 3 window icon from PNG'
check_marker 'REUNIX_GTK3_ICON_WINDOW .*red=[1-9][0-9]* blue=[1-9][0-9]*' 'GTK 3 window draws PNG colors'
check_marker 'REUNIX_GTK3_ICON_OK' 'GTK 3 PNG icon app'
check_marker 'W3_S4_RC=0' W3_S4_RC=0

if [ "$RC" != 0 ]; then
    tail -30 "$log" >&2
fi
exit "$RC"
