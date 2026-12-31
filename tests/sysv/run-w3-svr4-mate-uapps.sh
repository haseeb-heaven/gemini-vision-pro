#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Guest acceptance for the U-prefixed app names in the AT&T System V
# (UnixWare 1.0) MATE image: every U-named launcher binary exists under
# /usr/local/mate/bin and /usr/bin, starts, prints its HYBRID label, has a
# matching .desktop entry, and the staged /usr/bin/U* paths answer the
# registry entries.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="${REUNIX_SVR4_OUT:-$ROOT/build-x86/svr4}"
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-mate-uapps}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-mate-uapps}"
PARTS="$WORK/parts"
RAM="${REUNIX_SVR4_RAM:-320}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4775}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26715}"
log="$WORK/mate-uapps.log"
RC=0
UAPPS="UNote UDrive UCalculator UTerminal UFiles UEditor"

if [ ! -f "$OUT/Xorg" ] || [ ! -f "$OUT/catbig" ]; then
    sh "$ROOT/tools/w3/build-svr4-x11.sh" >&2
fi
MATE_PREFIX="${REUNIX_W3_PREFIX:-$ROOT/build-x86/mate-s4}"
if [ ! -f "$MATE_PREFIX/usr/lib/libatk-bridge-2.0.a" ] || \
   [ ! -f "$MATE_PREFIX/usr/lib/libgtk-3.a" ]; then
    echo "staging MATE GTK 3 overlay (tools/sysv/mate/build-mate.sh overlay)"
    sh "$ROOT/tools/sysv/mate/build-mate.sh" overlay >&2
fi
need=0
for f in $UAPPS; do
    [ -x "$OUT/$f" ] || need=1
done
if [ "$need" -eq 1 ]; then
    sh "$ROOT/tools/sysv/mate/build-mate-apps.sh" >&2
fi
for f in Xorg catbig; do
    if [ ! -f "$OUT/$f" ]; then
        echo "FAIL $f: $OUT/$f not built" >&2
        exit 1
    fi
done
for f in $UAPPS; do
    if [ ! -x "$OUT/$f" ]; then
        echo "FAIL $f: $OUT/$f not built" >&2
        exit 1
    fi
done

mkdir -p "$WORK" "$TFTP"
rm -rf "$PARTS"
mkdir -p "$PARTS"
cp "$OUT/Xorg" "$PARTS/f_xorg"
cp "$OUT/catbig" "$PARTS/f_catbig"
si=1
for name in $UAPPS; do
    rm -f "$PARTS"/chunk_*
    split -b 6000000 "$OUT/$name" "$PARTS/chunk_"
    for part in "$PARTS"/chunk_*; do
        cp "$part" "$PARTS/s_${name}_$si"
        si=$((si + 1))
    done
done

cat > "$PARTS/run-mate-uapps.sh" <<'RUNEOF'
ulimit -f 32768
mkdir -p /usr/local/mate/bin /usr/bin /usr/share/applications \
         /tmp/fonts-cache /work /tmp/.config
chmod 755 /f_xorg /f_catbig
cat_launcher() {
    name="$1"
    out="/usr/local/mate/bin/$name"
    : > "$out"
    for part in /ua_${name}_*; do
        [ -f "$part" ] && cat "$part" >> "$out"
    done
    chmod 755 "$out"
    ln -sf "$out" "/usr/bin/$name"
}
for name in UNote UDrive UCalculator UTerminal UFiles UEditor; do
    cat_launcher "$name"
    if [ -x "/usr/bin/$name" ]; then
        echo "REUNIX_UAPP_EXEC $name"
    fi
    cp "/d_$name" "/usr/share/applications/$name.desktop" 2>/dev/null || true
    grep "Name=HYBRID - $name" "/usr/share/applications/$name.desktop" >/dev/null 2>&1
    g1=$?
    grep "Exec=/usr/local/mate/bin/$name" "/usr/share/applications/$name.desktop" >/dev/null 2>&1
    g2=$?
    if [ "$g1" -eq 0 ] && [ "$g2" -eq 0 ]; then
        echo "REUNIX_UAPP_DESKTOP_OK $name"
    fi
done
for name in UNote UDrive UCalculator UTerminal UFiles UEditor; do
    /usr/bin/$name --label </dev/null >/tmp/uapp-$name.out 2>/tmp/uapp-$name.err
    lrc=$?
    label=`cat /tmp/uapp-$name.out`
    echo "REUNIX_UAPP_LABEL $name rc=$lrc label=$label"
    if [ "$lrc" -eq 0 ] && [ -n "$label" ]; then
        echo "REUNIX_UAPP_LABEL_OK $name"
    else
        sed 's/^/REUNIX_UAPP_ERR: /' /tmp/uapp-$name.err
    fi
done
DISPLAY=:0; export DISPLAY
HOME=/tmp; export HOME
XDG_CONFIG_HOME=/tmp/.config; export XDG_CONFIG_HOME
XDG_CURRENT_DESKTOP=MATE; export XDG_CURRENT_DESKTOP
/f_xorg > /tmp/xorg.log 2>&1 &
xorg_pid=$!
sleep 2
if kill -0 $xorg_pid 2>/dev/null; then echo REUNIX_XORG_ALIVE; else echo REUNIX_XORG_DIED; cat /tmp/xorg.log; fi
for name in UNote UDrive UCalculator UTerminal UFiles UEditor; do
    REUNIX_MATE_AUTOCLOSE_MS=800 /usr/bin/$name </dev/null > /tmp/uapp-$name.log 2>&1
    src=$?
    echo "REUNIX_UAPP_START $name rc=$src"
    if [ "$src" -eq 0 ]; then
        echo "REUNIX_UAPP_START_OK $name"
    else
        sed 's/^/REUNIX_UAPP_LOG: /' /tmp/uapp-$name.log
    fi
done
for path in /usr/bin/UNote /usr/bin/UDrive /usr/bin/UCalculator \
            /usr/bin/UTerminal /usr/bin/UFiles /usr/bin/UEditor; do
    if [ -x "$path" ]; then
        echo "REUNIX_UAPP_REGISTRY_OK $path"
    else
        echo "REUNIX_UAPP_REGISTRY_MISSING $path"
    fi
done
echo W3_S4_RC=0
RUNEOF

set -- --upload "$PARTS/run-mate-uapps.sh=rm.sh" \
       --upload "$PARTS/f_xorg=f_xorg" \
       --upload "$PARTS/f_catbig=f_catbig"
for name in $UAPPS; do
    si=1
    for part in "$PARTS"/s_${name}_*; do
        set -- "$@" --upload "$part=ua_${name}_$si"
        si=$((si + 1))
    done
    set -- "$@" --upload "$ROOT/tools/sysv/mate/apps/desktop/$name.desktop=d_$name"
done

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

check_marker 'REUNIX_XORG_ALIVE' UAPP-xorg-alive
for name in $UAPPS; do
    check_marker "REUNIX_UAPP_EXEC $name" "REUNIX_UAPP_EXEC_$name"
    check_marker "REUNIX_UAPP_DESKTOP_OK $name" "REUNIX_UAPP_DESKTOP_$name"
    check_marker "REUNIX_UAPP_LABEL_OK $name" "REUNIX_UAPP_LABEL_$name"
    check_marker "REUNIX_UAPP_START_OK $name" "REUNIX_UAPP_START_$name"
    check_marker "REUNIX_UAPP_REGISTRY_OK /usr/bin/$name" "REUNIX_UAPP_REGISTRY_$name"
done
check_marker 'W3_S4_RC=0' W3_S4_RC=0

rm -rf "$WORK/guest"
if [ "$RC" != 0 ]; then
    tail -120 "$log" >&2
fi
exit "$RC"
