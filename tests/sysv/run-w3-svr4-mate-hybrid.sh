#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Boot a private UnixWare 1.0 (AT&T SVR4.2) guest, start a real MATE session
# and prove the MATE hybrid wrappers (UNote, UDrive, UCalculator, UTerminal,
# UFiles, UEditor) run in it: exact provenance labels, original AT&T System V
# tools driven for real (ed, df, dc, ls, tar), and a GTK hybrid window that
# launches /usr/bin/ls and shows its output.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="${REUNIX_SVR4_OUT:-$ROOT/build-x86/svr4}"
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-mate-hybrid}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-mate-hybrid}"
PARTS="$WORK/parts"
DESKTOP="$ROOT/tools/sysv/mate/apps/desktop"
FONTS="$ROOT/tools/sysv/fonts"
SHOT="$ROOT/docs/screenshots/mate-hybrid.png"
RAM="${REUNIX_SVR4_RAM:-320}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4775}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26715}"
log="$WORK/mate-hybrid.log"
RC=0

if [ ! -f "$OUT/Xorg" ] || [ ! -f "$OUT/catbig" ]; then
    sh "$ROOT/tools/w3/build-svr4-x11.sh" >&2
fi
if [ ! -f "$OUT/mate-session" ] || [ ! -f "$OUT/dbus-daemon" ]; then
    sh "$ROOT/tools/sysv/mate/build-mate.sh" mate-session-manager >&2
fi
if [ ! -f "$OUT/appearance/usr/share/glib-2.0/schemas/gschemas.compiled" ]; then
    sh "$ROOT/tools/sysv/mate/build-appearance.sh" all >&2
fi
MATE_PREFIX="${REUNIX_W3_PREFIX:-$ROOT/build-x86/mate-s4}"
if [ ! -f "$MATE_PREFIX/usr/lib/libatk-bridge-2.0.a" ] || \
   [ ! -f "$MATE_PREFIX/usr/lib/libgtk-3.a" ]; then
    echo "staging MATE GTK 3 overlay (tools/sysv/mate/build-mate.sh overlay)"
    sh "$ROOT/tools/sysv/mate/build-mate.sh" overlay >&2
fi
need_apps=0
for f in UNote UDrive UCalculator UTerminal UFiles UEditor; do
    [ -f "$OUT/$f" ] || need_apps=1
done
if [ "$need_apps" -eq 1 ]; then
    sh "$ROOT/tools/sysv/mate/build-mate-apps.sh" >&2
fi
need_cli=0
for f in UNote UDrive UCalculator UTerminal UEditor; do
    [ -f "$OUT/apps-cli/$f" ] || need_cli=1
done
if [ "$need_cli" -eq 1 ]; then
    sh "$ROOT/tools/sysv/mate/build-mate-apps.sh" --no-gtk >&2
fi

for f in DejaVuSans.ttf DejaVuSans-Bold.ttf DejaVuSansMono.ttf fonts.conf; do
    if [ ! -f "$FONTS/$f" ]; then
        echo "FAIL font: $FONTS/$f missing" >&2
        exit 1
    fi
done
for f in Xorg catbig dbus-daemon mate-session \
         appearance/usr/share/glib-2.0/schemas/gschemas.compiled \
         UNote UDrive UCalculator UTerminal UFiles UEditor; do
    if [ ! -f "$OUT/$f" ]; then
        echo "FAIL $f: $OUT/$f not built" >&2
        exit 1
    fi
done
for f in UNote UDrive UCalculator UTerminal UEditor; do
    if [ ! -f "$OUT/apps-cli/$f" ]; then
        echo "FAIL apps-cli/$f: not built" >&2
        exit 1
    fi
done

mkdir -p "$WORK" "$TFTP" "$ROOT/docs/screenshots"
rm -rf "$PARTS"
mkdir -p "$PARTS"
cp "$OUT/Xorg" "$PARTS/f_xorg"
cp "$OUT/catbig" "$PARTS/f_catbig"
cp "$OUT/dbus-daemon" "$PARTS/f_dbus"
cp "$OUT/appearance/usr/share/glib-2.0/schemas/gschemas.compiled" "$PARTS/f_schemas"
split -b 6000000 "$OUT/mate-session" "$PARTS/f_sess"
for name in UNote UDrive UCalculator UTerminal UEditor; do
    cp "$OUT/apps-cli/$name" "$PARTS/cli_$name"
done
gzip -c "$OUT/UFiles" > "$PARTS/ufiles_bin.gz"
split -b 6000000 "$PARTS/ufiles_bin.gz" "$PARTS/ufiles_bin"
rm -f "$PARTS/ufiles_bin.gz"
for f in "$DESKTOP"/*.desktop; do
    cp "$f" "$PARTS/$(basename "$f")"
done

cat > "$PARTS/run-mate-hybrid.sh" <<'RUNEOF'
ulimit -f 65536
ulimit -d unlimited
ulimit -v 700000
ulimit -n 256
BIN=/usr/local/mate/bin
mkdir -p $BIN /usr/bin /usr/share/applications \
         /usr/share/glib-2.0/schemas /tmp/.config /tmp/fonts-cache /work \
         /tmp/hybridtest /tmp/.ICE-unix /etc/xdg/autostart /usr/share/mate/autostart \
         /usr/share/fonts/reunix /etc/fonts
chmod 1777 /tmp/.ICE-unix 2>/dev/null || true
chmod +x /f_xorg /f_catbig /f_dbus /f_schemas
cat /f_sess* > /usr/bin/mate-session
chmod +x /usr/bin/mate-session
cp /f_dbus /usr/bin/dbus-daemon
chmod +x /usr/bin/dbus-daemon
cp /f_schemas /usr/share/glib-2.0/schemas/gschemas.compiled
cp /f_ttf /usr/share/fonts/reunix/DejaVuSans.ttf
chmod 644 /usr/share/fonts/reunix/DejaVuSans.ttf
cp /f_fonts /etc/fonts/fonts.conf

cp /cli_UNote $BIN/UNote
cp /cli_UDrive $BIN/UDrive
cp /cli_UCalculator $BIN/UCalculator
cp /cli_UTerminal $BIN/UTerminal
cp /cli_UEditor $BIN/UEditor
cat /ufiles_bin* | /usr/bin/gzip -dc > $BIN/UFiles
chmod 755 $BIN/UNote $BIN/UDrive $BIN/UCalculator $BIN/UTerminal $BIN/UFiles $BIN/UEditor
for f in /*.desktop; do
    [ -f "$f" ] && cp "$f" /usr/share/applications/
done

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
DISPLAY=:0; export DISPLAY
XDG_DATA_DIRS=/usr/share; export XDG_DATA_DIRS
XDG_CONFIG_DIRS=/etc/xdg; export XDG_CONFIG_DIRS
GSETTINGS_SCHEMA_DIR=/usr/share/glib-2.0/schemas; export GSETTINGS_SCHEMA_DIR
GSETTINGS_BACKEND=memory; export GSETTINGS_BACKEND
G_MESSAGES_DEBUG=all; export G_MESSAGES_DEBUG
HOME=/tmp; export HOME
XDG_CONFIG_HOME=/tmp/.config; export XDG_CONFIG_HOME
XDG_CURRENT_DESKTOP=MATE; export XDG_CURRENT_DESKTOP
GDK_BACKEND=x11; export GDK_BACKEND
LANG=C; export LANG
ps -ef > /tmp/ps.out
while read uid pid ppid c stime tty time cmd; do
    case "$cmd" in
    /usr/X/bin/X*|/usr/X/bin/xdm*) kill -9 $pid ;;
    *nfsd*|*biod*|*rpcbind*|*lockd*|*statd*|*mountd*|*pcnfsd*|*sprayd*|*bootparamd*|*rusersd*|*rwalld*|*in.routed*|*inetd*) kill -9 $pid ;;
    esac
done < /tmp/ps.out
sleep 1
/f_xorg > /tmp/xorg.log 2>&1 &
xorg_pid=$!
sleep 2
if kill -0 $xorg_pid 2>/dev/null; then echo REUNIX_MATE_HYBRID_XORG_OK; else echo REUNIX_MATE_HYBRID_XORG_FAIL; fi
/usr/bin/dbus-daemon --config-file=/tmp/session.conf --nofork > /tmp/dbus.log 2>&1 &
dbus_pid=$!
sleep 1
DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/reunix-bus; export DBUS_SESSION_BUS_ADDRESS
/usr/bin/mate-session --debug > /tmp/session.log 2>&1 &
sess_pid=$!
sleep 6
if kill -0 $sess_pid 2>/dev/null; then echo REUNIX_MATE_SESSION_ALIVE; else echo REUNIX_MATE_SESSION_DIED; fi
sed 's/^/REUNIX_DIAG_SESSION: /' /tmp/session.log | sed -n '1,20p'
sed 's/^/REUNIX_DIAG_DBUS: /' /tmp/dbus.log | sed -n '1,10p'

prov_ok=1
for name in UNote UDrive UCalculator UTerminal UFiles UEditor; do
    if $BIN/$name --label 2>/dev/null | grep "^\[HYBRID\] $name" >/dev/null 2>&1; then \
        :; else
        echo "REUNIX_MATE_HYBRID_LABEL_FAIL $name"
        prov_ok=0
    fi
    if [ -f /usr/share/applications/$name.desktop ] && \
       grep "^Name=HYBRID - $name" /usr/share/applications/$name.desktop >/dev/null 2>&1 && \
       grep "^Exec=$BIN/$name" /usr/share/applications/$name.desktop >/dev/null 2>&1; then \
        :; else
        echo "REUNIX_MATE_HYBRID_DESKTOP_FAIL $name"
        prov_ok=0
    fi
done
for f in ORIGINAL-ed.desktop ORIGINAL-vi.desktop ORIGINAL-sh.desktop \
         MODERN-mate-terminal.desktop MODERN-pluma.desktop MODERN-caja.desktop; do
    if [ -f /usr/share/applications/$f ]; then :; else
        echo "REUNIX_MATE_HYBRID_PROVENANCE_FILE_MISSING $f"
        prov_ok=0
    fi
done
if [ "$prov_ok" = 1 ]; then echo REUNIX_MATE_HYBRID_PROVENANCE_OK; fi
echo REUNIX_MATE_HYBRID_TOOLS_BEGIN
mkdir -p /tmp/hybridtest
cd /tmp/hybridtest
echo gui-probe > /tmp/hybridtest/hybrid-gui-probe.txt
REUNIX_MATE_AUTORUN_MS=1500 REUNIX_MATE_AUTOCLOSE_MS=20000 \
    $BIN/UFiles > /tmp/gui.out 2>/tmp/gui.err &
guipid=$!
sleep 2
if kill -0 $guipid 2>/dev/null; then
    echo REUNIX_MATE_HYBRID_WINDOW_LAUNCHED
else
    echo REUNIX_MATE_HYBRID_WINDOW_DIED
fi
n=0
while [ $n -lt 20 ]; do
    if grep 'REUNIX_MATE_HYBRID_WINDOW_PAINTED' /tmp/gui.out >/dev/null 2>&1; then
        break
    fi
    sleep 1
    n=`expr $n + 1`
done
sleep 3
echo CAPTURE_HYBRID_SCREEN
wait $guipid
if grep 'hybrid-gui-probe.txt' /tmp/gui.out >/dev/null 2>&1; then
    echo REUNIX_MATE_HYBRID_WINDOW_OUTPUT_OK
else
    echo REUNIX_MATE_HYBRID_WINDOW_OUTPUT_FAIL
    sed 's/^/REUNIX_DIAG_GUI_OUT: /' /tmp/gui.out | sed -n '1,10p'
    sed 's/^/REUNIX_DIAG_GUI_ERR: /' /tmp/gui.err | sed -n '1,10p'
fi

cd /tmp/hybridtest || exit 1
echo probe data > /tmp/hybridtest/file.txt
if $BIN/UFiles --cli list /tmp/hybridtest 2>&1 | grep 'file.txt' >/dev/null 2>&1; then
    echo REUNIX_MATE_HYBRID_UFILES_OK
fi
if $BIN/UFiles --cli tar /tmp/hybridtest/file.txt /tmp/hybridtest/out.tar >/tmp/tar.out 2>&1 && \
   [ -s /tmp/hybridtest/out.tar ]; then
    echo REUNIX_MATE_HYBRID_UFILES_TAR_OK
fi
$BIN/UNote --cli add /tmp/hybridtest/notes "guest note unique" >/tmp/note.out 2>&1 &
np=$!
sleep 4
if kill -0 $np 2>/dev/null; then
    echo REUNIX_MATE_HYBRID_UNOTE_HANG
    kill -9 $np
elif grep 'guest note unique' /tmp/hybridtest/notes >/dev/null 2>&1; then
    echo REUNIX_MATE_HYBRID_UNOTE_OK
else
    sed 's/^/REUNIX_DIAG_NOTE: /' /tmp/note.out | sed -n '1,5p'
fi
$BIN/UEditor --cli save /tmp/hybridtest/edited "editor text" >/tmp/edit.out 2>&1 &
ep=$!
sleep 4
if kill -0 $ep 2>/dev/null; then
    echo REUNIX_MATE_HYBRID_UEDITOR_HANG
    kill -9 $ep
elif grep 'editor text' /tmp/hybridtest/edited >/dev/null 2>&1; then
    echo REUNIX_MATE_HYBRID_UEDITOR_OK
else
    sed 's/^/REUNIX_DIAG_EDIT: /' /tmp/edit.out | sed -n '1,5p'
fi
$BIN/UCalculator --cli eval "2 3 +" >/tmp/calc.out 2>&1
if grep '^5' /tmp/calc.out >/dev/null 2>&1; then
    echo REUNIX_MATE_HYBRID_UCALCULATOR_OK
else
    sed 's/^/REUNIX_DIAG_CALC: /' /tmp/calc.out | sed -n '1,5p'
fi
$BIN/UDrive --cli drives >/tmp/drv.out 2>&1
if grep '/' /tmp/drv.out >/dev/null 2>&1; then
    echo REUNIX_MATE_HYBRID_UDRIVE_OK
else
    sed 's/^/REUNIX_DIAG_DRV: /' /tmp/drv.out | sed -n '1,5p'
fi

echo W3_S4_RC=0
RUNEOF

cp "$FONTS/DejaVuSans.ttf" "$PARTS/f_ttf"
cp "$FONTS/fonts.conf" "$PARTS/f_fonts"
set -- --upload "$PARTS/run-mate-hybrid.sh=rm.sh" \
       --upload "$PARTS/f_xorg=f_xorg" --upload "$PARTS/f_catbig=f_catbig" \
       --upload "$PARTS/f_dbus=f_dbus" --upload "$PARTS/f_schemas=f_schemas" \
       --upload "$PARTS/f_ttf=f_ttf" --upload "$PARTS/f_fonts=f_fonts" \
       --screendump-on "CAPTURE_HYBRID_SCREEN=$SHOT"
si=1
for part in "$PARTS"/f_sess*; do set -- "$@" --upload "$part=f_sess$si"; si=$((si + 1)); done
for name in UNote UDrive UCalculator UTerminal UEditor; do
    set -- "$@" --upload "$PARTS/cli_$name=cli_$name"
done
ni=1
for part in "$PARTS"/ufiles_bin*; do
    set -- "$@" --upload "$part=ufiles_bin$ni"
    ni=$((ni + 1))
done
for part in "$PARTS"/*.desktop; do
    set -- "$@" --upload "$part=$(basename "$part")"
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

check_marker 'REUNIX_MATE_SESSION_ALIVE' REUNIX_MATE_SESSION_ALIVE
check_marker 'REUNIX_MATE_HYBRID_PROVENANCE_OK' REUNIX_MATE_HYBRID_PROVENANCE_OK
check_marker 'REUNIX_MATE_HYBRID_UFILES_OK' REUNIX_MATE_HYBRID_UFILES_OK
check_marker 'REUNIX_MATE_HYBRID_UFILES_TAR_OK' REUNIX_MATE_HYBRID_UFILES_TAR_OK
check_marker 'REUNIX_MATE_HYBRID_UNOTE_OK' REUNIX_MATE_HYBRID_UNOTE_OK
check_marker 'REUNIX_MATE_HYBRID_UEDITOR_OK' REUNIX_MATE_HYBRID_UEDITOR_OK
check_marker 'REUNIX_MATE_HYBRID_UCALCULATOR_OK' REUNIX_MATE_HYBRID_UCALCULATOR_OK
check_marker 'REUNIX_MATE_HYBRID_UDRIVE_OK' REUNIX_MATE_HYBRID_UDRIVE_OK
check_marker 'REUNIX_MATE_HYBRID_WINDOW_LAUNCHED' REUNIX_MATE_HYBRID_WINDOW_LAUNCHED
check_marker 'REUNIX_MATE_HYBRID_WINDOW_OUTPUT_OK' REUNIX_MATE_HYBRID_WINDOW_OUTPUT_OK
check_marker 'SCREENDUMP .*mate-hybrid.png' SCREENDUMP-mate-hybrid.png
check_marker 'W3_S4_RC=0' W3_S4_RC=0

rm -f "${SHOT%.png}.ppm"
if [ ! -s "$SHOT" ]; then
    echo "FAIL screenshot missing: $SHOT" >&2
    RC=1
fi
if [ "$RC" != 0 ]; then
    tail -120 "$log" >&2
fi
exit "$RC"
