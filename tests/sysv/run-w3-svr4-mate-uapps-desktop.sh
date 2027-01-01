#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Guest acceptance for the HYBRID U applications launched from the MATE
# session in the UnixWare 1.0 (AT&T SVR4.2) guest: every app is started from
# its /usr/share/applications/<Name>.desktop Exec line in the MATE session
# environment (Menta GTK theme + menta icon theme through the settings
# bridge), its window shows the original AT&T System V tool output, and
# UTerminal runs the guest's /bin/sh with QEMU keyboard input reaching it.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="${REUNIX_SVR4_OUT:-$ROOT/build-x86/svr4}"
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-mate-uapps-desktop}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-mate-uapps-desktop}"
PARTS="$WORK/parts"
SHOTS="$WORK/shots"
DESKTOP="$ROOT/tools/sysv/mate/apps/desktop"
FONTS="$ROOT/tools/sysv/fonts"
KEYFILE="$ROOT/tools/sysv/mate/keyfile/00-reunix-mate-appearance.keyfile"
RAM="${REUNIX_SVR4_RAM:-384}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4780}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26720}"
log="$WORK/mate-uapps-desktop.log"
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
APPEARANCE="$OUT/appearance"
if [ ! -f "$APPEARANCE/usr/share/themes/Menta/gtk-3.0/gtk.css" ] || \
   [ ! -f "$APPEARANCE/usr/share/glib-2.0/schemas/gschemas.compiled" ]; then
    sh "$ROOT/tools/sysv/mate/build-appearance.sh" all >&2
fi
if [ ! -f "$OUT/reunix-settings-bridge" ]; then
    sh "$ROOT/tools/sysv/mate/build-appearance.sh" bridge >&2
fi
if [ ! -f "$OUT/marco" ] || [ ! -f "$OUT/mate-session" ]; then
    sh "$ROOT/tools/sysv/mate/build-mate.sh" session >&2
fi
for f in Xorg catbig reunix-settings-bridge marco; do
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
for f in DejaVuSans.ttf DejaVuSansMono.ttf fonts.conf; do
    if [ ! -f "$FONTS/$f" ]; then
        echo "FAIL font: $FONTS/$f missing" >&2
        exit 1
    fi
done

mkdir -p "$WORK" "$TFTP" "$SHOTS"
rm -rf "$PARTS"
mkdir -p "$PARTS/tree/usr/share/themes" "$PARTS/tree/usr/share/icons/mate" \
    "$PARTS/tree/usr/share/icons/menta" "$PARTS/tree/usr/share/icons/hicolor" \
    "$PARTS/tree/usr/share/applications" "$PARTS/tree/usr/share/fonts/reunix" \
    "$PARTS/tree/etc/fonts" "$PARTS/tree/etc/glib-2.0/settings" \
    "$PARTS/tree/usr/share/glib-2.0/schemas" \
    "$PARTS/tree/tmp/matehome/.config/gtk-3.0"

cp -R "$APPEARANCE/usr/share/themes/Menta" "$PARTS/tree/usr/share/themes/"
cp "$APPEARANCE/usr/share/icons/mate/index.theme" \
   "$PARTS/tree/usr/share/icons/mate/"
cp "$APPEARANCE/usr/share/icons/menta/index.theme" \
   "$PARTS/tree/usr/share/icons/menta/"
cp "$APPEARANCE/usr/share/icons/hicolor/index.theme" \
   "$PARTS/tree/usr/share/icons/hicolor/"
for size in 16x16 22x22 24x24 32x32 48x48; do
    for sub in apps devices; do
        mkdir -p "$PARTS/tree/usr/share/icons/mate/$size/$sub"
        for icon in accessories-text-editor accessories-calculator \
                    utilities-terminal drive-harddisk system-file-manager; do
            src="$APPEARANCE/usr/share/icons/mate/$size/$sub/$icon.png"
            [ -f "$src" ] && cp "$src" \
                "$PARTS/tree/usr/share/icons/mate/$size/$sub/"
        done
    done
done
cp "$FONTS/DejaVuSans.ttf" "$FONTS/DejaVuSansMono.ttf" \
   "$PARTS/tree/usr/share/fonts/reunix/"
cp "$FONTS/fonts.conf" "$PARTS/tree/etc/fonts/"
cp "$KEYFILE" "$PARTS/tree/etc/glib-2.0/settings/defaults"
cp "$APPEARANCE/usr/share/glib-2.0/schemas/gschemas.compiled" \
   "$PARTS/tree/usr/share/glib-2.0/schemas/"
for f in "$DESKTOP"/U*.desktop "$DESKTOP"/ORIGINAL-*.desktop; do
    cp "$f" "$PARTS/tree/usr/share/applications/"
done
cat > "$PARTS/tree/tmp/matehome/.config/gtk-3.0/settings.ini" <<'GTKEOF'
[Settings]
gtk-theme-name=Menta
gtk-icon-theme-name=menta
gtk-font-name=DejaVu Sans 10
gtk-enable-animations=0
gtk-button-images=1
gtk-menu-images=1
gtk-toolbar-style=GTK_TOOLBAR_ICONS
GTKEOF
(cd "$PARTS/tree" && COPYFILE_DISABLE=1 tar --format ustar -czf \
    "$PARTS/assets.tar.gz" .)

gzip -9 -c "$OUT/Xorg" > "$PARTS/xorg.gz"
gzip -9 -c "$OUT/reunix-settings-bridge" > "$PARTS/bridge.gz"
gzip -9 -c "$OUT/marco" > "$PARTS/marco.gz"
for name in $UAPPS; do
    gzip -9 -c "$OUT/$name" > "$PARTS/app_$name.gz"
done

cat > "$PARTS/run.sh" <<'GUESTEOF'
ulimit -f 65536
ulimit -d unlimited
ulimit -v 700000
ulimit -n 256
ps -ef > /tmp/ps.out
while read uid pid ppid c stime tty time cmd; do
  case "$cmd" in
    */Xorg*|/usr/X/bin/X*|/usr/X/bin/xdm*|*reunix-mate*|*reunix-wall*|*reunix-settings*|*dbus-daemon*|*mate-session*|*mate-panel*|*caja*|*marco*) kill -9 $pid 2>/dev/null ;;
    *nfsd*|*biod*|*rpcbind*|*lockd*|*statd*|*mountd*|*pcnfsd*|*sprayd*|*bootparamd*|*rusersd*|*rwalld*|*in.routed*|*inetd*) kill -9 $pid 2>/dev/null ;;
  esac
done < /tmp/ps.out
sleep 1
mkdir -p /usr/local/mate/bin /usr/bin /usr/share/applications /usr/share/fonts/reunix /etc/fonts /tmp/matehome/.config/gtk-3.0 /tmp/fonts-cache
cd /; cat /assets.tar.gz | /usr/bin/gzip -dc | /usr/bin/tar xf - 2>/dev/null
for n in UNote UDrive UCalculator UTerminal UFiles UEditor; do
  rm -f /usr/local/mate/bin/$n /usr/bin/$n
  cat /app_$n.gz | /usr/bin/gzip -dc > /usr/local/mate/bin/$n
  chmod 755 /usr/local/mate/bin/$n
  ln -s /usr/local/mate/bin/$n /usr/bin/$n
done
cat /xorg.gz | /usr/bin/gzip -dc > /tmp/xorg
cat /bridge.gz | /usr/bin/gzip -dc > /tmp/bridge
chmod 755 /tmp/xorg /tmp/bridge
mkdir -p /usr/local/mate/bin
cat /marco.gz | /usr/bin/gzip -dc > /usr/local/mate/bin/marco
chmod 755 /usr/local/mate/bin/marco
echo "INSTALL_DONE"
DISPLAY=:0; export DISPLAY
HOME=/tmp/matehome; export HOME
XDG_CONFIG_HOME=/tmp/matehome/.config; export XDG_CONFIG_HOME
XDG_DATA_DIRS=/usr/share:/usr/local/share; export XDG_DATA_DIRS
XDG_CONFIG_DIRS=/etc/xdg; export XDG_CONFIG_DIRS
XDG_CURRENT_DESKTOP=MATE; export XDG_CURRENT_DESKTOP
GSETTINGS_SCHEMA_DIR=/usr/share/glib-2.0/schemas; export GSETTINGS_SCHEMA_DIR
GSETTINGS_BACKEND=keyfile; export GSETTINGS_BACKEND
GDK_BACKEND=x11; export GDK_BACKEND
LANG=C; export LANG

start_session() {
  rm -f /tmp/xorg.log /tmp/bridge.log
  /tmp/xorg > /tmp/xorg.log 2>&1 &
  xpid=$!
  n=0
  while [ $n -lt 20 ]; do
    if grep REUNIX_XORG_READY /tmp/xorg.log >/dev/null 2>&1; then break; fi
    sleep 1
    n=`expr $n + 1`
  done
  /tmp/bridge > /tmp/bridge.log 2>&1 &
  bpid=$!
  sleep 2
  /usr/local/mate/bin/marco > /tmp/marco.log 2>&1 &
  mpid=$!
  sleep 2
}
stop_session() {
  kill -9 $mpid $bpid $xpid 2>/dev/null
  sleep 2
}
launch_app() {
  name=$1
  arg=$2
  cmd=`sed -n 's/^Exec=//p' /usr/share/applications/$name.desktop`
  echo "EXEC_$name=$cmd"
  attempt=0
  while [ $attempt -lt 2 ]; do
    $cmd $arg > /tmp/$name.out 2>/tmp/$name.err &
    pid=$!
    n=0
    while [ $n -lt 90 ]; do
      if grep REUNIX_MATE_HYBRID_WINDOW_PAINTED /tmp/$name.out >/dev/null 2>&1; then break; fi
      sleep 1
      n=`expr $n + 1`
    done
    if grep REUNIX_MATE_HYBRID_WINDOW_PAINTED /tmp/$name.out >/dev/null 2>&1; then break; fi
    kill $pid 2>/dev/null
    wait $pid 2>/dev/null
    attempt=`expr $attempt + 1`
    sleep 3
  done
  sleep 3
  echo "CAPTURE_$name"
  sleep 2
  sed 's/^/OUT: /' /tmp/$name.out | sed -n '1,25p'
  sed 's/^/ERR: /' /tmp/$name.err | sed -n '1,3p'
  if grep 'REUNIX_MATE_HYBRID_THEME=Menta' /tmp/$name.out >/dev/null 2>&1 && \
     grep 'REUNIX_MATE_HYBRID_ICON_THEME=menta' /tmp/$name.out >/dev/null 2>&1 && \
     grep 'REUNIX_MATE_HYBRID_ICON=.* FOUND' /tmp/$name.out >/dev/null 2>&1 && \
     grep 'REUNIX_MATE_HYBRID_WINDOW_PAINTED' /tmp/$name.out >/dev/null 2>&1; then
    echo "REUNIX_UAPP_DESKTOP_OK $name"
  fi
  kill $pid 2>/dev/null
  wait $pid 2>/dev/null
}

echo note-line-one > /tmp/reunix-notes.txt
echo edited-file-line > /tmp/reunix-edit.txt

start_session
launch_app UFiles /tmp
if grep 'UFiles.err' /tmp/UFiles.out >/dev/null 2>&1; then
  echo REUNIX_UAPP_OUTPUT_OK UFiles
fi
launch_app UNote
if grep 'note-line-one' /tmp/UNote.out >/dev/null 2>&1; then
  echo REUNIX_UAPP_OUTPUT_OK UNote
fi
launch_app UCalculator
if grep '^5$' /tmp/UCalculator.out >/dev/null 2>&1; then
  echo REUNIX_UAPP_OUTPUT_OK UCalculator
fi
launch_app UDrive
if grep 'blocks' /tmp/UDrive.out >/dev/null 2>&1; then
  echo REUNIX_UAPP_OUTPUT_OK UDrive
fi
launch_app UEditor
if grep 'edited-file-line' /tmp/UEditor.out >/dev/null 2>&1; then
  echo REUNIX_UAPP_OUTPUT_OK UEditor
fi

cmd=`sed -n 's/^Exec=//p' /usr/share/applications/UTerminal.desktop`
echo "EXEC_UTerminal=$cmd"
$cmd > /tmp/UTerminal.out 2>/tmp/UTerminal.err &
tpid=$!
n=0
while [ $n -lt 120 ]; do
  if grep REUNIX_MATE_HYBRID_WINDOW_PAINTED /tmp/UTerminal.out >/dev/null 2>&1; then break; fi
  sleep 1
  n=`expr $n + 1`
done
sleep 2
echo "CAPTURE_UTerminal"
sleep 2
rm -f /tmp/k
echo SEND_TERM_KEYS
sleep 22
if [ ! -f /tmp/k ]; then
  echo SEND_TERM_KEYS_2
  sleep 22
fi
if [ -f /tmp/k ]; then
  echo "REUNIX_UTERMINAL_KEYBOARD_OK"
else
  echo UTERM_KEYBOARD_MISSING
fi
sed 's/^/OUT: /' /tmp/UTerminal.out | sed -n '1,15p'
sed 's/^/ERR: /' /tmp/UTerminal.err | sed -n '1,3p'
if grep 'REUNIX_MATE_HYBRID_THEME=Menta' /tmp/UTerminal.out >/dev/null 2>&1 && \
   grep 'REUNIX_MATE_HYBRID_ICON_THEME=menta' /tmp/UTerminal.out >/dev/null 2>&1 && \
   grep 'REUNIX_MATE_HYBRID_ICON=.* FOUND' /tmp/UTerminal.out >/dev/null 2>&1 && \
   grep 'REUNIX_MATE_UTERMINAL_SHELL=/bin/sh' /tmp/UTerminal.out >/dev/null 2>&1 && \
   grep 'REUNIX_MATE_HYBRID_WINDOW_PAINTED' /tmp/UTerminal.out >/dev/null 2>&1; then
  echo "REUNIX_UAPP_DESKTOP_OK UTerminal"
fi
echo "CAPTURE_TERMINAL_AFTER"
sleep 2
kill $tpid 2>/dev/null
stop_session
echo W3_S4_RC=0
GUESTEOF

set -- --upload "$PARTS/run.sh=run.sh" \
       --upload "$PARTS/xorg.gz=xorg.gz" \
       --upload "$PARTS/bridge.gz=bridge.gz" \
       --upload "$PARTS/assets.tar.gz=assets.tar.gz" \
       --upload "$PARTS/marco.gz=marco.gz"
for name in $UAPPS; do
    set -- "$@" --upload "$PARTS/app_$name.gz=app_$name.gz"
done

export REUNIX_LOGIN_TIMEOUT="${REUNIX_LOGIN_TIMEOUT:-400}"
if python3 "$ROOT/tests/sysv/mate-uapps-desktop-probe.py" \
        --tftp "$TFTP" --work "$WORK/guest" --mon-port "$MON_PORT" \
        --tel-port "$TELNET_PORT" --ram "$RAM" \
        --shot-dir "$SHOTS" \
        --keys-after 'SEND_TERM_KEYS=t,o,u,c,h,spc,slash,t,m,p,slash,k,ret' \
        --keys-after 'SEND_TERM_KEYS_2=t,o,u,c,h,spc,slash,t,m,p,slash,k,ret' \
        "$@" --command "sh /run.sh; echo W3_S4_RC=\$?" \
        --timeout "${REUNIX_PROBE_CMD_TIMEOUT:-1200}" > "$log" 2>&1; then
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
for name in $UAPPS; do
    check_marker "REUNIX_UAPP_DESKTOP_OK $name" "REUNIX_UAPP_DESKTOP_$name"
done
for name in UFiles UNote UCalculator UDrive UEditor; do
    check_marker "REUNIX_UAPP_OUTPUT_OK $name" "REUNIX_UAPP_OUTPUT_$name"
done
check_marker 'REUNIX_UTERMINAL_KEYBOARD_OK' REUNIX_UTERMINAL_KEYBOARD_OK
check_marker 'W3_S4_RC=0' W3_S4_RC=0

rm -rf "$WORK/guest"
if [ "$RC" != 0 ]; then
    tail -120 "$log" >&2
fi
exit "$RC"
