#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Boot a private UnixWare 1.0 (AT&T SVR4.2) guest, install the MATE
# appearance set and compiled GSettings schemas, start Xorg and the
# GSettings-to-XSETTINGS bridge, then prove that g_settings_set/get works
# through the default GLib keyfile backend and that GtkSettings/GtkIconTheme
# apply the Menta theme and menta icon theme from GSettings (issue #573).
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="${REUNIX_SVR4_OUT:-$ROOT/build-x86/svr4}"
FONTS="$ROOT/tools/sysv/fonts"
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-mate-gsettings}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-mate-gsettings}"
PARTS="$WORK/parts"
RAM="${REUNIX_SVR4_RAM:-320}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4774}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26714}"
log="$WORK/mate-gsettings.log"
RC=0

if [ ! -f "$OUT/Xorg" ] || [ ! -f "$OUT/catbig" ]; then
    sh "$ROOT/tools/w3/build-svr4-x11.sh" >&2
fi
if [ ! -f "$OUT/mate-appearance-probe" ] || \
        [ ! -f "$OUT/reunix-settings-bridge" ] || \
        [ ! -f "$OUT/appearance/usr/share/glib-2.0/schemas/gschemas.compiled" ]; then
    sh "$ROOT/tools/sysv/mate/build-appearance.sh" all >&2
fi

for f in Xorg mate-appearance-probe reunix-settings-bridge; do
    if [ ! -f "$OUT/$f" ]; then
        echo "FAIL $f: $OUT/$f not built" >&2
        exit 1
    fi
done
if [ ! -f "$OUT/appearance/usr/share/icons/mate/24x24/places/start-here.png" ] || \
        [ ! -f "$OUT/appearance/usr/share/themes/Menta/gtk-3.0/gtk.css" ] || \
        [ ! -f "$OUT/appearance/usr/share/backgrounds/reunix/Flow.png" ]; then
    echo "FAIL appearance assets: $OUT/appearance not staged" >&2
    exit 1
fi
for f in DejaVuSans.ttf fonts.conf; do
    if [ ! -f "$FONTS/$f" ]; then
        echo "FAIL font: $FONTS/$f missing" >&2
        exit 1
    fi
done

mkdir -p "$WORK" "$TFTP"
rm -rf "$PARTS"
mkdir -p "$PARTS/extra/usr/bin"
pad_tar() {
    size=$(wc -c < "$1" | awk '{print $1}')
    rem=$((size % 10240))
    if [ "$rem" -ne 0 ]; then
        dd if=/dev/zero bs=1 count=$((10240 - rem)) >> "$1" 2>/dev/null
    fi
}
COPYFILE_DISABLE=1 tar --format=ustar --no-xattrs -cf "$PARTS/appearance.tar" \
    -C "$OUT/appearance" \
    --exclude 'usr/share/icons/mate/scalable' \
    --exclude 'usr/share/icons/mate/scalable-up-to-32' \
    --exclude 'usr/share/icons/mate/256x256' \
    --exclude 'usr/share/icons/mate/96x96' \
    --exclude 'usr/share/icons/mate/64x64' \
    --exclude 'usr/share/icons/mate/8x8' \
    usr etc
pad_tar "$PARTS/appearance.tar"
split -b 6000000 "$PARTS/appearance.tar" "$PARTS/app.part"
rm -f "$PARTS/appearance.tar"

cp "$OUT/Xorg" "$PARTS/extra/X"
cp "$OUT/reunix-settings-bridge" "$PARTS/extra/b"
cp "$OUT/mate-appearance-probe" "$PARTS/extra/usr/bin/mate-appearance-probe"
cp "$FONTS/fonts.conf" "$PARTS/extra/f.conf"
cp "$FONTS/DejaVuSans.ttf" "$PARTS/extra/f.ttf"
COPYFILE_DISABLE=1 tar --format=ustar --no-xattrs -cf "$PARTS/extra.tar" -C "$PARTS/extra" .
pad_tar "$PARTS/extra.tar"
split -b 6000000 "$PARTS/extra.tar" "$PARTS/extra.part"
rm -f "$PARTS/extra.tar"

cat > "$PARTS/run-mate-gsettings.sh" <<'RUNEOF'
mkdir -p /usr/bin /usr/share/fonts/reunix /etc/fonts /tmp/fonts-cache \
         /usr/share/glib-2.0/schemas /usr/share/icons /usr/share/themes \
         /usr/share/backgrounds /tmp /work
ulimit -f 32768
cat /a* > /tmp/appearance.tar
cat /h* > /tmp/extra.tar
cd /
tar xf /tmp/appearance.tar 2>/dev/null
tar xf /tmp/extra.tar 2>/dev/null
rm -f /tmp/appearance.tar /tmp/extra.tar
chmod +x /X /b /usr/bin/mate-appearance-probe
cp /f.ttf /usr/share/fonts/reunix/DejaVuSans.ttf
cp /f.conf /etc/fonts/fonts.conf
ulimit -d unlimited
ulimit -v 700000
ulimit -m unlimited
DISPLAY=:0; export DISPLAY
XDG_DATA_DIRS=/usr/share; export XDG_DATA_DIRS
XDG_CONFIG_DIRS=/etc/xdg; export XDG_CONFIG_DIRS
GSETTINGS_SCHEMA_DIR=/usr/share/glib-2.0/schemas; export GSETTINGS_SCHEMA_DIR
HOME=/tmp; export HOME
XDG_CONFIG_HOME=/tmp/.config; export XDG_CONFIG_HOME
XDG_CURRENT_DESKTOP=MATE; export XDG_CURRENT_DESKTOP
for f in /usr/share/icons/hicolor/index.theme \
         /usr/share/icons/mate/index.theme \
         /usr/share/icons/mate/24x24/places/start-here.png \
         /usr/share/icons/menta/index.theme \
         /usr/share/themes/Menta/gtk-3.0/gtk.css \
         /usr/share/backgrounds/reunix/Flow.png \
         /usr/share/glib-2.0/schemas/gschemas.compiled; do
    if [ -f "$f" ]; then
        echo "REUNIX_APPEARANCE_FILE $f"
    else
        echo "REUNIX_APPEARANCE_MISSING $f"
    fi
done
/X > /tmp/xorg.log 2>&1 &
xorg_pid=$!
sleep 2
/b > /tmp/bridge.log 2>&1 &
bridge_pid=$!
sleep 1
if kill -0 $bridge_pid 2>/dev/null; then echo REUNIX_SETTINGS_BRIDGE_ALIVE; else echo REUNIX_SETTINGS_BRIDGE_DIED; cat /tmp/bridge.log; fi
if kill -0 $xorg_pid 2>/dev/null; then echo REUNIX_XORG_ALIVE; else echo REUNIX_XORG_DIED; cat /tmp/xorg.log; fi
/usr/bin/mate-appearance-probe
echo REUNIX_APPEARANCE_PROBE_RC=$?
if [ -f /tmp/.config/glib-2.0/settings/keyfile ]; then
    echo REUNIX_GSETTINGS_KEYFILE_PRESENT
else
    echo REUNIX_GSETTINGS_KEYFILE_MISSING
fi
echo REUNIX_BRIDGE_LOG_BEGIN
sed 's/^/REUNIX_BRIDGE_LOG: /' /tmp/bridge.log
echo REUNIX_BRIDGE_LOG_END
echo W3_S4_RC=0
RUNEOF

set -- --upload "$PARTS/run-mate-gsettings.sh=rm.sh"
ai=1
for part in "$PARTS"/app.part*; do set -- "$@" --upload "$part=a$ai"; ai=$((ai + 1)); done
hi=1
for part in "$PARTS"/extra.part*; do set -- "$@" --upload "$part=h$hi"; hi=$((hi + 1)); done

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

check_marker 'REUNIX_APPEARANCE_FILE /usr/share/icons/menta/index.theme' GSETTINGS-menta-index
check_marker 'REUNIX_APPEARANCE_FILE /usr/share/themes/Menta/gtk-3.0/gtk.css' GSETTINGS-theme-file
check_marker 'REUNIX_APPEARANCE_FILE /usr/share/glib-2.0/schemas/gschemas.compiled' GSETTINGS-schemas
if grep -q 'REUNIX_APPEARANCE_MISSING' "$log"; then
    echo "FAIL GSETTINGS-missing-file" >&2
    RC=1
else
    echo "PASS GSETTINGS-no-missing-file"
fi
check_marker 'REUNIX_XORG_ALIVE' GSETTINGS-xorg-alive
check_marker 'REUNIX_SETTINGS_BRIDGE_ALIVE' GSETTINGS-bridge-alive
check_marker 'REUNIX_APPEARANCE_BACKEND env=\(unset\) type=GKeyfileSettingsBackend' GSETTINGS-backend-keyfile
check_marker 'REUNIX_APPEARANCE_GSETTINGS_OK' GSETTINGS-defaults
check_marker 'REUNIX_APPEARANCE_SET keyfile=.* exists=1 value=DejaVu Sans 11' GSETTINGS-set-persists
check_marker 'REUNIX_APPEARANCE_SET_RESTORE value=DejaVu Sans 10' GSETTINGS-set-restore
check_marker 'REUNIX_APPEARANCE_SET_OK' GSETTINGS-set-get
check_marker 'REUNIX_APPEARANCE_GTK_THEME theme=Menta icon-theme=menta' GSETTINGS-gtk-theme-applied
check_marker 'REUNIX_APPEARANCE_GTK_ICON name=start-here loaded=1' GSETTINGS-gtk-icon-applied
check_marker 'REUNIX_APPEARANCE_ICON name=start-here file=/usr/share/icons/.* exists=1' GSETTINGS-icon-resolves
check_marker 'REUNIX_APPEARANCE_THEME name=Menta .*loaded=1' GSETTINGS-theme-resolves
check_marker 'REUNIX_APPEARANCE_OK' GSETTINGS-probe-ok
check_marker 'REUNIX_APPEARANCE_PROBE_RC=0' GSETTINGS-probe-rc
check_marker 'REUNIX_GSETTINGS_KEYFILE_PRESENT' GSETTINGS-keyfile-present
check_marker 'W3_S4_RC=0' W3_S4_RC=0

if [ "$RC" != 0 ]; then
    tail -80 "$log" >&2
fi
exit "$RC"
