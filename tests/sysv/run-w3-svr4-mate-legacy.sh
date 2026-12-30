#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Run the legacy MATE 1.10 desktop stack (mate-session-manager 1.10.3 +
# mate-panel 1.10.1 + marco 1.10.3 + caja 1.10.4 + mate-settings-daemon 1.10.3,
# static 32-bit builds over dbus-glib without GDBus) over the ReUnix X11
# server in a private UnixWare 1.0 guest, and capture the screen.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="$ROOT/build-x86/svr4"
FONTS="$ROOT/tools/sysv/fonts"
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-mate-legacy}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-mate-legacy}"
PARTS="$WORK/parts"
SHOT="$ROOT/docs/screenshots/mate-legacy.png"
RAM="${REUNIX_SVR4_RAM:-320}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4781}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26721}"
log="$WORK/mate-legacy.log"
RC=0

if [ ! -f "$OUT/Xorg" ] || [ ! -f "$OUT/catbig" ]; then
    sh "$ROOT/tools/w3/build-svr4-x11.sh" >&2
fi
if [ ! -f "$OUT/mate-legacy-marco" ]; then
    sh "$ROOT/tools/sysv/mate/build-mate-legacy.sh" all >&2
fi

for f in Xorg dbus-daemon catbig mate-legacy-marco mate-legacy-session \
        mate-legacy-panel mate-legacy-caja mate-legacy-settings-daemon \
        mate-legacy-gschemas.compiled mate-legacy-theme.xml; do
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

mkdir -p "$WORK" "$TFTP" "$ROOT/docs/screenshots"
rm -rf "$PARTS"
mkdir -p "$PARTS"
stage_binary() {
    name="$1"
    part="$2"
    src="$OUT/mate-legacy-$name"
    dst="$PARTS/$name.bin"
    if command -v llvm-strip > /dev/null 2>&1; then
        llvm-strip -o "$dst" "$src" 2>/dev/null || cp "$src" "$dst"
    else
        cp "$src" "$dst"
    fi
    split -b 6000000 "$dst" "$PARTS/$part.part"
    rm -f "$dst"
}
stage_binary marco marco
stage_binary session mate-session
stage_binary panel mate-panel
stage_binary caja caja
stage_binary settings-daemon mate-settings-daemon

cat > "$PARTS/run-mate-legacy.sh" <<'RUNEOF'
mkdir -p /usr/bin /usr/libexec /usr/share/fonts/reunix /etc/fonts /tmp/fonts-cache \
         /usr/share/glib-2.0/schemas /usr/share/themes/Splint/metacity-1 \
         /usr/share/applications /etc/xdg/autostart /usr/share/mate/autostart \
         /tmp/.config/autostart /tmp
cp /f.ttf /usr/share/fonts/reunix/DejaVuSans.ttf
cp /f.conf /etc/fonts/fonts.conf
cp /gs /usr/share/glib-2.0/schemas/gschemas.compiled
cp /t /usr/share/themes/Splint/metacity-1/metacity-theme-1.xml
cat > /usr/bin/marco-run <<'EOF'
#!/sbin/sh
exec /usr/bin/marco > /tmp/marco.log 2>&1
EOF
cat > /usr/bin/mate-panel-run <<'EOF'
#!/sbin/sh
exec /usr/bin/mate-panel > /tmp/panel.log 2>&1
EOF
cat > /usr/bin/caja-run <<'EOF'
#!/sbin/sh
exec /usr/bin/caja > /tmp/caja.log 2>&1
EOF
cat > /usr/bin/msd-run <<'EOF'
#!/sbin/sh
exec /usr/libexec/mate-settings-daemon > /tmp/msd.log 2>&1
EOF
chmod 755 /usr/bin/marco-run /usr/bin/mate-panel-run /usr/bin/caja-run /usr/bin/msd-run
cat > /etc/xdg/autostart/marco.desktop <<'EOF'
[Desktop Entry]
Type=Application
Name=Marco
Exec=/usr/bin/marco-run
X-MATE-Autostart-Phase=WindowManager
X-MATE-Provides=windowmanager
X-MATE-Autostart-Notify=true
EOF
cat > /etc/xdg/autostart/mate-panel.desktop <<'EOF'
[Desktop Entry]
Type=Application
Name=Panel
Exec=/usr/bin/mate-panel-run
X-MATE-AutoRestart=true
X-MATE-Autostart-Phase=Panel
X-MATE-Provides=panel
X-MATE-Autostart-Notify=true
EOF
cat > /etc/xdg/autostart/caja.desktop <<'EOF'
[Desktop Entry]
Type=Application
Name=Caja
Exec=/usr/bin/caja-run
NoDisplay=true
X-MATE-Autostart-Phase=Desktop
X-MATE-Autostart-Notify=true
X-MATE-AutoRestart=true
EOF
cat > /etc/xdg/autostart/mate-settings-daemon.desktop <<'EOF'
[Desktop Entry]
Type=Application
Name=MATE Settings Daemon
Exec=/usr/bin/msd-run
NoDisplay=true
X-MATE-Autostart-Phase=Initialization
EOF
cp /etc/xdg/autostart/*.desktop /usr/share/mate/autostart/
cp /etc/xdg/autostart/*.desktop /tmp/.config/autostart/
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
ulimit -f 32768
ulimit -d unlimited
ulimit -v 700000
ulimit -m unlimited
mkdir -p /tmp/.ICE-unix 2>/dev/null || true
chmod 1777 /tmp/.ICE-unix 2>/dev/null || true
chmod 755 /X /cb /rm.sh 2>/dev/null || true
ps -e > /tmp/ps.out
while read uid pid ppid c stime tty time cmd; do
    case "$cmd" in
    /usr/X/bin/X*|/usr/X/bin/xdm*) kill -9 $pid ;;
    esac
done < /tmp/ps.out
sleep 1
sh /ml
sh /sl
sh /pl
cp /dd /usr/bin/dbus-daemon
chmod +x /usr/bin/dbus-daemon
sh /cl
sh /dl
DISPLAY=:0; export DISPLAY
XDG_DATA_DIRS=/usr/share; export XDG_DATA_DIRS
XDG_CONFIG_DIRS=/etc/xdg; export XDG_CONFIG_DIRS
GSETTINGS_SCHEMA_DIR=/usr/share/glib-2.0/schemas; export GSETTINGS_SCHEMA_DIR
GSETTINGS_BACKEND=memory; export GSETTINGS_BACKEND
HOME=/tmp; export HOME
XDG_CURRENT_DESKTOP=MATE; export XDG_CURRENT_DESKTOP
/X > /tmp/xorg.log 2>&1 &
xorg_pid=$!
sleep 2
/usr/bin/dbus-daemon --config-file=/tmp/session.conf --nofork > /tmp/dbus.log 2>&1 &
dbus_pid=$!
sleep 1
DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/reunix-bus
export DBUS_SESSION_BUS_ADDRESS
ls -l /etc/xdg/autostart | sed 's/^/REUNIX_AUTOSTART_FILE: /'
if kill -0 $dbus_pid 2>/dev/null; then echo REUNIX_DBUS_STARTED; else echo REUNIX_DBUS_DIED; cat /tmp/dbus.log; fi
/usr/bin/mate-session --debug > /tmp/session.log 2>&1 &
sess_pid=$!
sleep 5
echo REUNIX_MATE_LEGACY_SESSION_STARTED
: > /tmp/wait.cnt
while true; do
    ps -e > /tmp/ps2.out
    if awk 'index($0,"marco")>0{a=1} index($0,"mate-pan")>0{b=1} index($0,"caja")>0{c=1} index($0,"mate-set")>0{d=1} END{exit !(a&&b&&c&&d)}' /tmp/ps2.out; then
        break
    fi
    echo x >> /tmp/wait.cnt
    if [ `wc -l < /tmp/wait.cnt` -ge 100 ]; then
        break
    fi
    sleep 2
done
if kill -0 $sess_pid 2>/dev/null; then echo REUNIX_LEGACY_SESSION_ALIVE; else echo REUNIX_LEGACY_SESSION_DIED; fi
for p in marco mate-pan caja mate-set; do
    if awk -v p="$p" 'index($0, p) > 0 { f = 1 } END { exit !f }' /tmp/ps2.out; then
        echo "REUNIX_ALIVE_$p"
    else
        echo "REUNIX_DEAD_$p"
    fi
done
if [ -f /tmp/marco.log ]; then echo REUNIX_AUTOSTART_OK_MARCO; else echo REUNIX_AUTOSTART_MISSING_MARCO; fi
if [ -f /tmp/panel.log ]; then echo REUNIX_AUTOSTART_OK_PANEL; else echo REUNIX_AUTOSTART_MISSING_PANEL; fi
if [ -f /tmp/caja.log ]; then echo REUNIX_AUTOSTART_OK_CAJA; else echo REUNIX_AUTOSTART_MISSING_CAJA; fi
if [ -f /tmp/msd.log ]; then echo REUNIX_AUTOSTART_OK_MSD; else echo REUNIX_AUTOSTART_MISSING_MSD; fi
sed 's/^/REUNIX_PS: /' /tmp/ps2.out
echo REUNIX_MATE_LEGACY_LOG_BEGIN
sed 's/^/REUNIX_SESSION_LOG: /' /tmp/session.log
sed 's/^/REUNIX_DBUS_LOG: /' /tmp/dbus.log
sed 's/^/REUNIX_MARCO_LOG: /' /tmp/marco.log
sed 's/^/REUNIX_PANEL_LOG: /' /tmp/panel.log
sed 's/^/REUNIX_CAJA_LOG: /' /tmp/caja.log
sed 's/^/REUNIX_MSD_LOG: /' /tmp/msd.log
sed 's/^/REUNIX_XORG_LOG: /' /tmp/xorg.log
echo REUNIX_MATE_LEGACY_LOG_END
echo CAPTURE_MATE_LEGACY_SCREEN
sleep 4
echo W3_S4_RC=0
RUNEOF

set -- --upload "$OUT/Xorg=X" --upload "$PARTS/run-mate-legacy.sh=rm.sh" \
       --upload "$FONTS/fonts.conf=f.conf" --upload "$FONTS/DejaVuSans.ttf=f.ttf" \
       --upload "$OUT/catbig=cb" --upload "$OUT/mate-legacy-gschemas.compiled=gs" \
       --upload "$OUT/mate-legacy-theme.xml=t" --upload "$OUT/dbus-daemon=dd" \
       --screendump-on "CAPTURE_MATE_LEGACY_SCREEN=$SHOT"
for spec in "marco:m:ml:/usr/bin/marco" "mate-session:s:sl:/usr/bin/mate-session" "mate-panel:p:pl:/usr/bin/mate-panel" "caja:c:cl:/usr/bin/caja" "mate-settings-daemon:d:dl:/usr/libexec/mate-settings-daemon"; do
    prefix="${spec%%:*}"
    rest="${spec#*:}"
    remote="${rest%%:*}"
    rest="${rest#*:}"
    listname="${rest%%:*}"
    target="${rest#*:}"
    script="$PARTS/$listname.sh"
    printf 'cat' > "$script"
    i=1
    for part in "$PARTS/$prefix".part*; do
        name="$remote$i"
        set -- "$@" --upload "$part=$name"
        printf ' /%s' "$name" >> "$script"
        i=$((i + 1))
    done
    printf ' > %s\n' "$target" >> "$script"
    printf 'chmod +x %s\n' "$target" >> "$script"
    set -- "$@" --upload "$script=$listname"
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

check_marker 'REUNIX_DBUS_STARTED' REUNIX_DBUS_STARTED
check_marker 'REUNIX_MATE_LEGACY_SESSION_STARTED' REUNIX_MATE_LEGACY_SESSION_STARTED
check_marker 'REUNIX_LEGACY_SESSION_ALIVE' REUNIX_LEGACY_SESSION_ALIVE
check_marker 'REUNIX_ALIVE_marco' REUNIX_ALIVE_MARCO
check_marker 'REUNIX_ALIVE_mate-pan' REUNIX_ALIVE_PANEL
check_marker 'REUNIX_ALIVE_caja' REUNIX_ALIVE_CAJA
check_marker 'REUNIX_ALIVE_mate-set' REUNIX_ALIVE_MSD
check_marker 'REUNIX_AUTOSTART_OK_MARCO' REUNIX_AUTOSTART_OK_MARCO
check_marker 'REUNIX_AUTOSTART_OK_PANEL' REUNIX_AUTOSTART_OK_PANEL
check_marker 'REUNIX_AUTOSTART_OK_CAJA' REUNIX_AUTOSTART_OK_CAJA
check_marker 'REUNIX_AUTOSTART_OK_MSD' REUNIX_AUTOSTART_OK_MSD
check_marker 'SCREENDUMP .*mate-legacy.png' SCREENDUMP-mate-legacy
check_marker 'W3_S4_RC=0' W3_S4_RC=0

rm -f "${SHOT%.png}.ppm"
if [ ! -s "$SHOT" ]; then
    echo "FAIL screenshot missing: $SHOT" >&2
    RC=1
fi
if [ "$RC" != 0 ]; then
    tail -60 "$log" >&2
fi
exit "$RC"
