#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Build the ReUnix System V MATE desktop image (AT&T SVR4.2 / UnixWare 1.0,
# 32-bit x86, plain C stack) from a clean tree.
#
# The script:
#   1. builds the S4 X server, MATE session pieces (marco, mate-panel,
#      mate-session, dbus-daemon) and the MATE appearance set using the
#      existing tools/w3 and tools/sysv/mate builders;
#   2. cross-compiles reunix-wallpaper and (when the GTK 3 package is staged)
#      reunix-desktop-shell;
#   3. stages a guest payload tree (binaries, wrapper, autostart, fonts,
#      themes/icons/backgrounds, .desktop files, 800x600 raw wallpaper);
#   4. boots a private copy of the UnixWare 1.0 base image with LEMU QEMU
#      (wd8003 NIC + TFTP), uploads the payload through the QEMU user-net
#      TFTP server and installs it inside the guest;
#   5. writes <out>/reunix-sysv-mate-1.0.img and .iso with SHA-256 sums.
#
# usage: tools/sysv/mate/build-mate-image.sh [--base IMG] [--out DIR] [--no-iso]
#
# environment overrides:
#   REUNIX_UW_BASE_IMG   UnixWare 1.0 qcow2 base (default: LEMU kit image)
#   REUNIX_QEMU          LEMU qemu-system-i386 binary (wd8003 required)
#   REUNIX_MATE_IMAGE_OUT  output directory (default: ~/.capy/work/reunix-run)
#   REUNIX_MATE_WORK     scratch directory (default: ~/.capy/work/reunix-mate)
#   REUNIX_LOGIN_TIMEOUT guest login timeout in seconds (default 150)
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd)
WORK="${REUNIX_MATE_WORK:-$HOME/.capy/work/reunix-mate}"
OUTBIN="${REUNIX_SVR4_OUT:-$ROOT/build-x86/svr4}"
PREFIX="${REUNIX_W3_PREFIX:-$ROOT/build-x86/mate-s4}"
SYSROOT="${REUNIX_SYSROOT:-$ROOT/build-x86/sysroot-s4}"
CC="$ROOT/tools/w3/i386-reunix-cc"
PKGCONF="$ROOT/tools/w3/i386-reunix-pkg-config"
KIT="$HOME/.capy/work/sysv/unixware10/unixware10x86-lemu"
BASE="${REUNIX_UW_BASE_IMG:-$KIT/unixware10.qcow2}"
QEMU="${REUNIX_QEMU:-$KIT/bin/macos-arm64/qemu-system-i386}"
OUTDIR="${REUNIX_MATE_IMAGE_OUT:-$HOME/.capy/work/reunix-run}"
NAME="reunix-sysv-mate-1.0"
MAKE_ISO=1
FONTS="$ROOT/tools/sysv/fonts"
MON_PORT="${REUNIX_MATE_MON_PORT:-4792}"
TELNET_PORT="${REUNIX_MATE_TELNET_PORT:-26012}"

while [ $# -gt 0 ]; do
    case "$1" in
        --base) BASE="$2"; shift 2 ;;
        --out) OUTDIR="$2"; shift 2 ;;
        --no-iso) MAKE_ISO=0; shift ;;
        -h|--help)
            sed -n '2,27p' "$0"
            exit 0
            ;;
        *)
            echo "error: unknown option: $1" >&2
            exit 2
            ;;
    esac
done

fail() {
    echo "FAIL: $*" >&2
    exit 1
}

[ -f "$BASE" ] || fail "UnixWare base image not found: $BASE (set REUNIX_UW_BASE_IMG)"
[ -x "$QEMU" ] || fail "LEMU QEMU not found: $QEMU (set REUNIX_QEMU)"

# ---------------------------------------------------------------- prerequisites
if [ ! -f "$OUTBIN/Xorg" ] || [ ! -f "$OUTBIN/catbig" ]; then
    echo "== building S4 X server"
    sh "$ROOT/tools/w3/build-svr4-x11.sh"
fi
need_mate=0
for f in marco mate-session mate-panel dbus-daemon; do
    [ -f "$OUTBIN/$f" ] || need_mate=1
done
if [ "$need_mate" -eq 1 ]; then
    echo "== building MATE session components"
    sh "$ROOT/tools/sysv/mate/build-mate.sh" session
fi
if [ ! -f "$OUTBIN/appearance/usr/share/themes/Menta/gtk-3.0/gtk.css" ] || \
   [ ! -f "$OUTBIN/appearance/usr/share/backgrounds/reunix/Flow.png" ]; then
    echo "== building MATE appearance assets"
    sh "$ROOT/tools/sysv/mate/build-appearance.sh" all
fi
if [ ! -f "$OUTBIN/reunix-settings-bridge" ] || [ ! -f "$OUTBIN/reunix-notification-daemon" ]; then
    echo "== building MATE GSettings XSETTINGS bridge and notification daemon"
    sh "$ROOT/tools/sysv/mate/build-appearance.sh" bridge || fail "bridge build failed"
    sh "$ROOT/tools/sysv/mate/build-appearance.sh" notifd || fail "notification daemon build failed"
fi
if [ ! -f "$OUTBIN/mate-control-center" ] || [ ! -f "$OUTBIN/mate-appearance-properties" ]; then
    echo "== building mate-control-center"
    sh "$ROOT/tools/sysv/mate/build-mate.sh" control-center || fail "mate-control-center build failed"
fi
for f in Xorg marco mate-session mate-panel dbus-daemon catbig reunix-settings-bridge reunix-notification-daemon; do
    [ -f "$OUTBIN/$f" ] || fail "$OUTBIN/$f was not built"
done
[ -f "$OUTBIN/appearance/usr/share/themes/Menta/gtk-3.0/gtk.css" ] || \
    fail "$OUTBIN/appearance is not staged"
[ -f "$FONTS/DejaVuSans.ttf" ] || fail "$FONTS/DejaVuSans.ttf missing"

# ---------------------------------------------- static image helper utilities
echo "== building mural and desktop tools"
export REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$SYSROOT"
"$CC" -w -std=c11 -O2 "$ROOT/tools/sysv/mate/reunix-wallpaper.c" \
    -o "$OUTBIN/reunix-wallpaper" -lX11 || fail "reunix-wallpaper build failed"

if [ -x "$PKGCONF" ] && "$PKGCONF" --exists gtk+-3.0 2>/dev/null; then
    GTK_CFLAGS=$("$PKGCONF" --cflags gtk+-3.0)
    GTK_LIBS=$("$PKGCONF" --libs gtk+-3.0)
    # shellcheck disable=SC2086
    "$CC" -w -std=c11 -O2 -DGLIB_VERSION_2_84=0x028400 $GTK_CFLAGS \
        "$ROOT/tools/sysv/mate/reunix-desktop-shell.c" \
        -o "$OUTBIN/reunix-desktop-shell" $GTK_LIBS || \
        echo "WARN: reunix-desktop-shell build failed; image uses mate-panel" >&2
else
    echo "WARN: gtk+-3.0 not staged; skipping reunix-desktop-shell" >&2
fi

# HYBRID / ORIGINAL / MODERN MATE app wrappers (UNote, UDrive, UCalculator,
# UTerminal, UFiles, UEditor) and their labelled desktop entries.
if [ ! -x "$OUTBIN/UNote" ] || [ ! -x "$OUTBIN/UDrive" ] || \
   [ ! -x "$OUTBIN/UCalculator" ] || [ ! -x "$OUTBIN/UTerminal" ] || \
   [ ! -x "$OUTBIN/UFiles" ] || [ ! -x "$OUTBIN/UEditor" ]; then
    echo "== building MATE hybrid app wrappers"
    sh "$ROOT/tools/sysv/mate/build-mate-apps.sh"
fi

# ------------------------------------------------------------- guest payload
PAYLOAD="$WORK/image-payload"
PARTS="$WORK/image-parts"
TFTP="$WORK/image-tftp"
rm -rf "$PAYLOAD" "$PARTS" "$TFTP"
mkdir -p "$PAYLOAD/usr/local/mate/bin" "$PAYLOAD/usr/bin" "$PAYLOAD/usr/local/mate/etc" \
    "$PAYLOAD/usr/local/sbin" "$PAYLOAD/etc/rc2.d" "$PAYLOAD/etc/reunix" \
    "$PAYLOAD/usr/share/applications" "$PAYLOAD/usr/share/mate-panel/layouts" \
    "$PAYLOAD/usr/share/mate-panel/applets" \
    "$PAYLOAD/etc/xdg/menus" "$PAYLOAD/usr/share/desktop-directories" \
    "$PAYLOAD/usr/share/fonts/reunix" "$PAYLOAD/etc/fonts" \
    "$PAYLOAD/usr/local/mate/home/.config/gtk-3.0" \
    "$PAYLOAD/usr/share/backgrounds/reunix" \
    "$PARTS" "$TFTP"

for f in Xorg marco mate-session mate-panel dbus-daemon dbus-send mate-settings-daemon reunix-wallpaper reunix-settings-bridge reunix-notification-daemon; do
    [ -f "$OUTBIN/$f" ] || fail "$OUTBIN/$f was not built"
    cp "$OUTBIN/$f" "$PAYLOAD/usr/local/mate/bin/$f"
    chmod 755 "$PAYLOAD/usr/local/mate/bin/$f"
done
# The legacy reunix-desktop-shell is not part of the MATE session and the
# 486 MiB UnixWare guest disk cannot hold it next to mate-panel and the
# control center; it is built but not staged.
for f in mate-control-center mate-appearance-properties mate-keybinding-properties; do
    [ -f "$OUTBIN/$f" ] || fail "$OUTBIN/$f was not built"
    cp "$OUTBIN/$f" "$PAYLOAD/usr/local/mate/bin/$f"
    chmod 755 "$PAYLOAD/usr/local/mate/bin/$f"
    ln -sf "/usr/local/mate/bin/$f" "$PAYLOAD/usr/bin/$f"
done
if [ -d "$OUTBIN/mcc" ]; then
    mkdir -p "$PAYLOAD/usr/share/mate-control-center"
    cp "$OUTBIN/mcc/applications/"*.desktop "$PAYLOAD/usr/share/applications/" 2>/dev/null || true
    cp "$OUTBIN/mcc/desktop-directories/"* "$PAYLOAD/usr/share/desktop-directories/" 2>/dev/null || true
    cp "$OUTBIN/mcc/xdg-menus/"*.menu "$PAYLOAD/etc/xdg/menus/" 2>/dev/null || true
    cp -R "$OUTBIN/mcc/mate-control-center/." "$PAYLOAD/usr/share/mate-control-center/" 2>/dev/null || true
fi
for f in UNote UDrive UCalculator UTerminal UFiles UEditor; do
    [ -x "$OUTBIN/$f" ] || fail "$OUTBIN/$f was not built"
    cp "$OUTBIN/$f" "$PAYLOAD/usr/local/mate/bin/$f"
    chmod 755 "$PAYLOAD/usr/local/mate/bin/$f"
    ln -sf "/usr/local/mate/bin/$f" "$PAYLOAD/usr/bin/$f"
done
for f in "$ROOT/tools/sysv/mate/apps/desktop/"U*.desktop \
         "$ROOT/tools/sysv/mate/apps/desktop/"ORIGINAL-*.desktop; do
    cp "$f" "$PAYLOAD/usr/share/applications/"
done
mkdir -p "$PAYLOAD/usr/local/mate/home/Desktop"
cp "$ROOT/tools/sysv/mate/apps/desktop/"U*.desktop \
   "$PAYLOAD/usr/local/mate/home/Desktop/"
if [ -f "$OUTBIN/caja" ]; then
    cp "$OUTBIN/caja" "$PAYLOAD/usr/local/mate/bin/caja"
    chmod 755 "$PAYLOAD/usr/local/mate/bin/caja"
elif [ -f "$ROOT/build-x86/mate-s4/usr/local/mate/bin/caja" ]; then
    cp "$ROOT/build-x86/mate-s4/usr/local/mate/bin/caja" "$PAYLOAD/usr/local/mate/bin/caja"
    chmod 755 "$PAYLOAD/usr/local/mate/bin/caja"
elif [ -f "$WORK/work/caja-1.28.1-build/src/caja" ]; then
    cp "$WORK/work/caja-1.28.1-build/src/caja" "$PAYLOAD/usr/local/mate/bin/caja"
    chmod 755 "$PAYLOAD/usr/local/mate/bin/caja"
else
    echo "WARN: caja binary not built; image will not include the file manager" >&2
fi

# The guest root filesystem is the binding constraint for the S4 heap: the
# file-backed heap in os/user/svr4/s4_mmap.c lives on the same 453 MiB SVR4
# filesystem as the payload, and the payload binaries are unstripped static
# GTK executables.  Strip them so the session keeps its headroom on disk.
STRIP="${REUNIX_STRIP:-llvm-strip}"
if command -v "$STRIP" >/dev/null 2>&1; then
    for f in "$PAYLOAD/usr/local/mate/bin/"*; do
        if [ -f "$f" ] && [ ! -L "$f" ]; then
            # shell helpers (reunix-session-components) are not ELF objects.
            "$STRIP" "$f" >/dev/null 2>&1 || true
        fi
    done
fi

# 2560x1600 (16 MiB at 32 bpp): launch QEMU with -device VGA,vgamem_mb=64
printf '2560x1600\n' > "$PAYLOAD/etc/reunix/vbe.conf"

cat > "$PAYLOAD/usr/local/mate/etc/session.conf" <<'DBUSEOF'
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

cat > "$PAYLOAD/usr/local/sbin/reunix-mate-desktop" <<'WRAPEOF'
#!/bin/sh
# ReUnix MATE desktop session (AT&T System V R4.2, 32-bit x86, plain C stack)
trap '' HUP
mkdir -p /usr/share/fonts/reunix /etc/fonts /usr/share/applications /work /tmp/fonts-cache /tmp/Desktop
[ -f /usr/share/fonts/reunix/DejaVuSans.ttf ] || cp /usr/local/mate/share/fonts/DejaVuSans.ttf /usr/share/fonts/reunix/DejaVuSans.ttf
[ -f /etc/fonts/fonts.conf ] || cp /usr/local/mate/share/fonts/fonts.conf /etc/fonts/fonts.conf
if [ ! -d /usr/share/icons/Adwaita ] && [ -d /usr/share/icons/mate ]; then
    ln -s mate /usr/share/icons/Adwaita
fi
ulimit -f 32768
ulimit -d unlimited
ulimit -v 700000
ulimit -m unlimited
ulimit -n 256
DISPLAY=:0; export DISPLAY
REUNIX_VBE_MODE=2560x1600; export REUNIX_VBE_MODE
XDG_DATA_DIRS=/usr/share:/usr/local/share; export XDG_DATA_DIRS
XDG_CONFIG_DIRS=/etc/xdg; export XDG_CONFIG_DIRS
XDG_CURRENT_DESKTOP=MATE; export XDG_CURRENT_DESKTOP
GSETTINGS_SCHEMA_DIR=/usr/share/glib-2.0/schemas; export GSETTINGS_SCHEMA_DIR
GSETTINGS_BACKEND=keyfile; export GSETTINGS_BACKEND
GDK_BACKEND=x11; export GDK_BACKEND
HOME=/usr/local/mate/home; export HOME
XDG_CONFIG_HOME=/usr/local/mate/home/.config; export XDG_CONFIG_HOME
mkdir -p "$XDG_CONFIG_HOME/glib-2.0/settings" "$HOME/Desktop"
cat > "$XDG_CONFIG_HOME/user-dirs.dirs" <<'XDGEOF'
XDG_DESKTOP_DIR="$HOME/Desktop"
XDGEOF
LANG=C; export LANG
rm -f /tmp/reunix-bus /tmp/.reunix-anon.*
# Select the mate-panel profile from /etc/reunix/panel-layout (single|two-panel)
# before the session components read the GSettings defaults.
panel_layout=single
if [ -f /etc/reunix/panel-layout ]; then
    panel_layout=`cat /etc/reunix/panel-layout 2>/dev/null`
fi
case "$panel_layout" in
    single|two-panel) ;;
    *) panel_layout=single ;;
esac
if [ -f "/etc/reunix/mate-panel-$panel_layout.defaults" ]; then
    if [ "`cat /tmp/reunix-panel-layout.applied 2>/dev/null`" != "$panel_layout" ]; then
        rm -f "$XDG_CONFIG_HOME/glib-2.0/settings/keyfile"
    fi
    cp "/etc/reunix/mate-panel-$panel_layout.defaults" \
       /etc/glib-2.0/settings/defaults 2>/dev/null
    echo "$panel_layout" > /tmp/reunix-panel-layout.applied
fi
if [ -f "/usr/share/mate-panel/layouts/reunix-$panel_layout.layout" ]; then
    cp "/usr/share/mate-panel/layouts/reunix-$panel_layout.layout" \
       /usr/share/mate-panel/layouts/default.layout 2>/dev/null
fi
stop_stock_x() {
    ps -e > /tmp/reunix-ps.out 2>/dev/null || ps -ef > /tmp/reunix-ps.out
    while read uid pid ppid c stime tty time cmd; do
        case "$cmd" in
        /usr/X/bin/X*|/usr/X/bin/xdm*) kill -9 "$pid" 2>/dev/null ;;
        esac
    done < /tmp/reunix-ps.out
}
stop_base_services() {
    ps -e > /tmp/reunix-ps2.out 2>/dev/null || ps -ef > /tmp/reunix-ps2.out
    while read uid pid ppid c stime tty time cmd; do
        case "$cmd" in
        nfs*|biod|rpc*|mountd|statd|lockd|sprayd|pcnfsd|bootpara*|inetd|cron|lpsched|lpNet|sac|keymaste*|cs|in.route)
            kill -9 "$pid" 2>/dev/null ;;
        esac
    done < /tmp/reunix-ps2.out
}
stop_stock_x
stop_base_services
sleep 1
/usr/local/mate/bin/Xorg </dev/null > /work/xorg.log 2>&1 &
xorg_pid=$!
n=0
while [ $n -lt 30 ]; do
    grep REUNIX_XORG_READY /work/xorg.log >/dev/null 2>&1 && break
    sleep 1
    n=`expr $n + 1`
done
stop_stock_x
( sleep 5; stop_stock_x; sleep 5; stop_stock_x ) </dev/null >/dev/null 2>&1 &
sleep 1
/usr/local/mate/bin/reunix-settings-bridge > /work/settings-bridge.log 2>&1 &
bridge_pid=$!
/usr/local/mate/bin/dbus-daemon --config-file=/usr/local/mate/etc/session.conf --nofork </dev/null > /work/dbus.log 2>&1 &
dbus_pid=$!
DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/reunix-bus; export DBUS_SESSION_BUS_ADDRESS
dbus_ready=0
n=0
while [ $n -lt 15 ]; do
    /usr/local/mate/bin/dbus-send --session --print-reply \
        --dest=org.freedesktop.DBus /org/freedesktop/DBus \
        org.freedesktop.DBus.ListNames >/tmp/reunix-bus-ready.out 2>&1 &
    qpid=$!
    m=0
    while [ $m -lt 2 ]; do
        if ! kill -0 $qpid 2>/dev/null; then break; fi
        sleep 1
        m=`expr $m + 1`
    done
    kill -9 $qpid 2>/dev/null
    if grep 'org.freedesktop.DBus' /tmp/reunix-bus-ready.out >/dev/null 2>&1; then
        dbus_ready=1
        break
    fi
    sleep 1
    n=`expr $n + 1`
done
if [ $dbus_ready -eq 0 ]; then
    echo "REUNIX_AUTOSTART_TIMEOUT dbus" >> /work/reunix-session-order.log
fi
/usr/local/mate/bin/reunix-wallpaper > /work/wallpaper.log 2>&1 &
wall_pid=$!
/usr/local/mate/bin/mate-session --debug > /work/session.log 2>&1 &
sess_pid=$!
echo $sess_pid > /tmp/reunix-session.pid
sleep 2
/usr/local/mate/bin/reunix-session-components > /work/components.log 2>&1 &
(sleep 3; /usr/local/mate/bin/reunix-wallpaper) > /work/wallpaper2.log 2>&1 &
while kill -0 $sess_pid 2>/dev/null; do
    sleep 1
done
echo REUNIX_SESSION_EXITED >> /work/reunix-session-end.log
for name in marco caja mate-panel mate-settings-daemon; do
    if [ -f /tmp/reunix-$name.pid ]; then
        kill `cat /tmp/reunix-$name.pid` 2>/dev/null
    fi
done
sleep 2
ps -e > /tmp/reunix-ps3.out 2>/dev/null || ps -ef > /tmp/reunix-ps3.out
while read uid pid ppid c stime tty time cmd; do
    case "$cmd" in
    mate-ses*|mate-pan*|mate-set*|caja|marco|dbus-dae*)
        kill -9 "$pid" 2>/dev/null ;;
    esac
done < /tmp/reunix-ps3.out
kill $wall_pid 2>/dev/null
kill $bridge_pid 2>/dev/null
kill $dbus_pid 2>/dev/null
kill $xorg_pid 2>/dev/null
sleep 1
kill -9 $xorg_pid 2>/dev/null
rm -f /tmp/reunix-session.pid /tmp/reunix-*.pid
echo REUNIX_SESSION_ENDED >> /work/reunix-session-end.log
WRAPEOF
chmod 755 "$PAYLOAD/usr/local/sbin/reunix-mate-desktop"

cat > "$PAYLOAD/etc/rc2.d/S69xdm" <<'XDMEOF'
#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# The ReUnix MATE session owns display :0; do not start the stock xdm/X server.
exit 0
XDMEOF
chmod 755 "$PAYLOAD/etc/rc2.d/S69xdm"

cat > "$PAYLOAD/etc/rc2.d/S99reunix-desktop" <<'RCEOF'
#!/bin/sh
case "$1" in
  start)
    mkdir -p /work
    if [ -x /usr/bin/nohup ]; then
        nohup /usr/local/sbin/reunix-mate-desktop > /work/reunix-mate-boot.log 2>&1 &
    else
        /usr/local/sbin/reunix-mate-desktop > /work/reunix-mate-boot.log 2>&1 &
    fi
    ;;
esac
exit 0
RCEOF
chmod 755 "$PAYLOAD/etc/rc2.d/S99reunix-desktop"

# Deterministic session start: the wrapper runs this script right after
# mate-session starts and it brings up settings, panel, caja and marco
# strictly in order.  Every wait is bounded and a hung D-Bus query is killed
# after at most two seconds so the sequence can never deadlock before marco
# starts.
mkdir -p "$PAYLOAD/etc/xdg/autostart" "$PAYLOAD/usr/local/mate/home/.config/autostart"
cat > "$PAYLOAD/usr/local/mate/bin/reunix-session-components" <<'COMPEOF'
#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
trap '' HUP
LOG=/work/reunix-session-order.log
BUS_WAIT_SECS=8
qseq=0
: > "$LOG"
# Select the panel layout from /etc/reunix/panel-layout (single|two-panel)
# before mate-panel reads default.layout.
panel_layout=single
if [ -f /etc/reunix/panel-layout ]; then
    panel_layout=`cat /etc/reunix/panel-layout 2>/dev/null`
fi
case "$panel_layout" in
    single|two-panel) ;;
    *) panel_layout=single ;;
esac
if [ -f "/usr/share/mate-panel/layouts/reunix-$panel_layout.layout" ]; then
    cp "/usr/share/mate-panel/layouts/reunix-$panel_layout.layout" \
       /usr/share/mate-panel/layouts/default.layout 2>/dev/null
fi
echo "REUNIX_AUTOSTART_PANEL_LAYOUT $panel_layout" >> "$LOG"
echo "REUNIX_AUTOSTART_ORDER_BEGIN" >> "$LOG"
# Non-blocking name lookup: dbus-send runs in the background and writes a
# completion marker; the wait is capped at two seconds so a stuck bus or
# service cannot stall the sequence.
bus_has_name() {
    qseq=`expr $qseq + 1`
    probe="/tmp/reunix-name-probe.$$.$qseq"
    rm -f "$probe"
    ( /usr/local/mate/bin/dbus-send --session --print-reply \
        --dest=org.freedesktop.DBus /org/freedesktop/DBus \
        org.freedesktop.DBus.NameHasOwner string:$1 > "$probe" 2>&1
      echo REUNIX_PROBE_DONE >> "$probe" ) &
    qn=0
    while [ $qn -lt 2 ]; do
        if grep 'boolean true' "$probe" >/dev/null 2>&1; then
            rm -f "$probe"
            return 0
        fi
        if grep 'REUNIX_PROBE_DONE' "$probe" >/dev/null 2>&1; then
            break
        fi
        sleep 1
        qn=`expr $qn + 1`
    done
    rm -f "$probe"
    return 1
}
wait_component() {
    name="$1"
    service="$2"
    pid="$3"
    wn=0
    while [ $wn -lt $BUS_WAIT_SECS ]; do
        if kill -0 "$pid" 2>/dev/null; then
            if [ -z "$service" ]; then
                if [ $wn -ge 2 ]; then
                    echo "REUNIX_AUTOSTART_READY $name" >> "$LOG"
                    return 0
                fi
            elif bus_has_name "$service"; then
                echo "REUNIX_AUTOSTART_READY $name" >> "$LOG"
                return 0
            fi
        else
            echo "REUNIX_AUTOSTART_DIED $name" >> "$LOG"
            return 1
        fi
        sleep 1
        wn=`expr $wn + 1`
    done
    echo "REUNIX_AUTOSTART_TIMEOUT $name" >> "$LOG"
    return 1
}
start_component() {
    name="$1"
    service="$2"
    shift 2
    echo "REUNIX_AUTOSTART_START $name" >> "$LOG"
    ( tries=0
      while [ $tries -lt 3 ]; do
          tries=`expr $tries + 1`
          "$@" > "/work/$name.log" 2>&1
          exit_status=$?
          cp "/work/$name.log" "/work/$name.try$tries.log" 2>/dev/null
          echo "REUNIX_AUTOSTART_EXIT $name $exit_status $tries" >> "$LOG"
          if [ $tries -lt 3 ]; then
              sleep 1
              echo "REUNIX_AUTOSTART_RESTART $name $tries" >> "$LOG"
          fi
      done
      echo "REUNIX_AUTOSTART_GAVEUP $name" >> "$LOG" ) &
    pid=$!
    echo "$pid" > "/tmp/reunix-$name.pid"
    wait_component "$name" "$service" "$pid" || true
}
REUNIX_CAJA_NO_FDBUS=1; export REUNIX_CAJA_NO_FDBUS
REUNIX_CAJA_NO_VOLUME_MONITOR=1; export REUNIX_CAJA_NO_VOLUME_MONITOR
REUNIX_CAJA_NO_DESKTOP_LINK_MONITOR=1; export REUNIX_CAJA_NO_DESKTOP_LINK_MONITOR
REUNIX_CAJA_NO_XDG_WATCH=1; export REUNIX_CAJA_NO_XDG_WATCH
[ -d /tmp/Desktop ] || mkdir /tmp/Desktop
start_component mate-settings-daemon org.mate.SettingsDaemon /usr/local/mate/bin/mate-settings-daemon
start_component reunix-notification-daemon org.freedesktop.Notifications /usr/local/mate/bin/reunix-notification-daemon
start_component mate-panel org.mate.Panel /usr/local/mate/bin/mate-panel
start_component caja "" /usr/local/mate/bin/caja --force-desktop --no-default-window
start_component marco "" /usr/local/mate/bin/marco
echo "REUNIX_AUTOSTART_ORDER_END" >> "$LOG"
COMPEOF
chmod 755 "$PAYLOAD/usr/local/mate/bin/reunix-session-components"
# The session components are launched by the wrapper itself right after
# mate-session starts: a mate-session Initialization autostart entry for the
# same script was observed to exit with status 1 on some boots.

# XDG menu layout and directory entries for the mate-panel Applications,
# Places and System menus (libmate-menu reads /etc/xdg/menus and
# /usr/share/desktop-directories).
MENUS_SRC="$WORK/work/mate-menus-1.28.1"
if [ ! -d "$MENUS_SRC/layout" ]; then
    mkdir -p "$WORK/work"
    [ -f "$WORK/sources/mate-menus-1.28.1.tar.xz" ] || \
        sh "$ROOT/tools/sysv/mate/fetch-sources.sh"
    tar xJf "$WORK/sources/mate-menus-1.28.1.tar.xz" -C "$WORK/work" \
        mate-menus-1.28.1/layout mate-menus-1.28.1/desktop-directories
fi
cp "$MENUS_SRC/layout/"*.menu "$PAYLOAD/etc/xdg/menus/"
for f in "$MENUS_SRC/desktop-directories/"*.directory.in; do
    [ -f "$f" ] || continue
    cp "$f" "$PAYLOAD/usr/share/desktop-directories/$(basename "$f" .in)"
done
# Panel layout: the shipped default is the known-good single bottom panel
# (menu-bar with Applications/Places/System, three launchers, clock) that
# renders in the UnixWare 1.0 guest.  The notification-area, trash, monitor
# and window-list applets stall the panel's applet load and stay out of the
# default layout.  The top/bottom two-panel layout remains staged as
# reunix-two-panel.layout and is selected by writing "two-panel" to
# /etc/reunix/panel-layout (or building with REUNIX_MATE_PANEL_LAYOUT).
PANEL_LAYOUT="${REUNIX_MATE_PANEL_LAYOUT:-single}"
case "$PANEL_LAYOUT" in
    single|two-panel) ;;
    *) fail "REUNIX_MATE_PANEL_LAYOUT must be single or two-panel (got: $PANEL_LAYOUT)" ;;
esac

cat > "$PAYLOAD/usr/share/mate-panel/layouts/reunix-single.layout" <<'LAYOUTEOF'
[Toplevel top]
expand=true
orientation=bottom
size=32

[Object menu-bar]
object-type=menu-bar
toplevel-id=top
position=0
locked=true

[Object files]
object-type=launcher
launcher-location=/usr/share/applications/UFiles.desktop
toplevel-id=top
position=150
locked=true

[Object terminal]
object-type=launcher
launcher-location=/usr/share/applications/UTerminal.desktop
toplevel-id=top
position=200
locked=true

[Object editor]
object-type=launcher
launcher-location=/usr/share/applications/UEditor.desktop
toplevel-id=top
position=250
locked=true

[Object clock]
object-type=applet
applet-iid=ClockAppletFactory::ClockApplet
toplevel-id=top
position=0
panel-right-stick=true
locked=true
LAYOUTEOF

cat > "$PAYLOAD/usr/share/mate-panel/layouts/reunix-two-panel.layout" <<'LAYOUTEOF'
[Toplevel top]
expand=true
orientation=top
size=28

[Toplevel bottom]
expand=true
orientation=bottom
size=28

[Object menu-bar]
object-type=menu-bar
toplevel-id=top
position=0
locked=true

[Object files]
object-type=launcher
launcher-location=/usr/share/applications/UFiles.desktop
toplevel-id=top
position=150
locked=true

[Object terminal]
object-type=launcher
launcher-location=/usr/share/applications/UTerminal.desktop
toplevel-id=top
position=200
locked=true

[Object editor]
object-type=launcher
launcher-location=/usr/share/applications/UEditor.desktop
toplevel-id=top
position=250
locked=true

[Object notification-area]
object-type=applet
applet-iid=NotificationAreaAppletFactory::NotificationArea
toplevel-id=top
position=60
panel-right-stick=true
locked=true

[Object trash]
object-type=applet
applet-iid=TrashAppletFactory::TrashApplet
toplevel-id=top
position=40
panel-right-stick=true
locked=true

[Object monitor]
object-type=applet
applet-iid=ReUnixMonitorAppletFactory::ReUnixMonitorApplet
toplevel-id=top
position=20
panel-right-stick=true
locked=true

[Object clock]
object-type=applet
applet-iid=ClockAppletFactory::ClockApplet
toplevel-id=top
position=0
panel-right-stick=true
locked=true

[Object show-desktop]
object-type=applet
applet-iid=WnckletFactory::ShowDesktopApplet
toplevel-id=bottom
position=0
locked=true

[Object window-list]
object-type=applet
applet-iid=WnckletFactory::WindowListApplet
toplevel-id=bottom
position=20
locked=true

[Object workspace-switcher]
object-type=applet
applet-iid=WnckletFactory::WorkspaceSwitcherApplet
toplevel-id=bottom
position=0
panel-right-stick=true
locked=true
LAYOUTEOF

cp "$PAYLOAD/usr/share/mate-panel/layouts/reunix-$PANEL_LAYOUT.layout" \
    "$PAYLOAD/usr/share/mate-panel/layouts/default.layout"
printf '%s\n' "$PANEL_LAYOUT" > "$PAYLOAD/etc/reunix/panel-layout"
for f in "$PREFIX/usr/share/mate-panel/applets"/*.mate-panel-applet; do
    [ -f "$f" ] || continue
    cp "$f" "$PAYLOAD/usr/share/mate-panel/applets/"
done

cat > "$PAYLOAD/usr/local/mate/home/.config/gtk-3.0/settings.ini" <<'GTKEOF'
[Settings]
gtk-theme-name=Menta
gtk-icon-theme-name=menta
gtk-font-name=DejaVu Sans 10
gtk-enable-animations=0
gtk-button-images=1
gtk-menu-images=1
gtk-toolbar-style=GTK_TOOLBAR_ICONS
GTKEOF

# appearance (icons, themes, backgrounds, compiled schemas, dconf defaults)
if [ -d "$OUTBIN/appearance/usr" ]; then
    cp -R "$OUTBIN/appearance/usr/." "$PAYLOAD/usr/"
fi
# GTK falls back to the Adwaita icon theme; a symlink to the staged MATE theme
# costs no guest disk space, a 33 MiB copy comes straight out of the S4 heap
# budget on the 453 MiB root filesystem.
if [ -d "$PAYLOAD/usr/share/icons/mate" ] && [ ! -e "$PAYLOAD/usr/share/icons/Adwaita" ]; then
    ln -s mate "$PAYLOAD/usr/share/icons/Adwaita"
fi
if [ -d "$OUTBIN/appearance/etc" ]; then
    cp -R "$OUTBIN/appearance/etc/." "$PAYLOAD/etc/"
fi
# The mate-panel profile (toplevel/object id lists and per-object keys) is
# part of the GSettings keyfile defaults, not only the .layout file.  Stage
# both profiles and install the selected one as the defaults so the single
# bottom panel is authoritative (and /etc/reunix/panel-layout can switch to
# the two-panel layout).
KEYFILE_DIR="$ROOT/tools/sysv/mate/keyfile"
mkdir -p "$PAYLOAD/etc/glib-2.0/settings" "$PAYLOAD/etc/reunix"
cat "$KEYFILE_DIR/00-reunix-mate-appearance.keyfile" \
    "$KEYFILE_DIR/panel-single-profile.keyfile" \
    > "$PAYLOAD/etc/reunix/mate-panel-single.defaults"
cat "$KEYFILE_DIR/00-reunix-mate-appearance.keyfile" \
    "$KEYFILE_DIR/panel-two-panel-profile.keyfile" \
    > "$PAYLOAD/etc/reunix/mate-panel-two-panel.defaults"
cp "$PAYLOAD/etc/reunix/mate-panel-$PANEL_LAYOUT.defaults" \
   "$PAYLOAD/etc/glib-2.0/settings/defaults"
cp "$FONTS/DejaVuSans.ttf" "$PAYLOAD/usr/share/fonts/reunix/DejaVuSans.ttf"
cp "$FONTS/fonts.conf" "$PAYLOAD/etc/fonts/fonts.conf"

# marco in the S4 guest only loads the reviewed minimal Menta frame theme:
# the full upstream metacity-theme-1.xml drops its element stream partway
# through parsing (only the first 40 draw_ops reach the parser) and marco
# then exits with "No frame style set for window type normal".  Stage the
# minimal theme as the Menta metacity-1 theme and drop the v2/v3 variants.
rm -f "$PAYLOAD/usr/share/themes/Menta/metacity-1/metacity-theme-2.xml" \
    "$PAYLOAD/usr/share/themes/Menta/metacity-1/metacity-theme-3.xml"
mkdir -p "$PAYLOAD/usr/share/themes/Menta/metacity-1"
cp "$ROOT/tests/kernel/theme-1.xml" \
    "$PAYLOAD/usr/share/themes/Menta/metacity-1/metacity-theme-1.xml"

# 800x600 raw RGB wallpaper for reunix-wallpaper (real MATE Float-into-MATE)
BG="$PAYLOAD/usr/share/backgrounds/reunix/Float-into-MATE.png"
if [ ! -f "$BG" ]; then
    BG=$(find "$PAYLOAD/usr/share/backgrounds" -name '*.png' 2>/dev/null | head -1)
fi
[ -n "$BG" ] && [ -f "$BG" ] || fail "no PNG wallpaper found in appearance assets"
if command -v magick >/dev/null 2>&1; then
    magick "$BG" -resize 800x600! -depth 8 "rgb:$PAYLOAD/usr/share/backgrounds/reunix/wall.rgb"
elif command -v convert >/dev/null 2>&1; then
    convert "$BG" -resize 800x600! -depth 8 "rgb:$PAYLOAD/usr/share/backgrounds/reunix/wall.rgb"
else
    fail "ImageMagick (magick/convert) required to build wall.rgb"
fi

# extra raw 48x48 / 24x24 icons for reunix-desktop-shell (when MATE icons exist)
icon_src="$PAYLOAD/usr/share/icons/mate"
if [ -d "$icon_src" ]; then
    mkdir -p "$PAYLOAD/usr/share/reunix/icons"
    for spec in \
        "system-file-manager:files" "utilities-terminal:term" \
        "accessories-text-editor:edit"; do
        name=${spec%%:*}
        out=${spec##*:}
        for size in 48 24; do
            src="$icon_src/${size}x${size}/apps/$name.png"
            [ -f "$src" ] || continue
            if command -v magick >/dev/null 2>&1; then
                magick "$src" -resize "${size}x${size}!" -depth 8 \
                    "rgba:$PAYLOAD/usr/share/reunix/icons/${out}${size}.raw"
            else
                convert "$src" -resize "${size}x${size}!" -depth 8 \
                    "rgba:$PAYLOAD/usr/share/reunix/icons/${out}${size}.raw"
            fi
        done
    done
    for spec in "user-home:home" "folder:folder"; do
        name=${spec%%:*}
        out=${spec##*:}
        src="$icon_src/48x48/places/$name.png"
        [ -f "$src" ] || continue
        if command -v magick >/dev/null 2>&1; then
            magick "$src" -resize 48x48! -depth 8 \
                "rgba:$PAYLOAD/usr/share/reunix/icons/${out}48.raw"
        else
            convert "$src" -resize 48x48! -depth 8 \
                "rgba:$PAYLOAD/usr/share/reunix/icons/${out}48.raw"
        fi
    done
fi

# ---------------------------------------------------- pack payload for guest
# The guest root filesystem is only 486 MiB: one combined tar.gz plus its
# unpacked tree does not fit, so the payload is installed in two pieces
# (binaries, then share data) that are uploaded and unpacked sequentially.
(cd "$PAYLOAD" && COPYFILE_DISABLE=1 tar --format ustar --uid 0 --gid 0 \
    -czf "$PARTS/payload-a.tar.gz" usr/local usr/bin) || fail "payload part A archive failed"
(cd "$PAYLOAD" && COPYFILE_DISABLE=1 tar --format ustar --uid 0 --gid 0 \
    -czf "$PARTS/payload-b.tar.gz" etc usr/share) || fail "payload part B archive failed"
rm -f "$TFTP"/a??? "$TFTP"/b??? "$TFTP"/p??
split -b 1000000 -a 3 "$PARTS/payload-a.tar.gz" "$TFTP/a"
split -b 1000000 -a 3 "$PARTS/payload-b.tar.gz" "$TFTP/b"
PAYLOAD_UNCOMPRESSED=$(du -sk "$PAYLOAD" | awk '{print $1 * 1024}')
PAYLOAD_A_COMPRESSED=$(wc -c < "$PARTS/payload-a.tar.gz" | awk '{print $1}')
PAYLOAD_B_COMPRESSED=$(wc -c < "$PARTS/payload-b.tar.gz" | awk '{print $1}')
PAYLOAD_COMPRESSED=$((PAYLOAD_A_COMPRESSED + PAYLOAD_B_COMPRESSED))
PAYLOAD_CHUNKS=$(ls "$TFTP"/a??? "$TFTP"/b??? | wc -l | awk '{print $1}')
echo "PAYLOAD_UNCOMPRESSED_BYTES=$PAYLOAD_UNCOMPRESSED"
echo "PAYLOAD_TAR_GZ_BYTES=$PAYLOAD_COMPRESSED"
echo "PAYLOAD_PART_A_TAR_GZ_BYTES=$PAYLOAD_A_COMPRESSED"
echo "PAYLOAD_PART_B_TAR_GZ_BYTES=$PAYLOAD_B_COMPRESSED"
echo "PAYLOAD_TFTP_CHUNKS=$PAYLOAD_CHUNKS"
cp "$OUTBIN/catbig" "$TFTP/cb"
cp "$OUTBIN/Xorg" "$TFTP/X"

# ------------------------------------------------------------- build the image
mkdir -p "$OUTDIR"
IMG="$OUTDIR/$NAME.img"
WORKIMG="$WORK/$NAME-build.qcow2"
rm -f "$WORKIMG"
cp "$BASE" "$WORKIMG"
[ -f "$WORKIMG" ] || fail "could not copy base image $BASE"

echo "== booting base image and installing the MATE desktop payload"
REUNIX_ROOT="$ROOT" REUNIX_GUEST_IMG="$WORKIMG" REUNIX_GUEST_TFTP="$TFTP" \
REUNIX_GUEST_PAYLOAD_A="$PARTS/payload-a.tar.gz" \
REUNIX_GUEST_PAYLOAD_B="$PARTS/payload-b.tar.gz" \
REUNIX_GUEST_QEMU="$QEMU" REUNIX_GUEST_MON="$MON_PORT" \
REUNIX_GUEST_TEL="$TELNET_PORT" python3 - <<'PYEOF'
import importlib.util, os, re, subprocess, time, socket

ROOT = os.environ.get('REUNIX_ROOT', '')
if not ROOT:
    ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
spec = importlib.util.spec_from_file_location('w3probe', os.path.join(ROOT, 'tests/sysv/w3-s4-probe.py'))
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)

img = os.environ['REUNIX_GUEST_IMG']
tftp = os.environ['REUNIX_GUEST_TFTP']
qemu = os.environ['REUNIX_GUEST_QEMU']
mon = int(os.environ['REUNIX_GUEST_MON'])
tel = int(os.environ['REUNIX_GUEST_TEL'])

q = subprocess.Popen([
    qemu, '-name', 'reunix-mate-image-build', '-M', 'pc-i440fx-11.2',
    '-cpu', 'pentium', '-m', '384', '-rtc', 'base=localtime', '-vga', 'std',
    '-display', 'none',
    '-drive', 'file=%s,if=none,id=hd0,format=qcow2' % img,
    '-device', 'ide-hd,drive=hd0,bus=ide.0,unit=0,cyls=987,heads=16,secs=63,bios-chs-trans=none,cmd-during-drq=on',
    '-drive', 'if=floppy,index=0,id=fd0',
    '-global', 'isa-fdc.fallback=144', '-boot', 'order=c,menu=off',
    '-serial', 'null',
    '-netdev', 'user,id=n0,net=192.168.1.0/24,host=192.168.1.10,dns=192.168.1.1,'
               'hostfwd=tcp:127.0.0.1:%d-192.168.1.112:23,tftp=%s' % (tel, tftp),
    '-device', 'wd8003,netdev=n0,iobase=0x300,irq=3',
    '-monitor', 'telnet:127.0.0.1:%d,server,nowait' % mon,
], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
try:
    g = P.Guest(tel)
    assert g.login(), 'guest login failed'
    print('guest root shell ready', flush=True)
    partdir = os.environ['REUNIX_GUEST_TFTP']
    parts = [('a', os.environ['REUNIX_GUEST_PAYLOAD_A']),
             ('b', os.environ['REUNIX_GUEST_PAYLOAD_B'])]
    for tag, host_path in parts:
        chunks = sorted(f for f in os.listdir(partdir)
                        if f.startswith(tag) and len(f) == 4)
        assert chunks, 'no payload part %s staged for TFTP' % tag
        gets = ''.join('get %s\n' % part for part in chunks)
        host_size = os.path.getsize(host_path)
        received = False
        for attempt in range(1, 7):
            try:
                g.send("echo ALIVE\n")
                _, alive = g.read_until('ALIVE', 15)
            except Exception:
                alive = False
            if not alive:
                g = P.Guest(tel)
                if not g.login():
                    print('guest console did not come back', flush=True)
                    continue
            try:
                g.send("cd /; rm -f /a??? /b??? /cb /X /tmp/payload.tar.gz; echo CLEAN_DONE\n")
                g.read_until('CLEAN_DONE', 60)
                g.send("cd /; tftp 192.168.1.10 <<EOF\nbinary\nget cb\nget X\n" + gets + "quit\nEOF\necho TFTP_DONE\n")
                out, ok = g.read_until(r'TFTP_DONE', 2400)
                print('tftp upload part %s complete:' % tag, ok, 'attempt', attempt, flush=True)
                if not ok:
                    print(out[-800:], flush=True)
                    continue
                g.send("chmod 755 /cb /X; ulimit -f 131072; /cb /tmp/payload.tar.gz /" + tag + "???; echo CAT_RC=$?; echo CAT_DONE\n")
                out, _ = g.read_until('CAT_DONE', 420)
                if 'CAT_RC=0' not in out:
                    print(out[-500:], flush=True)
                    continue
                g.send("cd /; ls -l /tmp/payload.tar.gz; /usr/bin/gzip -t /tmp/payload.tar.gz; echo GZIP_RC=$?; echo CK_DONE\n")
                out, _ = g.read_until('CK_DONE', 180)
            except Exception as exc:
                print('guest transfer interrupted:', exc, flush=True)
                continue
            size_ok = False
            for line in out.splitlines():
                if '/tmp/payload.tar.gz' in line:
                    nums = [int(t) for t in line.split() if t.isdigit()]
                    if host_size in nums:
                        size_ok = True
            gz_ok = re.search(r'GZIP_RC=0', out) is not None
            print('part %s size ok=%s gzip ok=%s' % (tag, size_ok, gz_ok), flush=True)
            if size_ok and gz_ok:
                received = True
                break
        if not received:
            print('guest payload part %s transfer corrupted' % tag, flush=True)
            raise SystemExit('guest payload transfer corrupted')
        g.send("cd /; rm -f /" + tag + "???; /usr/bin/gzip -dc /tmp/payload.tar.gz | /opt/bin/tar xf -; echo INSTALL_RC=$?; rm -f /tmp/payload.tar.gz; sync; sync; echo INSTALL_DONE\n")
        out, _ = g.read_until('INSTALL_DONE', 1800)
        print(out[-1500:], flush=True)
        if 'INSTALL_RC=0' not in out or 'could only write' in out:
            raise SystemExit('guest payload part %s extraction failed' % tag)
    g.send("ls -l /usr/local/mate/bin/mate-panel /usr/share/themes/Menta/gtk-3.0/gtk.css /usr/share/icons/menta/index.theme /usr/local/mate/bin/mate-control-center && echo MATE_INSTALL_OK; echo INSTALL_FINAL\n")
    out, _ = g.read_until('INSTALL_FINAL', 60)
    print(out[-1500:], flush=True)
    if 'MATE_INSTALL_OK' not in out:
        raise SystemExit('guest payload extraction failed')
    # shut the guest down cleanly
    g.send("shutdown -y -g0 -i0 2>/dev/null || init 0\n")
    time.sleep(5)
finally:
    try:
        s = socket.create_connection(('127.0.0.1', mon), timeout=3)
        s.sendall(b'quit\n')
        s.close()
    except Exception:
        pass
    time.sleep(2)
    if q.poll() is None:
        q.kill()
PYEOF
[ -f "$WORKIMG" ] || fail "image build did not produce $WORKIMG"
mv "$WORKIMG" "$IMG"

if [ "$MAKE_ISO" -eq 1 ]; then
    ISODIR="$WORK/image-iso"
    rm -rf "$ISODIR"
    mkdir -p "$ISODIR"
    cp "$IMG" "$ISODIR/$NAME.img"
    cat > "$ISODIR/README.txt" <<'ISOEOF'
ReUnix System V MATE 1.0 (AT&T SVR4.2 / UnixWare 1.0, 32-bit x86, plain C stack)
Desktop environment: MATE components cross-built in C (marco, mate-panel, caja, dbus) with GTK 3 Menta theme.
Boot the .img directly with LEMU QEMU (wd8003 NIC):
  qemu-system-i386 ... -drive file=reunix-sysv-mate-1.0.img,if=none,id=hd0,format=qcow2 ...
The .iso contains a copy of the qcow2 image.
ISOEOF
    if command -v xorriso >/dev/null 2>&1; then
        xorriso -as mkisofs -R -J -V REUNIX_SYSV_MATE \
            -o "$OUTDIR/$NAME.iso" "$ISODIR" >/dev/null 2>&1 || \
            fail "ISO creation failed"
    else
        echo "WARN: xorriso not found; skipping ISO" >&2
    fi
fi

sha256_of() {
    if command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        sha256sum "$1" | awk '{print $1}'
    fi
}
echo "== built images in $OUTDIR"
echo "$IMG $(wc -c < "$IMG" | awk '{print $1}') bytes sha256 $(sha256_of "$IMG")"
if [ -f "$OUTDIR/$NAME.iso" ]; then
    echo "$OUTDIR/$NAME.iso $(wc -c < "$OUTDIR/$NAME.iso" | awk '{print $1}') bytes sha256 $(sha256_of "$OUTDIR/$NAME.iso")"
fi
