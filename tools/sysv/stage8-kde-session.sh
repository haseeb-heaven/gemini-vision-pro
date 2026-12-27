#!/bin/sh
# Stage 8 boot-time KDE 1.1.2 desktop session for UnixWare 1.0 (AT&T SVR4.2).
# Installed as /usr/local/sbin/reunix-desktop and run at boot from
# /etc/rc2.d/S99reunix-desktop (instead of the stock xdm login dialog).
# Starts X :0 and the KDE desktop, then backgrounds the whole session so init
# keeps moving; the disowned children survive because stdin is /dev/null and
# all output goes to /work logs.
set -x
ulimit -f 100000
ulimit -d unlimited

KDEDIR=/work/kde
HOME=/work/kdehome
PATH=/work/kde/bin:/work/reunix/bin:/opt/gcc295/bin:/work/src/qt-1.44/bin:/usr/X/bin:/usr/bin:/usr/sbin:/bin:/sbin
LD_LIBRARY_PATH=/work/kde/lib:/work/src/qt-1.44/lib:/usr/X/lib
DISPLAY=:0
export KDEDIR HOME PATH LD_LIBRARY_PATH DISPLAY

mkdir -p /work/kdehome/Desktop /work/kdehome/.kde /work/kdehome/.kfm

mkentry() {
    fn=$1; exe=$2; nm=$3; cmt=$4
    cat > /work/kdehome/Desktop/$fn <<EOF
# KDE Config File
[KDE Desktop Entry]
BinaryPattern=$exe;
Protocols=file;
Exec=$exe
Icon=exec.xpm
MiniIcon=exec.xpm
Type=Application
Terminal=0
Comment=$cmt
Name=$nm
EOF
}

mkentry MODERN-kedit.kdelnk kedit "MODERN kedit" "MODERN KDE 1.1.2 editor"
mkentry MODERN-kcalc.kdelnk kcalc "MODERN kcalc" "MODERN KDE 1.1.2 calculator"
mkentry MODERN-kfind.kdelnk kfind "MODERN kfind" "MODERN KDE 1.1.2 file finder"
mkentry HYBRID-kvt.kdelnk kvt "HYBRID kvt terminal" "HYBRID KDE terminal running AT and T Unix sh"
mkentry ORIGINAL-ATandT-xterm.kdelnk xterm "ORIGINAL AT and T xterm" "ORIGINAL AT and T Unix X11R5 terminal"

# Session lock and logout launchers using the original UnixWare hooks:
#   ORIGINAL /usr/X/bin/xlock  - X11R5 screen locker, setuid root, /etc/shadow auth
#   ORIGINAL /usr/X/bin/xdm    - AT&T System V display manager (login after logout)
if [ -x /usr/X/bin/xlock ]; then
    mkentry ORIGINAL-xlock.kdelnk /usr/X/bin/xlock \
        "ORIGINAL Lock Screen (xlock)" "ORIGINAL AT and T System V X11R5 xlock; unlock with the account password"
fi
if [ -x /usr/X/bin/xdm ]; then
    mkdir -p /work/reunix/bin
    cat > /work/reunix/bin/reunix-logout.sh <<'EOF'
#!/bin/sh
# ReUnix SVR4 KDE logout: end the KDE 1.1.2 desktop session and hand :0 to AT&T xdm.
for p in `ps -ef | awk '$8 == "kwm" || $8 == "kpanel" || $8 == "krootwm" || $8 == "kfm" || $8 == "kvt" || $8 == "kedit" || $8 == "kcalc" || $8 == "kfind" || $8 == "/usr/X/bin/X" {print $2}'`; do
    kill $p 2>/dev/null
done
sleep 2
if ps -ef | grep xdm | grep -v grep >/dev/null 2>&1; then
    :
else
    /usr/X/bin/xdm < /dev/null > /work/xdm-logout.log 2>&1 &
fi
EOF
    chmod 755 /work/reunix/bin/reunix-logout.sh
    mkentry ORIGINAL-xdm-logout.kdelnk /work/reunix/bin/reunix-logout.sh \
        "ORIGINAL Log Out (xdm login)" "ORIGINAL AT and T System V xdm login after ending the KDE session"
fi

# ReUnix HYBRID apps (reunix-ed / reunix-fm / reunix-apps) when installed.
if [ -x /work/reunix/bin/reunix-ed ]; then
    mkentry HYBRID-reunix-ed.kdelnk /work/reunix/bin/reunix-editor.sh \
        "HYBRID ReUnix Editor (ATandT ed)" "HYBRID C11 Xlib front-end driving original ATandT System V /usr/bin/ed"
    mkentry HYBRID-reunix-fm.kdelnk /work/reunix/bin/reunix-files.sh \
        "HYBRID ReUnix Files (ls/cp/mv)" "HYBRID C11 Xlib front-end driving original ATandT System V ls/cp/mv/tar/compress"
    mkentry HYBRID-reunix-apps.kdelnk /work/reunix/bin/reunix-apps \
        "ReUnix App Launcher" "ORIGINAL / MODERN / HYBRID provenance launcher"
    mkentry ORIGINAL-ed.kdelnk /work/reunix/bin/reunix-orig-ed.sh \
        "ORIGINAL ed (ATandT Unix)" "ORIGINAL ATandT System V /usr/bin/ed"
fi
if [ -d /work/kde/share/applnk/ReUnix ]; then
    for f in /work/kde/share/applnk/ReUnix/*.kdelnk; do
        [ -f "$f" ] && cp "$f" /work/kdehome/Desktop/"`basename $f`"
    done
fi

cat > /work/kdehome/Desktop/WELCOME.txt << 'EOF'
ReUnix - AT&T System V + real KDE 1.1.2 (Stage 8 autostart)
===========================================================
OS base: AT&T UnixWare 1.0 (SVR4.2-derived), i386, QEMU 96 MB
Desktop: KDE 1.1.2 (kwm, kpanel, kfm, krootwm, kvt, kedit, kcalc, kfind)
Apps labelled ORIGINAL (AT&T Unix), MODERN (KDE), HYBRID (KDE + AT&T tool).
EOF

# Stop any previous KDE/X session on :0 (including a stock xdm if present).
for p in `ps -ef | awk '$8 == "kwm" || $8 == "kpanel" || $8 == "krootwm" || $8 == "kfm" || $8 == "kvt" || $8 == "kedit" || $8 == "kcalc" || $8 == "/usr/X/bin/X" || $8 == "/usr/X/bin/xdm" || $8 == "xdm" {print $2}'`; do
    kill -9 $p 2>/dev/null
done
sleep 1

/usr/X/bin/X :0 -xnetaccess on </dev/null > /work/x-s8.log 2>&1 &
sleep 4
kfm </dev/null > /work/kfm-s8.log 2>&1 &
sleep 1
krootwm </dev/null > /work/krootwm-s8.log 2>&1 &
sleep 1
kpanel </dev/null > /work/kpanel-s8.log 2>&1 &
sleep 1
kwm </dev/null > /work/kwm-s8.log 2>&1 &
sleep 4
kvt -e /bin/sh -c "uname -a; echo ReUnix on AT and T UnixWare 1.0 with KDE 1.1.2; echo HYBRID kvt running the AT and T Bourne shell; sleep 600" </dev/null > /work/kvt-s8.log 2>&1 &
sleep 1
kedit /work/kdehome/Desktop/WELCOME.txt </dev/null > /work/kedit-s8.log 2>&1 &
sleep 1
kcalc </dev/null > /work/kcalc-s8.log 2>&1 &
sleep 1
kfm /work/kdehome/Desktop </dev/null > /work/kfmwin-s8.log 2>&1 &
sleep 1
echo SESSION_STARTED
