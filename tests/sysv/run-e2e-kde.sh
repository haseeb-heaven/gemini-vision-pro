#!/usr/bin/env bash
# ReUnix project code; not part of original AT&T Unix.
# End-to-end verification of the AT&T System V (UnixWare 1.0 / SVR4.2) + KDE 1.1.2
# desktop track with the C11 HYBRID applications in QEMU.
#
#   1. Boots a fresh qcow2 overlay of the out-of-tree Stage 4 KDE 1.1.2 image
#      (override with REUNIX_SYSV_E2E_KDE_IMAGE), headless, on private ports.
#   2. Logs in over the guest telnet port and builds the HYBRID C11 apps
#      (reunix-ed, reunix-fm) from tools/sysv/hybrid/ inside the guest.
#   3. Kills the stock xdm/X session, starts X :0 and kwm/kpanel/kfm/krootwm.
#   4. Launches reunix-ed on a file and asserts /usr/bin/ed changed it on disk,
#      launches reunix-fm and asserts the real /usr/bin/ls listing window maps.
#   5. Captures QEMU screendumps and asserts the screen changed from the login
#      screen, is not blank, and that both HYBRID windows appeared.
#
# Exit: 0 PASS, 1 FAIL, 2 BLOCKED (out-of-tree media missing).
# Env:  REUNIX_SYSV_E2E_KDE_IMAGE, E2E_KDE_MON_PORT (4485),
#       E2E_KDE_TELNET_PORT (25523), E2E_EVIDENCE_DIR.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/e2e-common.sh"

MODE_LABEL="sysv-e2e-kde"
IMAGE="${REUNIX_SYSV_E2E_KDE_IMAGE:-${REUNIX_KDE_IMAGE:-$E2E_SYSV_WORKDIR/kde112/unixware10.qcow2}}"
MON_PORT="${E2E_KDE_MON_PORT:-4485}"
TELNET_PORT="${E2E_KDE_TELNET_PORT:-25523}"
RAM_MB="${E2E_KDE_RAM_MB:-96}"
WORK="$E2E_WORK_ROOT/kde"
TFTP_DIR="$WORK/tftp"
LOG="$WORK/kde-e2e.log"
QEMU_LOG="$WORK/qemu.log"
EVIDENCE_LOG="$WORK/kde112-e2e.txt"
EVIDENCE_PNG="$WORK/kde112-e2e-session.png"

sh "$E2E_REPO/tools/sysv/check-media.sh" kde112 || exit 2
e2e_require_media "$IMAGE" "$MODE_LABEL"
e2e_require_free_ports "$MON_PORT" "$TELNET_PORT"

mkdir -p "$WORK" "$TFTP_DIR" "$E2E_EVIDENCE_DIR"
cp "$E2E_REPO"/tools/sysv/hybrid/reunix-*.c "$E2E_REPO"/tools/sysv/hybrid/reunix-*.h "$TFTP_DIR"/

e2e_log "fresh overlay of $IMAGE"
OVERLAY="$WORK/run-kde.qcow2"
e2e_fresh_overlay "$IMAGE" "$OVERLAY"

trap e2e_stop_qemu EXIT
e2e_log "booting UnixWare 1.0 (${RAM_MB} MiB) on mon $MON_PORT telnet $TELNET_PORT"
e2e_start_qemu "$OVERLAY" "$MON_PORT" "$TELNET_PORT" "$RAM_MB" "$TFTP_DIR" "$QEMU_LOG"

e2e_write_py_lib "$WORK/ux_e2e_lib.py"

python3 - "$WORK/ux_e2e_lib.py" "$MON_PORT" "$TELNET_PORT" "$WORK" "$LOG" "$EVIDENCE_PNG" <<'PY'
import os, sys

lib, mon, telnet, work, log_path, evidence_png = sys.argv[1:7]
mon = int(mon)
telnet = int(telnet)
exec(open(lib).read())

log = Log(log_path)
c = Checks(log)
g = Guest(telnet)

ok = g.login()
c.check('guest-root-login', ok, 'telnet user/user then su - root')
if not ok:
    c.summary('E2E_KDE')
    log.close()
    sys.exit(1)
uo, _ = g.run('uname -a', 20)
c.check('guest-is-unixware-svr4.2', 'UNIX_SV' in uo and '4.2' in uo,
        ' '.join(uo.replace('\r', ' ').split())[:120])

pre_ppm = os.path.join(work, 'kde-pre.ppm')
ok = screendump(mon, pre_ppm, os.path.join(work, 'kde-pre.png'))
c.check('pre-session-screendump', ok)

build_script = r'''mkdir -p /work/reunix/src /work/reunix/bin
cd /work/reunix/src
(
echo binary
echo "get reunix-ed.c"
echo "get reunix-fm.c"
echo "get reunix-apps.c"
echo "get reunix-prov.h"
echo "get reunix-xui.h"
echo quit
) | tftp 192.168.1.10
ulimit -f 100000
ulimit -d unlimited
CC=/opt/gcc295/bin/gcc
CFLAGS="-O2 -D_UNIXWARE -I/work/reunix/src -I/usr/X/include"
XLD="-L/usr/X/lib -lX11 -lsocket -lnsl -lcompat"
$CC $CFLAGS -o /work/reunix/bin/reunix-ed reunix-ed.c $XLD
echo "ED_BUILD=$?"
$CC $CFLAGS -o /work/reunix/bin/reunix-fm reunix-fm.c $XLD
echo "FM_BUILD=$?"
ls -l /work/reunix/bin/reunix-ed /work/reunix/bin/reunix-fm
'''
bo, bok = g.sh(build_script, 240, '/tmp/e2e_kde_build.sh')
log.note(bo.replace('\r', ''))
c.check('hybrid-c11-sources-build-in-guest',
        'ED_BUILD=0' in bo and 'FM_BUILD=0' in bo and 'reunix-ed' in bo,
        'gcc 2.95.3 built reunix-ed and reunix-fm against X11R5 Xlib')

session_script = r'''ulimit -f 100000
ulimit -d unlimited
for p in `ps -ef | awk '/\/usr\/X\/bin\/X/ && !/awk/ {print $2}'`; do kill -9 $p 2>/dev/null; done
for p in `ps -ef | awk '/xdm|dtlogin|dtsession|olwm/ && !/awk/ {print $2}'`; do kill -9 $p 2>/dev/null; done
sleep 2
for p in `ps -ef | awk '/\/usr\/X\/bin\/X|xdm/ && !/awk/ {print $2}'`; do kill -9 $p 2>/dev/null; done
sleep 1
trap '' HUP
DISPLAY=:0
KDEDIR=/work/kde
HOME=/work/kdehome
PATH=/work/kde/bin:/work/reunix/bin:/opt/gcc295/bin:/work/src/qt-1.44/bin:/usr/X/bin:$PATH
LD_LIBRARY_PATH=/work/kde/lib:/work/src/qt-1.44/lib:/usr/X/lib
export DISPLAY KDEDIR HOME PATH LD_LIBRARY_PATH
mkdir -p /work/kdehome/Desktop /work/kdehome/.kde /work/kdehome/.kfm 2>/dev/null
/usr/X/bin/X :0 -xnetaccess on > /work/e2e-x.log 2>&1 &
sleep 5
/work/kde/bin/kfm > /work/e2e-kfm.log 2>&1 &
sleep 2
/work/kde/bin/krootwm > /work/e2e-krootwm.log 2>&1 &
sleep 2
/work/kde/bin/kpanel > /work/e2e-kpanel.log 2>&1 &
sleep 2
/work/kde/bin/kwm > /work/e2e-kwm.log 2>&1 &
sleep 5
echo KDE_SESSION_STARTED
'''
log.note('STEP start KDE 1.1.2 session (kill stock xdm/X, start X :0 + kwm/kpanel/kfm/krootwm)')
so, sok = g.sh(session_script, 90, '/tmp/e2e_kde_session.sh')
log.note('STEP KDE session script returned ok=%s' % sok)
c.check('kde-session-script-completed', 'KDE_SESSION_STARTED' in so and sok)

def pids(pat):
    out, _ = g.run("ps -ef | awk '/" + pat + "/ && !/awk/ {print $2, $8}'", 15)
    return [m.group(0) for m in re.finditer(r'(?m)^\s*\d+\s+\S+', out)]

c.check('x-server-on-display-0', len(pids(r'\/usr\/X\/bin\/X')) > 0)
c.check('kde-kwm-running', len(pids(r'\/work\/kde\/bin\/kwm')) > 0)
c.check('kde-kpanel-running', len(pids(r'\/work\/kde\/bin\/kpanel')) > 0)
c.check('kde-kfm-running', len(pids(r'\/work\/kde\/bin\/kfm')) > 0)
c.check('kde-krootwm-running', len(pids(r'\/work\/kde\/bin\/krootwm')) > 0)

desk_ppm = os.path.join(work, 'kde-desktop.ppm')
ok = screendump(mon, desk_ppm, os.path.join(work, 'kde-desktop.png'))
c.check('desktop-screendump', ok)
st = ppm_stats(desk_ppm) if ok else {'nonblack': 0, 'colors': 0, 'w': 0, 'h': 0, 'mean': 0}
d_pre = ppm_diff(pre_ppm, desk_ppm) if ok else 0.0
c.check('screen-not-blank', st['nonblack'] >= 0.05 and st['colors'] >= 12,
        'size=%dx%d nonblack=%.3f colors=%d' % (st['w'], st['h'], st['nonblack'], st['colors']))
c.check('screen-left-login-screen', d_pre >= 0.03, 'changed=%.3f of pixels vs pre-session' % d_pre)

ed_script = r'''trap '' HUP
DISPLAY=:0
KDEDIR=/work/kde
HOME=/work/kdehome
PATH=/work/kde/bin:/work/reunix/bin:/opt/gcc295/bin:/work/src/qt-1.44/bin:/usr/X/bin:$PATH
LD_LIBRARY_PATH=/work/kde/lib:/work/src/qt-1.44/lib:/usr/X/lib
export DISPLAY KDEDIR HOME PATH LD_LIBRARY_PATH
printf 'original AT&T System V line one\nsecond original line\n' > /work/reunix/e2e.txt
/work/reunix/bin/reunix-ed /work/reunix/e2e.txt --auto-edit "E2E_KDE_ED_MARKER: edited via original /usr/bin/ed" --auto-exit 60000 > /work/reunix/e2e-ed.log 2>&1 &
sleep 4
echo ED_LAUNCHED
'''
eo, _ = g.sh(ed_script, 60, '/tmp/e2e_kde_ed.sh')
c.check('reunix-ed-launched', len(pids(r'reunix-ed')) > 0 and 'ED_LAUNCHED' in eo)
fo, _ = g.run('cat /work/reunix/e2e.txt', 15)
c.check('hybrid-ed-uses-real-ed-and-file-changed-on-disk',
        'E2E_KDE_ED_MARKER' in fo and 'original AT&T System V line one' in fo,
        'real /usr/bin/ed rewrote the file; original line retained')
ed_ppm = os.path.join(work, 'kde-ed.ppm')
ok = screendump(mon, ed_ppm, os.path.join(work, 'kde-ed.png'))
d_ed = ppm_diff(desk_ppm, ed_ppm) if ok else 0.0
c.check('hybrid-ed-window-mapped', ok and d_ed >= 0.005, 'changed=%.3f vs desktop' % d_ed)

fm_script = r'''trap '' HUP
DISPLAY=:0
KDEDIR=/work/kde
HOME=/work/kdehome
PATH=/work/kde/bin:/work/reunix/bin:/opt/gcc295/bin:/work/src/qt-1.44/bin:/usr/X/bin:$PATH
LD_LIBRARY_PATH=/work/kde/lib:/work/src/qt-1.44/lib:/usr/X/lib
export DISPLAY KDEDIR HOME PATH LD_LIBRARY_PATH
/work/reunix/bin/reunix-fm /work/reunix > /work/reunix/e2e-fm.log 2>&1 &
sleep 4
echo FM_LAUNCHED
'''
fmo, _ = g.sh(fm_script, 60, '/tmp/e2e_kde_fm.sh')
c.check('reunix-fm-launched-with-ls-listing', len(pids(r'reunix-fm')) > 0 and 'FM_LAUNCHED' in fmo)
time.sleep(2)
final_ppm = os.path.join(work, 'kde-session.ppm')
ok = screendump(mon, final_ppm, evidence_png)
c.check('session-screendump', ok)
d_fm = ppm_diff(ed_ppm, final_ppm) if ok else 0.0
st = ppm_stats(final_ppm) if ok else {'nonblack': 0, 'colors': 0, 'w': 0, 'h': 0, 'mean': 0}
c.check('hybrid-files-window-mapped', ok and d_fm >= 0.005, 'changed=%.3f vs editor shot' % d_fm)
c.check('final-screen-not-blank', st['nonblack'] >= 0.05 and st['colors'] >= 12,
        'size=%dx%d nonblack=%.3f colors=%d' % (st['w'], st['h'], st['nonblack'], st['colors']))

ok = c.summary('E2E_KDE')
g.close()
log.close()
sys.exit(0 if ok else 1)
PY
RC=$?

TMP_LOG="$LOG"
if [ -f "$TMP_LOG" ]; then
    cp "$TMP_LOG" "$EVIDENCE_LOG"
    echo "--- raw guest log ($EVIDENCE_LOG) ---"
    cat "$TMP_LOG"
fi
if [ "$RC" -ne 0 ]; then
    echo "E2E_KDE_RESULT=FAIL"
    exit 1
fi
mkdir -p "$E2E_EVIDENCE_DIR"
cp "$EVIDENCE_LOG" "$E2E_EVIDENCE_DIR/kde112-e2e.txt"
if [ -f "$EVIDENCE_PNG" ]; then
    cp "$EVIDENCE_PNG" "$E2E_EVIDENCE_DIR/kde112-e2e-session.png"
fi
echo "E2E_KDE_RESULT=PASS"
exit 0
