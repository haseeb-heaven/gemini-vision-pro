#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Prove QEMU PS/2 mouse and keyboard input reaches the X11 client in the
# UnixWare 1.0 guest: mouse motion and clicks open a client menu, click a
# second window to move focus, and keyboard typing reaches the focused window.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="${REUNIX_SVR4_OUT:-$ROOT/build-x86/svr4}"
WORK="${REUNIX_SVR4_INPUT_WORK:-$OUT/guest-x11-input}"
TFTP="${REUNIX_SVR4_INPUT_TFTP:-$OUT/tftp-x11-input}"
KIT="${REUNIX_UNIXWARE_KIT:-$HOME/.capy/work/sysv/unixware10/unixware10x86-lemu}"
QEMU="${REUNIX_QEMU:-$KIT/bin/macos-arm64/qemu-system-i386}"
IMAGE="${REUNIX_SVR4_PROBE_IMAGE:-$KIT/unixware10.qcow2}"
MON_PORT="${REUNIX_SVR4_INPUT_MON_PORT:-4768}"
TELNET_PORT="${REUNIX_SVR4_INPUT_TELNET_PORT:-26768}"
SYSROOT="${REUNIX_SYSROOT:-$ROOT/build-x86/sysroot-s4}"

if [ ! -f "$OUT/Xorg" ]; then
    sh "$ROOT/tools/w3/build-svr4-x11.sh" >&2
fi
sh "$ROOT/tools/w3/build-svr4-sysroot.sh" >/dev/null 2>&1

CC="clang"
CFLAGS="-target i386-unknown-none-elf -march=i486 -m32 -ffreestanding -fno-builtin -fno-stack-protector -fno-pic -fno-pie -nostdinc -DREUNIX_SVR4 -I$SYSROOT/usr/include -I$ROOT/os/user/include -I$ROOT/os/user -I$ROOT/include"
LIBS="$SYSROOT/usr/lib/libpthread.a $SYSROOT/usr/lib/libdl.a $SYSROOT/usr/lib/libc.a"
mkdir -p "$OUT" "$WORK" "$TFTP"
$CC $CFLAGS -c "$ROOT/os/user/v7_crt0.S" -o "$WORK/crt0.o"
$CC $CFLAGS -std=c11 -Os -c "$ROOT/tests/sysv/x11-input-probe.c" -o "$WORK/x11-input-probe.o" 2>/dev/null
ld.lld -m elf_i386 -z norelro -T "$ROOT/os/user/svr4/svr4.ld" \
    -o "$OUT/x11-input-probe" "$WORK/crt0.o" "$WORK/x11-input-probe.o" \
    "$SYSROOT/usr/lib/libX11.a" $LIBS
cp "$OUT/Xorg" "$TFTP/Xorg"
cp "$OUT/x11-input-probe" "$TFTP/x11-input-probe"

REUNIX_INPUT_ROOT="$ROOT" REUNIX_INPUT_TFTP="$TFTP" REUNIX_INPUT_WORK="$WORK" \
REUNIX_INPUT_MON="$MON_PORT" REUNIX_INPUT_TEL="$TELNET_PORT" \
REUNIX_INPUT_QEMU="$QEMU" REUNIX_INPUT_IMAGE="$IMAGE" \
python3 - <<'PYEOF'
import importlib.util, os, re, subprocess, sys, time

ROOT = os.environ['REUNIX_INPUT_ROOT']
spec = importlib.util.spec_from_file_location('w3probe', ROOT + '/tests/sysv/w3-s4-probe.py')
P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
QEMU = os.environ['REUNIX_INPUT_QEMU']
IMAGE = os.environ['REUNIX_INPUT_IMAGE']
WORK = os.environ['REUNIX_INPUT_WORK']
TFTP = os.environ['REUNIX_INPUT_TFTP']
MON = int(os.environ['REUNIX_INPUT_MON'])
TEL = int(os.environ['REUNIX_INPUT_TEL'])

q = subprocess.Popen([
    QEMU, '-name', 'reunix-svr4-x11-input', '-M', 'pc-i440fx-11.2', '-cpu', 'pentium',
    '-m', '256', '-rtc', 'base=localtime', '-vga', 'std', '-display', 'none', '-snapshot',
    '-drive', 'file=%s,if=none,id=hd0,format=qcow2' % IMAGE,
    '-device', 'ide-hd,drive=hd0,bus=ide.0,unit=0,cyls=987,heads=16,secs=63,bios-chs-trans=none,cmd-during-drq=on',
    '-drive', 'if=floppy,index=0,id=fd0', '-global', 'isa-fdc.fallback=144',
    '-boot', 'order=c,menu=off', '-serial', 'null',
    '-netdev', 'user,id=n0,net=192.168.1.0/24,host=192.168.1.10,dns=192.168.1.1,'
               'hostfwd=tcp:127.0.0.1:%d-192.168.1.112:23,tftp=%s' % (TEL, TFTP),
    '-device', 'wd8003,netdev=n0,iobase=0x300,irq=3',
    '-monitor', 'telnet:127.0.0.1:%d,server,nowait' % MON,
], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)

def shot(name):
    ppm = os.path.join(WORK, name + '.ppm')
    if not P.screendump(MON, ppm):
        return False
    P.ppm_to_png(ppm, os.path.join(WORK, name + '.png'))
    try:
        os.remove(ppm)
    except OSError:
        pass
    return True

def click():
    P.monitor_cmd(MON, 'mouse_button 1', 0.5); time.sleep(0.3)
    P.monitor_cmd(MON, 'mouse_button 0', 0.5); time.sleep(0.5)

def keys(*ks):
    for k in ks:
        P.monitor_cmd(MON, 'sendkey ' + k, 0.35); time.sleep(0.25)

def query_pointer(g):
    g.send('DISPLAY=:0 /x11-input-probe --query; echo QEND\n')
    out, _ = g.read_until('QEND', 5)
    for line in out.splitlines():
        m = re.search(r'INPUT_PROBE_QUERY x=(-?\d+) y=(-?\d+)', line)
        if m:
            return int(m.group(1)), int(m.group(2))
    return None

def adjust_to(g, tx, ty):
    for _ in range(12):
        pos = query_pointer(g)
        if pos is None:
            return False
        x, y = pos
        if abs(x - tx) <= 2 and abs(y - ty) <= 2:
            return True
        dx = max(-127, min(127, tx - x))
        dy = max(-127, min(127, ty - y))
        P.monitor_cmd(MON, 'mouse_move %d %d' % (dx, dy), 0.6)
        time.sleep(0.5)
    return False

rc = 1
try:
    g = P.Guest(TEL)
    ok = False
    for _ in range(30):
        try:
            if g.login():
                ok = True
                break
        except Exception:
            pass
        g = P.Guest(TEL); time.sleep(3)
    print('login', ok, flush=True)
    if not ok:
        raise SystemExit(1)
    g.send('cd /; tftp 192.168.1.10 <<EOF\nbinary\nget Xorg\nget x11-input-probe\nquit\nEOF\n')
    out, ok = g.read_until(r'# ', 30)
    print('tftp', ok, flush=True)
    g.send('chmod +x /Xorg /x11-input-probe; DISPLAY=:0 /Xorg > /tmp/xorg.log 2>&1 &\n')
    for _ in range(20):
        time.sleep(1)
        g.send('cat /tmp/xorg.log\n')
        out, _ = g.read_until(r'# ', 5)
        if 'REUNIX_XORG_READY' in out:
            break
    g.send('DISPLAY=:0 /x11-input-probe > /tmp/probe.out 2>&1 &\n')
    time.sleep(3)
    shot('x11-input-before')
    # Window A content origin is (83,82). Click its Menu at local (20,20).
    if not adjust_to(g, 103, 102):
        print('FAIL adjust menu pointer', flush=True)
    click()
    shot('x11-input-menu')
    if not adjust_to(g, 123, 132):
        print('FAIL adjust item pointer', flush=True)
    click()
    # Window B content origin is (423,82); click local (100,100).
    if not adjust_to(g, 523, 182):
        print('FAIL adjust B pointer', flush=True)
    click()
    keys('h', 'i', 'spc', 'o', 'k')
    time.sleep(1)
    shot('x11-input-typed')
    g.send('echo LOG_BEGIN; cat /tmp/probe.out; echo LOG_END; echo XLOG_BEGIN; cat /tmp/xorg.log; echo XLOG_END\n')
    out, _ = g.read_until('XLOG_END', 8)
    for token in ('INPUT_PROBE_MENU_OPEN win=A', 'INPUT_PROBE_MENU_ITEM win=A',
                  'INPUT_PROBE_ACTIVATE win=B', 'INPUT_PROBE_KEY win=B',
                  'INPUT_PROBE_KEY win=B code=43 sym=0x68 ascii=1 ch=h',
                  'INPUT_PROBE_KEY win=B code=31 sym=0x69 ascii=1 ch=i',
                  'INPUT_PROBE_POINTER x=103 y=102', 'INPUT_PROBE_POINTER x=523 y=182',
                  'REUNIX_X11_BUTTON_DOWN x=103 y=102 button=1',
                  'REUNIX_X11_BUTTON_DOWN x=523 y=182 button=1'):
        if token not in out:
            print('FAIL missing marker:', token, flush=True)
            rc = 1
            break
    else:
        print('PASS x11-input', flush=True)
        rc = 0
finally:
    try:
        P.monitor_cmd(MON, 'quit', 0.5)
    except Exception:
        pass
    time.sleep(1)
    q.kill()
sys.exit(rc)
PYEOF
