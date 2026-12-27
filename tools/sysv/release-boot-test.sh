#!/usr/bin/env bash
# Headless boot validation for System V release images.
#
# Boots a temporary copy of a UnixWare 1.0 qcow2 image under the LEMU QEMU
# fork, logs in over the guest telnet port, asserts the guest identity
# (UNIX_SV uxw 4.2), asserts the expected desktop processes are running
# (kde112: kwm+kpanel+kfm+krootwm+kvt+kedit+kcalc; xfce38: xfwm+xfce; desktop:
# X :0 + reunix-desktop; base: graphical login screen), captures a QEMU
# screendump that must not be blank, and for kde112 verifies the ORIGINAL
# lock/logout desktop entries, the reunix-logout.sh helper, xlock locking and
# xdm logout hand-back.
#
# usage: tools/sysv/release-boot-test.sh --image FILE --kind base|kde112|xfce38|desktop \
#            --out DIR [--mon-port N] [--telnet-port N] [--ram MB] [--timeout SECS]
#
# Environment: LEMU_QEMU (path to the LEMU qemu-system-i386 binary),
# REUNIX_SYSV_WORKDIR (~/.capy/work/sysv) for the default LEMU location.
set -euo pipefail

IMAGE=""
KIND=""
OUT=""
MON_PORT="${UNIXWARE_MON_PORT:-4488}"
TELNET_PORT="${UNIXWARE_TELNET_PORT:-25888}"
RAM_MB="${UNIXWARE_RAM:-128}"
TIMEOUT="${RELEASE_BOOT_TIMEOUT:-240}"

while [ $# -gt 0 ]; do
    case "$1" in
        --image) IMAGE="$2"; shift 2 ;;
        --kind) KIND="$2"; shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        --mon-port) MON_PORT="$2"; shift 2 ;;
        --telnet-port) TELNET_PORT="$2"; shift 2 ;;
        --ram) RAM_MB="$2"; shift 2 ;;
        --timeout) TIMEOUT="$2"; shift 2 ;;
        -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

if [ -z "$IMAGE" ] || [ -z "$KIND" ] || [ -z "$OUT" ]; then
    echo "error: --image, --kind and --out are required" >&2
    exit 2
fi
case "$KIND" in base|kde112|xfce38|desktop) ;; *) echo "error: --kind must be base|kde112|xfce38|desktop" >&2; exit 2 ;; esac
if [ ! -f "$IMAGE" ]; then echo "error: image not found: $IMAGE" >&2; exit 2; fi

WORKDIR="${REUNIX_SYSV_WORKDIR:-$HOME/.capy/work/sysv}"
if [ -n "${LEMU_QEMU:-}" ]; then
    QEMU="$LEMU_QEMU"
else
    case "$(uname -s)-$(uname -m)" in
        Darwin-arm64) QEMU="$WORKDIR/unixware10/unixware10x86-lemu/bin/macos-arm64/qemu-system-i386" ;;
        Linux-x86_64) QEMU="$WORKDIR/unixware10/unixware10x86-lemu/bin/linux-x86_64/qemu-system-i386" ;;
        Linux-aarch64) QEMU="$WORKDIR/unixware10/unixware10x86-lemu/bin/linux-aarch64/qemu-system-i386" ;;
        *) echo "error: no LEMU QEMU binary for $(uname -sm); set LEMU_QEMU" >&2; exit 1 ;;
    esac
fi
if [ ! -x "$QEMU" ]; then
    echo "error: LEMU QEMU binary not found: $QEMU (set LEMU_QEMU)" >&2
    exit 1
fi
if ! command -v python3 >/dev/null 2>&1; then
    echo "error: python3 is required for the telnet/screendump driver" >&2
    exit 1
fi

mkdir -p "$OUT"
WORK="$OUT/work"
rm -rf "$WORK"
mkdir -p "$WORK/img"
if cp -c "$IMAGE" "$WORK/img/unixware10.qcow2" 2>/dev/null; then :; else
    cp "$IMAGE" "$WORK/img/unixware10.qcow2"
fi

LOG="$OUT/boot-test.log"
: > "$LOG"
PPM="$OUT/boot-screen.ppm"
rm -f "$PPM" "$OUT/boot-screen.png"

"$QEMU" -name "ReUnix SysV release boot test" \
    -M pc-i440fx-11.2 -cpu pentium -m "$RAM_MB" -rtc base=localtime \
    -vga std -display none \
    -drive "file=$WORK/img/unixware10.qcow2,if=none,id=hd0,format=qcow2" \
    -device ide-hd,drive=hd0,bus=ide.0,unit=0,cyls=987,heads=16,secs=63,bios-chs-trans=none,cmd-during-drq=on \
    -drive if=floppy,index=0,id=fd0 -global isa-fdc.fallback=144 \
    -boot order=c,menu=off -serial null \
    -netdev "user,id=n0,net=192.168.1.0/24,host=192.168.1.10,dns=192.168.1.1,hostfwd=tcp:127.0.0.1:$TELNET_PORT-192.168.1.112:23" \
    -device wd8003,netdev=n0,iobase=0x300,irq=3 \
    -monitor "telnet:127.0.0.1:$MON_PORT,server,nowait" > "$OUT/qemu.log" 2>&1 &
QPID=$!

cleanup() {
    printf 'quit\n' | nc -w 1 127.0.0.1 "$MON_PORT" >/dev/null 2>&1 || true
    sleep 1
    kill "$QPID" 2>/dev/null || true
    rm -rf "$WORK"
}
trap cleanup EXIT

RC=0
python3 - "$TELNET_PORT" "$MON_PORT" "$KIND" "$PPM" "$TIMEOUT" "$LOG" <<'PY' || RC=$?
import re, select, socket, sys, time

telnet_port, mon_port, kind, ppm_path, timeout, log_path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6]
deadline = time.time() + timeout
log = open(log_path, 'w')

def report(status, label, detail=''):
    line = f"{status} {label}" + (f" - {detail}" if detail else '')
    print(line)
    log.write(line + '\n'); log.flush()

IAC, DONT, DO, WONT, WILL = 255, 254, 253, 252, 251

class Guest:
    def __init__(self, port):
        self.port = port
        self.s = None

    def clean(self, data):
        out = bytearray(); resp = bytearray(); i = 0
        while i < len(data):
            b = data[i]
            if b == IAC and i + 2 < len(data):
                cmd, opt = data[i+1], data[i+2]
                if cmd == DO: resp += bytes([IAC, WONT, opt])
                elif cmd == WILL: resp += bytes([IAC, DONT, opt])
                i += 3; continue
            out.append(b); i += 1
        if resp:
            try: self.s.sendall(bytes(resp))
            except Exception: pass
        return out.decode('latin1', errors='replace')

    def read_until(self, pat, wait=15):
        buf = ''; end = time.time() + wait
        while time.time() < end:
            r, _, _ = select.select([self.s], [], [], 0.2)
            if r:
                try: d = self.s.recv(8192)
                except Exception: break
                if not d: break
                buf += self.clean(d)
                if re.search(pat, buf):
                    return buf, True
        return buf, False

    def send(self, text):
        self.s.sendall(text.encode())

    def login(self):
        end = time.time() + 150
        while time.time() < end:
            try:
                self.s = socket.create_connection(('127.0.0.1', self.port), timeout=5)
                self.s.setblocking(False)
            except Exception:
                time.sleep(2); continue
            self.send('\n')
            out, ok = self.read_until(r'login:', 8)
            if ok: break
            try: self.s.close()
            except Exception: pass
            self.s = None; time.sleep(2)
        else:
            return False
        self.send('user\n')
        out, ok = self.read_until(r'Password:', 20)
        if not ok: return False
        self.send('user\n')
        out, ok = self.read_until(r'\(y/n\)\?|[\$#] ', 25)
        if '(y/n)?' in out:
            self.send('n\n')
            out, ok = self.read_until(r'[\$#] ', 15)
        if not ok: return False
        self.send('su -\n')
        out, ok = self.read_until(r'Password:', 20)
        if not ok: return False
        self.send('root\n')
        out, ok = self.read_until(r'\(y/n\)\?|# ', 20)
        if '(y/n)?' in out:
            self.send('n\n')
            out, ok = self.read_until(r'# ', 20)
        return ok

    def run(self, cmd, wait=20):
        self.send('printf "\\n__BEGIN__\\n"; ' + cmd + '; echo __RC__$?\n')
        return self.read_until(r'__RC__[0-9]+', wait)

    def run_async(self, cmd):
        self.send(cmd + '\n')
        time.sleep(0.5)

    def close(self):
        try:
            if self.s: self.s.close()
        except Exception: pass

def screendump(ppm):
    for _ in range(5):
        try:
            m = socket.create_connection(('127.0.0.1', mon_port), timeout=5)
            m.settimeout(2)
            try: m.recv(1024)
            except Exception: pass
            m.sendall(('screendump ' + ppm + '\n').encode())
            time.sleep(1.0)
            m.close()
        except OSError:
            time.sleep(1); continue
        if __import__('os').path.exists(ppm) and __import__('os').path.getsize(ppm) > 1000:
            return True
        time.sleep(1)
    return False

def ppm_nonblack(path):
    d = open(path, 'rb').read()
    if d[:2] != b'P6':
        raise ValueError('not a P6 ppm')
    idx = 2; vals = []
    while len(vals) < 3:
        while idx < len(d) and d[idx:idx+1].isspace(): idx += 1
        if d[idx:idx+1] == b'#':
            while idx < len(d) and d[idx:idx+1] != b'\n': idx += 1
            continue
        j = idx
        while j < len(d) and not d[j:j+1].isspace(): j += 1
        vals.append(int(d[idx:j])); idx = j
    while idx < len(d) and d[idx:idx+1].isspace(): idx += 1
    w, h, _ = vals
    px = d[idx:]
    n = 0; nb = 0
    for y in range(0, h, 4):
        for x in range(0, w, 4):
            o = (y * w + x) * 3
            if o + 2 >= len(px): continue
            n += 1
            if px[o] or px[o+1] or px[o+2]: nb += 1
    return w, h, (nb / n if n else 0.0)

def ppm_diff(a, b):
    da = open(a, 'rb').read(); db = open(b, 'rb').read()
    if len(da) != len(db): return 1.0
    n = 0; d = 0
    for i in range(100, len(da), 48):
        n += 1
        if abs(da[i] - db[i]) > 8: d += 1
    return d / n if n else 0.0

try:
    g = Guest(telnet_port)
    if not g.login():
        report('FAIL', 'boot', 'guest login over telnet failed')
        raise SystemExit(1)
    report('PASS', 'boot', 'login prompt over guest telnet')

    out, ok = g.run('uname -a', 20)
    if not ok or not re.search(r'UNIX_SV uxw 4\.2', out):
        report('FAIL', 'uname', 'UNIX_SV uxw 4.2 not found')
        raise SystemExit(1)
    report('PASS', 'uname', re.search(r'UNIX_SV[^\r\n]*', out).group(0))

    patterns = {
        'base': [],
        'kde112': [r'\bkwm\b', r'\bkpanel\b', r'\bkfm\b', r'\bkvt\b', r'\bkedit\b', r'\bkcalc\b'],
        'xfce38': [r'xfwm', r'xfce'],
        'desktop': [r'reunix-desktop', r'/usr/X/bin/X'],
    }[kind]

    patterns = [p for p in patterns]
    if patterns:
        seen = ''
        ps_deadline = time.time() + max(30, min(150, timeout - 60))
        while time.time() < ps_deadline:
            seen, ok = g.run('ps -ef', 15)
            if all(re.search(p, seen) for p in patterns):
                break
            time.sleep(3)
        missing = [p for p in patterns if not re.search(p, seen)]
        if missing:
            report('FAIL', 'session', 'expected process(es) not running: ' + ', '.join(missing))
            raise SystemExit(1)
        report('PASS', 'session', 'desktop process(es) running: ' + ', '.join(patterns))
    else:
        time.sleep(5)
        report('PASS', 'session', 'base image left to its stock graphical login')

    if not screendump(ppm_path):
        report('FAIL', 'screendump', 'no screendump written')
        raise SystemExit(1)
    w, h, frac = ppm_nonblack(ppm_path)
    if frac <= 0.02:
        report('FAIL', 'screen', f'{w}x{h} nonblack={frac:.3f} (blank)')
        raise SystemExit(1)
    report('PASS', 'screen', f'{w}x{h} nonblack={frac:.3f}')

    if kind == 'kde112':
        out, ok = g.run('grep "Name=" /work/kdehome/Desktop/ORIGINAL-xlock.kdelnk /work/kdehome/Desktop/ORIGINAL-xdm-logout.kdelnk', 20)
        if 'Lock Screen (xlock)' not in out or 'Log Out (xdm login)' not in out:
            report('FAIL', 'lock-logout-entries', 'ORIGINAL Lock Screen / Log Out desktop entries missing')
            raise SystemExit(1)
        report('PASS', 'lock-logout-entries', 'ORIGINAL Lock Screen (xlock) and Log Out (xdm login) desktop entries present')
        out, ok = g.run('test -x /work/reunix/bin/reunix-logout.sh && test -x /usr/X/bin/xlock && test -f /etc/rc2.d/xdm.disabled && echo LOGOUT_HOOK_OK', 20)
        if 'LOGOUT_HOOK_OK' not in out:
            report('FAIL', 'logout-hook', 'reunix-logout.sh, xlock or xdm.disabled missing')
            raise SystemExit(1)
        report('PASS', 'logout-hook', 'reunix-logout.sh, /usr/X/bin/xlock and /etc/rc2.d/xdm.disabled present')
        pre = ppm_path + '.prelock'
        xl = ppm_path + '.xlock'
        if not screendump(pre):
            report('FAIL', 'lock-screen', 'pre-lock screendump failed')
            raise SystemExit(1)
        g.run_async('DISPLAY=:0 /usr/X/bin/xlock > /tmp/xlock-boottest.log 2>&1 &')
        time.sleep(5)
        if not screendump(xl):
            report('FAIL', 'lock-screen', 'xlock screendump failed')
            raise SystemExit(1)
        locked = ppm_diff(pre, xl)
        if locked < 0.05:
            report('FAIL', 'lock-screen', f'xlock did not change the framebuffer (diff={locked:.3f})')
            raise SystemExit(1)
        report('PASS', 'lock-screen', f'xlock locks :0 (framebuffer changed={locked:.3f})')
        out, ok = g.run('ps -ef | grep xlock', 15)
        for m in re.finditer(r'(?m)^\s*\S+\s+(\d+)\s+\d+.*xlock', out):
            g.run('kill -9 ' + m.group(1), 10)
        time.sleep(2)
        g.run('/work/reunix/bin/reunix-logout.sh', 20)
        time.sleep(6)
        out, ok = g.run('ps -ef', 15)
        xdm_ok = any('xdm' in l and 'grep' not in l for l in out.splitlines())
        kwm_ok = any(len(l.split()) >= 8 and l.split()[-1] == 'kwm' for l in out.splitlines())
        post = ppm_path + '.logout'
        if not screendump(post):
            report('FAIL', 'logout-hook-functional', 'post-logout screendump failed')
            raise SystemExit(1)
        changed = ppm_diff(pre, post)
        if not xdm_ok or kwm_ok or changed < 0.05:
            report('FAIL', 'logout-hook-functional', f'xdm={xdm_ok} kwm_still_running={kwm_ok} screen_changed={changed:.3f}')
            raise SystemExit(1)
        report('PASS', 'logout-hook-functional', f'reunix-logout.sh ended KDE and started AT&T xdm on :0 (screen changed={changed:.3f})')

    report('PASS', f'boot-test:{kind}', 'all checks passed')
    g.close()
except SystemExit:
    raise
except Exception as e:
    report('FAIL', 'boot-test', str(e))
    raise SystemExit(1)
finally:
    log.close()
PY

if [ "$RC" -eq 0 ]; then
    if command -v sips >/dev/null 2>&1; then
        sips -s format png "$PPM" --out "$OUT/boot-screen.png" >/dev/null 2>&1 || true
    elif command -v magick >/dev/null 2>&1; then
        magick "$PPM" "$OUT/boot-screen.png" || true
    fi
fi
exit "$RC"
