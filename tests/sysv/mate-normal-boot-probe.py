#!/usr/bin/env python3
# ReUnix project code; not part of original AT&T Unix.
# Boot the ReUnix MATE image headless with no manual steps, wait for the
# desktop session autostart, verify every session component is alive and
# capture a screendump of the real MATE panel (Applications/Places/System
# menu bar and launchers), not the ReUnix X server's built-in bottom panel.
import argparse
import importlib.util
import os
import shutil
import socket
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location(
    'w3probe', os.path.join(ROOT, 'tests/sysv/w3-s4-probe.py'))
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)

COMPONENTS = [('dbus-daemon', 'dbus-dae'),
              ('mate-session', 'mate-ses'),
              ('mate-settings-daemon', 'mate-set'),
              ('marco', 'marco'),
              ('mate-panel', 'mate-pan'),
              ('caja', 'caja')]
SERVER_PANEL_RGB = (22, 27, 34)


def read_ppm(path):
    with open(path, 'rb') as f:
        data = f.read()
    if not data.startswith(b'P6'):
        return None, None, None
    idx = 2
    fields = []
    while len(fields) < 3:
        while idx < len(data) and data[idx:idx + 1] in b' \t\r\n':
            idx += 1
        if data[idx:idx + 1] == b'#':
            while idx < len(data) and data[idx:idx + 1] != b'\n':
                idx += 1
            continue
        start = idx
        while idx < len(data) and data[idx:idx + 1] not in b' \t\r\n':
            idx += 1
        fields.append(int(data[start:idx]))
    idx += 1
    w, h, maxval = fields
    if maxval != 255:
        return None, None, None
    return w, h, data[idx:idx + w * h * 3]


def server_panel_rows(w, h, raw):
    strip = min(28, h)
    rows = []
    for y in range(h - strip, h):
        row = raw[y * w * 3:(y + 1) * w * 3]
        exact = 0
        for x in range(w):
            r, g, b = row[x * 3], row[x * 3 + 1], row[x * 3 + 2]
            if (r, g, b) == SERVER_PANEL_RGB:
                exact += 1
        rows.append(exact)
    return max(rows)


def main():
    parser = argparse.ArgumentParser()
    default_kit = os.path.expanduser('~/.capy/work/sysv/unixware10/unixware10x86-lemu')
    parser.add_argument('--kit', default=os.environ.get('REUNIX_UNIXWARE_KIT', default_kit))
    parser.add_argument('--image', required=True)
    parser.add_argument('--work', required=True)
    parser.add_argument('--shot', required=True)
    parser.add_argument('--mon-port', type=int, default=4793)
    parser.add_argument('--telnet-port', type=int, default=26719)
    parser.add_argument('--ram', default='384')
    parser.add_argument('--settle', type=int, default=20)
    args = parser.parse_args()

    qemu = os.path.join(args.kit, 'bin/macos-arm64/qemu-system-i386')
    if not os.path.isfile(qemu):
        print('SKIP: LEMU qemu-system-i386 not found at', qemu)
        return 2
    os.makedirs(args.work, exist_ok=True)
    copy = os.path.join(args.work, 'mate-normal-boot.qcow2')
    shutil.copyfile(args.image, copy)
    log = open(os.path.join(args.work, 'qemu.log'), 'w')
    q = subprocess.Popen([
        qemu, '-name', 'reunix-mate-normal-boot', '-M', 'pc-i440fx-11.2',
        '-cpu', 'pentium', '-m', args.ram, '-rtc', 'base=localtime',
        '-vga', 'std', '-display', 'none',
        '-drive', 'file=%s,if=none,id=hd0,format=qcow2' % copy,
        '-device', 'ide-hd,drive=hd0,bus=ide.0,unit=0,cyls=987,heads=16,secs=63,bios-chs-trans=none,cmd-during-drq=on',
        '-drive', 'if=floppy,index=0,id=fd0', '-global', 'isa-fdc.fallback=144',
        '-boot', 'order=c,menu=off', '-serial', 'null',
        '-netdev', 'user,id=n0,net=192.168.1.0/24,host=192.168.1.10,dns=192.168.1.1,hostfwd=tcp:127.0.0.1:%d-192.168.1.112:23' % args.telnet_port,
        '-device', 'wd8003,netdev=n0,iobase=0x300,irq=3',
        '-monitor', 'telnet:127.0.0.1:%d,server,nowait' % args.mon_port,
    ], stdout=log, stderr=subprocess.STDOUT)
    ok = True
    try:
        g = P.Guest(args.telnet_port)
        if not g.login():
            print('FAIL: guest login did not complete')
            return 1
        order_text = ''
        end = time.time() + 240
        while time.time() < end:
            g.send('echo BOOT_POLL\n')
            g.read_until('BOOT_POLL', 15)
            g.send('cat /work/reunix-session-order.log 2>/dev/null; echo ORDER_MARK\n')
            out, _ = g.read_until('ORDER_MARK', 20)
            order_text = out
            if 'REUNIX_AUTOSTART_ORDER_END' in order_text:
                break
            time.sleep(10)
        if 'REUNIX_AUTOSTART_ORDER_END' not in order_text:
            print('FAIL: autostart sequence never completed')
            print('\n'.join(l for l in order_text.splitlines()
                            if 'REUNIX_' in l or 'REUNIX' in l))
            return 1
        for line in order_text.replace('\r', '').splitlines():
            if 'REUNIX_' in line:
                print('REUNIX_ORDER: ' + line.strip())
        print('REUNIX_ORDER_ENDED')
        time.sleep(args.settle)
        g.send('ps -ef > /tmp/nb.ps 2>/dev/null; echo PS_DONE\n')
        g.read_until('PS_DONE', 30)
        g.send('cat /tmp/nb.ps; echo PS_MARK\n')
        ps_out, _ = g.read_until('PS_MARK', 30)
        ps_text = ps_out.replace('\r', '')
        for label, pattern in COMPONENTS:
            if pattern in ps_text:
                print('REUNIX_ALIVE ' + label)
            else:
                print('REUNIX_DIED ' + label)
                ok = False
        want_png = args.shot.endswith('.png')
        ppm = args.shot[:-4] + '.ppm' if want_png else args.shot
        if not P.screendump(args.mon_port, ppm):
            print('FAIL: screendump failed')
            return 1
        if want_png and not P.ppm_to_png(ppm, args.shot):
            print('FAIL: screendump conversion failed')
            return 1
        print('SCREENDUMP ' + args.shot)
        w, h, raw = read_ppm(ppm)
        if w is None:
            print('FAIL: cannot read screendump')
            return 1
        longest = server_panel_rows(w, h, raw)
        print('REUNIX_SCREEN %dx%d' % (w, h))
        print('REUNIX_SERVER_PANEL_MAX_ROW %d' % longest)
        if longest > w // 2:
            print('REUNIX_SERVER_PANEL_PRESENT')
            ok = False
        else:
            print('REUNIX_SERVER_PANEL_ABSENT')
        if os.path.exists(ppm) and ppm != args.shot:
            os.remove(ppm)
        print('REUNIX_NORMAL_BOOT_OK' if ok else 'REUNIX_NORMAL_BOOT_FAIL')
        return 0 if ok else 1
    finally:
        try:
            s = socket.create_connection(('127.0.0.1', args.mon_port), timeout=3)
            s.sendall(b'quit\n')
            s.close()
        except Exception:
            pass
        time.sleep(1)
        q.kill()
        q.wait(timeout=10)
        log.close()
        try:
            os.remove(copy)
        except OSError:
            pass


if __name__ == '__main__':
    sys.exit(main())
