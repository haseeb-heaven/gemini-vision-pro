#!/usr/bin/env python3
# ReUnix project code; not part of original AT&T Unix.
# Boot the ReUnix MATE image headless and verify the default single bottom
# panel layout: the menu-bar (Applications/Places/System), the three
# launchers and the clock must be painted on the bottom strip, the top of the
# screen must not carry a second panel, and a click on Applications must open
# the menu with icons.  Captures a desktop screendump and a menu screendump.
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


def px(raw, w, x, y):
    i = (y * w + x) * 3
    return raw[i], raw[i + 1], raw[i + 2]


def read_complete_ppm(path, timeout=8):
    # QEMU writes the screendump asynchronously; wait until the PPM has its
    # full RGB payload before parsing it.
    end = time.time() + timeout
    last = None
    while time.time() < end:
        if os.path.isfile(path):
            w, h, raw = read_ppm(path)
            if w is not None and len(raw) >= w * h * 3:
                return w, h, raw
            last = os.path.getsize(path)
        time.sleep(0.3)
    return None, None, None


def row_dominant(raw, w, y):
    counts = {}
    for x in range(w):
        c = px(raw, w, x, y)
        counts[c] = counts.get(c, 0) + 1
    return max(counts.values()) if counts else 0


def strip_bg(raw, w, y):
    counts = {}
    for x in range(w):
        c = px(raw, w, x, y)
        counts[c] = counts.get(c, 0) + 1
    return max(counts, key=counts.get) if counts else (0, 0, 0)


def non_bg(raw, w, x0, y0, x1, y1, bg, thresh=90):
    n = 0
    for y in range(y0, y1):
        for x in range(x0, x1):
            c = px(raw, w, x, y)
            if abs(c[0] - bg[0]) + abs(c[1] - bg[1]) + abs(c[2] - bg[2]) > thresh:
                n += 1
    return n


def click_monitor(mon_port, x, y, w, h):
    # Park the pointer at the top-left corner by clamping with small relative
    # steps (the X server clamps at 0,0), then step to the target.  Every
    # delta fits an 8-bit PS/2 mouse packet.
    m = socket.create_connection(('127.0.0.1', mon_port), timeout=5)
    m.settimeout(1.0)
    try:
        m.recv(4096)
    except Exception:
        pass
    lines = ['mouse_move -30 -30'] * 80
    px = py = 0
    while px < x or py < y:
        dx = min(30, x - px)
        dy = min(30, y - py)
        lines.append('mouse_move %d %d' % (dx, dy))
        px += dx
        py += dy
    for i in range(0, len(lines), 8):
        m.sendall(('\n'.join(lines[i:i + 8]) + '\n').encode())
        time.sleep(0.25)
        try:
            m.recv(65536)
        except Exception:
            pass
    time.sleep(0.5)
    m.sendall(b'mouse_button 1\n')
    time.sleep(0.4)
    m.sendall(b'mouse_button 0\n')
    time.sleep(0.4)
    m.close()
    time.sleep(2)


def main():
    parser = argparse.ArgumentParser()
    default_kit = os.path.expanduser('~/.capy/work/sysv/unixware10/unixware10x86-lemu')
    parser.add_argument('--kit', default=os.environ.get('REUNIX_UNIXWARE_KIT', default_kit))
    parser.add_argument('--image', required=True)
    parser.add_argument('--work', required=True)
    parser.add_argument('--shot', required=True, help='desktop screendump PNG')
    parser.add_argument('--menu-shot', required=True, help='Applications menu PNG')
    parser.add_argument('--tftp', default='', help='QEMU TFTP root for the in-guest click probe')
    parser.add_argument('--click-probe', default='', help='in-guest X11 click probe binary')
    parser.add_argument('--mon-port', type=int, default=4795)
    parser.add_argument('--telnet-port', type=int, default=26731)
    parser.add_argument('--ram', default='384')
    parser.add_argument('--settle', type=int, default=5)
    args = parser.parse_args()

    qemu = os.path.join(args.kit, 'bin/macos-arm64/qemu-system-i386')
    if not os.path.isfile(qemu):
        print('SKIP: LEMU qemu-system-i386 not found at', qemu)
        return 2
    os.makedirs(args.work, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.shot)), exist_ok=True)
    copy = os.path.join(args.work, 'mate-panel-single.qcow2')
    shutil.copyfile(args.image, copy)
    log = open(os.path.join(args.work, 'qemu.log'), 'w')
    q = subprocess.Popen([
        qemu, '-name', 'reunix-mate-panel-single', '-M', 'pc-i440fx-11.2',
        '-cpu', 'pentium', '-m', args.ram, '-rtc', 'base=localtime',
        '-vga', 'std', '-display', 'none',
        '-drive', 'file=%s,if=none,id=hd0,format=qcow2' % copy,
        '-device', 'ide-hd,drive=hd0,bus=ide.0,unit=0,cyls=987,heads=16,secs=63,bios-chs-trans=none,cmd-during-drq=on',
        '-drive', 'if=floppy,index=0,id=fd0', '-global', 'isa-fdc.fallback=144',
        '-boot', 'order=c,menu=off', '-serial', 'null',
        '-netdev', 'user,id=n0,net=192.168.1.0/24,host=192.168.1.10,dns=192.168.1.1,hostfwd=tcp:127.0.0.1:%d-192.168.1.112:23%s' % (args.telnet_port, (',tftp=%s' % args.tftp) if args.tftp else ''),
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
        end = time.time() + 300
        while time.time() < end:
            g.send('echo BOOT_POLL\n')
            g.read_until('BOOT_POLL', 15)
            g.send('cat /work/reunix-session-order.log 2>/dev/null; echo ORDER_MARK\n')
            out, _ = g.read_until('ORDER_MARK', 20)
            order_text = out
            if 'REUNIX_AUTOSTART_ORDER_END' in order_text:
                break
            time.sleep(8)
        for line in order_text.replace('\r', '').splitlines():
            if 'REUNIX_' in line:
                print('REUNIX_ORDER: ' + line.strip())
        if 'REUNIX_AUTOSTART_ORDER_END' not in order_text:
            print('REUNIX_SINGLE_FAIL autostart_incomplete')
            return 1
        print('REUNIX_ORDER_ENDED')
        if 'REUNIX_AUTOSTART_PANEL_LAYOUT single' in order_text:
            print('REUNIX_PANEL_LAYOUT single')
        else:
            print('REUNIX_PANEL_LAYOUT_MISSING')
            ok = False

        def grab(name):
            ppm = os.path.join(args.work, name)
            if not P.screendump(args.mon_port, ppm):
                return None
            w, h, raw = read_complete_ppm(ppm)
            if w is None:
                return None
            return w, h, raw

        time.sleep(args.settle)
        ready = False
        w = h = 0
        raw = None
        for attempt in range(15):
            frame = grab('panel-poll.ppm')
            if frame:
                w, h, raw = frame
                bottom = row_dominant(raw, w, h - 10)
                top = row_dominant(raw, w, 10)
                bg = strip_bg(raw, w, h - 4)
                mb = non_bg(raw, w, 0, h - 32, 140, h, bg)
                ln = non_bg(raw, w, 140, h - 32, 360, h, bg)
                ck = non_bg(raw, w, w - 160, h - 32, w, h, bg)
                print('REUNIX_PANEL_POLL %d top=%d bottom=%d mb=%d ln=%d ck=%d' % (
                    attempt, top, bottom, mb, ln, ck))
                if bottom > w * 3 // 4 and mb > 150 and ln > 400 and ck > 100:
                    ready = True
                    break
            time.sleep(5)
        if not ready:
            print('REUNIX_SINGLE_FAIL panel_not_painted')
            return 1
        print('REUNIX_PANEL_READY')

        ppm = os.path.join(args.work, 'desktop.ppm')
        if not P.screendump(args.mon_port, ppm):
            print('FAIL: desktop screendump')
            return 1
        w, h, raw = read_complete_ppm(ppm)
        if w is None:
            print('FAIL: cannot read desktop screendump')
            return 1
        if not P.ppm_to_png(ppm, args.shot):
            print('FAIL: desktop PNG conversion')
            return 1
        os.remove(ppm)
        print('SCREENDUMP ' + args.shot)
        print('REUNIX_SCREEN %dx%d' % (w, h))

        # Bottom panel strip: 32 px tall, background is the dominant colour.
        panel_rows = 0
        for y in range(h - 1, h - 40, -1):
            if row_dominant(raw, w, y) > w * 3 // 4:
                panel_rows += 1
            else:
                break
        print('REUNIX_PANEL_HEIGHT %d' % panel_rows)
        bg = strip_bg(raw, w, h - 4)
        menubar = non_bg(raw, w, 0, h - 32, 140, h, bg)
        launchers = non_bg(raw, w, 140, h - 32, 360, h, bg)
        clock = non_bg(raw, w, w - 160, h - 32, w, h, bg)
        print('REUNIX_PANEL_MENUBAR_PIXELS %d' % menubar)
        print('REUNIX_PANEL_LAUNCHER_PIXELS %d' % launchers)
        print('REUNIX_PANEL_CLOCK_PIXELS %d' % clock)
        if menubar > 150:
            print('REUNIX_SINGLE_MENUBAR')
        else:
            print('REUNIX_SINGLE_MENUBAR_MISSING')
            ok = False
        if launchers > 400:
            print('REUNIX_SINGLE_LAUNCHERS')
        else:
            print('REUNIX_SINGLE_LAUNCHERS_MISSING')
            ok = False
        if clock > 100:
            print('REUNIX_SINGLE_CLOCK')
        else:
            print('REUNIX_SINGLE_CLOCK_MISSING')
            ok = False

        top_row = row_dominant(raw, w, 10)
        print('REUNIX_TOP_ROW_DOMINANT %d' % top_row)
        if top_row < w * 1 // 2:
            print('REUNIX_SINGLE_NO_TOP_PANEL')
        else:
            print('REUNIX_SINGLE_TOP_PANEL_PRESENT')
            ok = False

        g.send('ps -ef > /tmp/ps.ps 2>/dev/null; echo PS_DONE\n')
        g.read_until('PS_DONE', 30)
        g.send('cat /tmp/ps.ps; echo PS_MARK\n')
        ps_out, _ = g.read_until('PS_MARK', 30)
        if 'mate-pan' in ps_out:
            print('REUNIX_ALIVE mate-panel')
        else:
            print('REUNIX_DIED mate-panel')
            ok = False
        g.send('cat /work/mate-panel.log 2>/dev/null; echo PANEL_LOG_END\n')
        panel_log, _ = g.read_until('PANEL_LOG_END', 20)
        if 'Failed to load applet' in panel_log or 'Failed to reactivate factory' in panel_log:
            print('REUNIX_APPLET_LOAD_FAILED')
            ok = False
        else:
            print('REUNIX_APPLET_LOAD_OK')

        # Click the Applications menu-bar entry (bottom-left of the panel).
        if args.click_probe:
            g.send('cd /tmp; rm -f mate-panel-click-probe; tftp 192.168.1.10 <<EOF\nbinary\nget mate-panel-click-probe\nquit\nEOF\nchmod 755 /tmp/mate-panel-click-probe; echo CLICK_PROBE_UP\n')
            _, up_ok = g.read_until('CLICK_PROBE_UP', 60)
            if not up_ok:
                print('FAIL: click probe upload')
                return 1
            g.send('DISPLAY=:0 /tmp/mate-panel-click-probe 30 %d; echo CLICK_PROBE_END\n' % (h - 16))
            cout, _ = g.read_until('CLICK_PROBE_END', 30)
            for line in cout.replace('\r', '').splitlines():
                if 'REUNIX_CLICK_' in line:
                    print(line.strip())
            time.sleep(2)
        else:
            click_monitor(args.mon_port, 30, h - 16, w, h)
        mppm = os.path.join(args.work, 'menu.ppm')
        if not P.screendump(args.mon_port, mppm):
            print('FAIL: menu screendump')
            return 1
        mw, mh, mraw = read_complete_ppm(mppm)
        if mw is None:
            print('FAIL: cannot read menu screendump')
            return 1
        if not P.ppm_to_png(mppm, args.menu_shot):
            print('FAIL: menu PNG conversion')
            return 1
        os.remove(mppm)
        print('SCREENDUMP_MENU ' + args.menu_shot)

        changed = 0
        colours = set()
        colourful = 0
        if mw == w and mh == h:
            for y in range(max(0, h - 720), h - 32):
                for x in range(0, min(w, w // 2)):
                    i = (y * w + x) * 3
                    if abs(mraw[i] - raw[i]) + abs(mraw[i + 1] - raw[i + 1]) + \
                       abs(mraw[i + 2] - raw[i + 2]) > 60:
                        changed += 1
                        c = (mraw[i], mraw[i + 1], mraw[i + 2])
                        colours.add(c)
                        if max(c) - min(c) > 45 and max(c) > 60:
                            colourful += 1
        print('REUNIX_MENU_CHANGED_PIXELS %d' % changed)
        print('REUNIX_MENU_CHANGED_COLOURS %d' % len(colours))
        print('REUNIX_MENU_ICON_PIXELS %d' % colourful)
        if changed > 4000:
            print('REUNIX_SINGLE_MENU_OPEN')
        else:
            print('REUNIX_SINGLE_MENU_CLOSED')
            ok = False
        if len(colours) >= 24 and colourful > 500:
            print('REUNIX_SINGLE_MENU_ICONS')
        else:
            print('REUNIX_SINGLE_MENU_NO_ICONS')
            ok = False
        P.monitor_cmd(args.mon_port, 'sendkey esc', 0.5)

        print('REUNIX_PANEL_SINGLE_OK' if ok else 'REUNIX_PANEL_SINGLE_FAIL')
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
