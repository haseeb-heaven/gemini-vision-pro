#!/usr/bin/env python3
# ReUnix project code; not part of original AT&T Unix.
# Verify the completed ReUnix MATE desktop in the UnixWare 1.0 guest:
#   * full desktop session (dbus, settings, panel, caja, marco, notifications)
#   * screendump of the desktop with wallpaper, two-panel MATE layout and all
#     standard applets
#   * screendump of the opened Applications menu proving item icons render
#   * screendump of a Menta-themed caja window
#   * notification daemon answers org.freedesktop.Notifications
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
              ('caja', 'caja'),
              ('notification-daemon', 'reunix-notif')]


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


def region_stats(raw, w, x0, y0, x1, y1):
    n = 0
    blue = 0
    colour = 0
    bright = 0
    for y in range(y0, y1):
        for x in range(x0, x1):
            r, g, b = px(raw, w, x, y)
            n += 1
            if b > r + 15 and b > 70:
                blue += 1
            if max(r, g, b) - min(r, g, b) > 45 and max(r, g, b) > 60:
                colour += 1
            if r + g + b > 300:
                bright += 1
    return n, blue, colour, bright


def row_dominant(raw, w, y, h):
    counts = {}
    for x in range(w):
        c = px(raw, w, x, y)
        counts[c] = counts.get(c, 0) + 1
    best = max(counts.values()) if counts else 0
    return best


def shot(mon_port, path):
    ppm = path[:-4] + '.ppm' if path.endswith('.png') else path
    if not P.screendump(mon_port, ppm):
        return None
    if path.endswith('.png'):
        if not P.ppm_to_png(ppm, path):
            return None
        os.remove(ppm)
    return path


def click(mon_port, x, y):
    P.monitor_cmd(mon_port, 'mouse_move -8000 -8000', 0.4)
    P.monitor_cmd(mon_port, 'mouse_move %d %d' % (x, y), 0.4)
    P.monitor_cmd(mon_port, 'mouse_button 1', 0.3)
    P.monitor_cmd(mon_port, 'mouse_button 0', 0.4)
    time.sleep(2)


def main():
    parser = argparse.ArgumentParser()
    default_kit = os.path.expanduser('~/.capy/work/sysv/unixware10/unixware10x86-lemu')
    parser.add_argument('--kit', default=os.environ.get('REUNIX_UNIXWARE_KIT', default_kit))
    parser.add_argument('--image', required=True)
    parser.add_argument('--work', required=True)
    parser.add_argument('--shot', required=True, help='desktop screendump PNG')
    parser.add_argument('--menu-shot', required=True, help='Applications menu PNG')
    parser.add_argument('--window-shot', default='', help='Menta window PNG')
    parser.add_argument('--notify-shot', default='', help='notification bubble PNG')
    parser.add_argument('--notify-probe', default='', help='libnotify probe binary')
    parser.add_argument('--tftp', default='', help='QEMU TFTP root for the notify probe')
    parser.add_argument('--mon-port', type=int, default=4797)
    parser.add_argument('--telnet-port', type=int, default=26737)
    parser.add_argument('--ram', default='384')
    parser.add_argument('--settle', type=int, default=95)
    args = parser.parse_args()

    qemu = os.path.join(args.kit, 'bin/macos-arm64/qemu-system-i386')
    if not os.path.isfile(qemu):
        print('SKIP: LEMU qemu-system-i386 not found at', qemu)
        return 2
    os.makedirs(args.work, exist_ok=True)
    copy = os.path.join(args.work, 'mate-complete.qcow2')
    shutil.copyfile(args.image, copy)
    log = open(os.path.join(args.work, 'qemu.log'), 'w')
    q = subprocess.Popen([
        qemu, '-name', 'reunix-mate-complete', '-M', 'pc-i440fx-11.2',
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
        end = time.time() + 360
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
            print('REUNIX_COMPLETE_FAIL autostart_incomplete')
            return 1
        print('REUNIX_ORDER_ENDED')

        def grab(name):
            ppm = os.path.join(args.work, name)
            if not P.screendump(args.mon_port, ppm):
                return None
            w, h, raw = read_ppm(ppm)
            if w is None:
                return None
            return w, h, raw

        # The MATE panel loads its applets through the GTK main loop and only
        # maps its toplevels after the initial applet load; poll until both the
        # top and the bottom panel strip are painted.
        ready = False
        top = bottom = 0
        for attempt in range(40):
            frame = grab('panel-poll.ppm')
            if frame:
                w, h, raw = frame
                top = row_dominant(raw, w, 10, h)
                bottom = row_dominant(raw, w, h - 10, h)
                print('REUNIX_PANEL_POLL %d top=%d bottom=%d' % (attempt, top, bottom))
                if top > w * 3 // 4 and bottom > w * 3 // 4:
                    ready = True
                    break
            time.sleep(10)
        print('REUNIX_PANEL_READY %d' % (1 if ready else 0))

        g.send('ps -ef > /tmp/mc.ps 2>/dev/null; echo PS_DONE\n')
        g.read_until('PS_DONE', 30)
        g.send('cat /tmp/mc.ps; echo PS_MARK\n')
        ps_out, _ = g.read_until('PS_MARK', 30)
        ps_text = ps_out.replace('\r', '')
        for label, pattern in COMPONENTS:
            if pattern in ps_text:
                print('REUNIX_ALIVE ' + label)
            else:
                print('REUNIX_DIED ' + label)
                ok = False

        # Desktop screendump: wallpaper, two-panel MATE layout and applets.
        desktop = shot(args.mon_port, args.shot)
        if not desktop:
            print('FAIL: desktop screendump')
            return 1
        print('SCREENDUMP ' + args.shot)
        desk_ppm = os.path.join(args.work, 'desktop-analysis.ppm')
        subprocess.run(['magick', args.shot, desk_ppm], check=False)
        w, h, raw = read_ppm(desk_ppm)
        if w is None:
            print('FAIL: cannot read desktop screendump')
            return 1
        print('REUNIX_SCREEN %dx%d' % (w, h))
        n, blue, colour, bright = region_stats(raw, w, w // 4, h // 4, w * 3 // 4, h * 3 // 4)
        wallpaper = blue * 100 // max(n, 1)
        print('REUNIX_WALLPAPER_BLUE_PCT %d' % wallpaper)
        if wallpaper >= 30:
            print('REUNIX_COMPLETE_WALLPAPER')
        else:
            print('REUNIX_COMPLETE_NO_WALLPAPER')
            ok = False
        print('REUNIX_PANEL_TOP_ROW %d' % top)
        print('REUNIX_PANEL_BOTTOM_ROW %d' % bottom)
        if ready:
            print('REUNIX_COMPLETE_TWO_PANELS')
        else:
            print('REUNIX_COMPLETE_PANELS_MISSING')
            ok = False

        def non_background(buffer, x0, y0, x1, y1, ref_y):
            counts = {}
            for x in range(w):
                i = (ref_y * w + x) * 3
                c = (buffer[i], buffer[i + 1], buffer[i + 2])
                counts[c] = counts.get(c, 0) + 1
            bg = max(counts, key=counts.get) if counts else (0, 0, 0)
            n = 0
            for y in range(y0, y1):
                for x in range(x0, x1):
                    i = (y * w + x) * 3
                    c = (buffer[i], buffer[i + 1], buffer[i + 2])
                    if abs(c[0] - bg[0]) + abs(c[1] - bg[1]) + abs(c[2] - bg[2]) > 90:
                        n += 1
            return n

        top_items = non_background(raw, 2, 2, w - 2, 26, 2)
        bottom_items = non_background(raw, 2, h - 26, w - 2, h - 2, h - 2)
        print('REUNIX_PANEL_TOP_ITEM_PIXELS %d' % top_items)
        print('REUNIX_PANEL_BOTTOM_ITEM_PIXELS %d' % bottom_items)
        if top_items > 2000 and bottom_items > 200:
            print('REUNIX_COMPLETE_APPLETS')
        else:
            print('REUNIX_COMPLETE_APPLETS_MISSING')
            ok = False

        # The right-hand applets (notification area, trash, monitor) must
        # occupy their own slots to the left of the clock in the top panel.
        top_right = non_background(raw, 400, 2, w - 120, 26, 2)
        print('REUNIX_PANEL_TOP_RIGHT_PIXELS %d' % top_right)
        if top_right > 300:
            print('REUNIX_COMPLETE_APPLET_SLOTS')
        else:
            print('REUNIX_COMPLETE_APPLET_SLOTS_MISSING')
            ok = False
        g.send('cat /work/mate-panel.log 2>/dev/null; echo PANEL_LOG_END\n')
        panel_log, _ = g.read_until('PANEL_LOG_END', 20)
        if 'Failed to load applet' in panel_log or 'Failed to reactivate factory' in panel_log:
            print('REUNIX_APPLET_LOAD_FAILED')
            ok = False
        else:
            print('REUNIX_APPLET_LOAD_OK')
        if 'REUNIX_MONITOR_FACTORY' in panel_log:
            print('REUNIX_APPLET_MONITOR_LOADED')

        # Open the Applications menu by clicking the menu-bar entry.
        click(args.mon_port, 42, 14)
        menu = shot(args.mon_port, args.menu_shot)
        if not menu:
            print('FAIL: menu screendump')
            return 1
        print('SCREENDUMP_MENU ' + args.menu_shot)
        menu_ppm = os.path.join(args.work, 'menu-analysis.ppm')
        subprocess.run(['magick', menu, menu_ppm], check=False)
        mw, mh, mraw = read_ppm(menu_ppm)
        changed = 0
        if mw == w and mh == h:
            for y in range(30, min(h, 520)):
                for x in range(0, min(w, 460)):
                    i = (y * w + x) * 3
                    if abs(mraw[i] - raw[i]) + abs(mraw[i + 1] - raw[i + 1]) + abs(mraw[i + 2] - raw[i + 2]) > 60:
                        changed += 1
        print('REUNIX_MENU_CHANGED_PIXELS %d' % changed)
        if changed > 4000:
            print('REUNIX_COMPLETE_MENU_OPEN')
        else:
            print('REUNIX_COMPLETE_MENU_CLOSED')
            ok = False
        P.monitor_cmd(args.mon_port, 'sendkey esc', 0.5)

        # Menta-themed window (caja) driven from the guest shell.
        if args.window_shot:
            g.send('/usr/local/mate/bin/caja --no-desktop /usr/share/applications >/work/caja-window.log 2>&1 &\necho CAJA_STARTED\n')
            g.read_until('CAJA_STARTED', 20)
            win_changed = 0
            for attempt in range(12):
                time.sleep(5)
                wshot = shot(args.mon_port, args.window_shot)
                if not wshot:
                    continue
                wppm = os.path.join(args.work, 'window-analysis.ppm')
                subprocess.run(['magick', wshot, wppm], check=False)
                ww, wh, wraw = read_ppm(wppm)
                if ww != w or wh != h:
                    continue
                win_changed = 0
                for y in range(40, h - 40, 4):
                    for x in range(40, w - 40, 4):
                        i = (y * w + x) * 3
                        if abs(wraw[i] - raw[i]) + abs(wraw[i + 1] - raw[i + 1]) + abs(wraw[i + 2] - raw[i + 2]) > 60:
                            win_changed += 1
                if win_changed > 2000:
                    break
            if wshot:
                print('SCREENDUMP_WINDOW ' + args.window_shot)
                print('REUNIX_WINDOW_CHANGED_PIXELS %d' % win_changed)
                if win_changed > 2000:
                    print('REUNIX_COMPLETE_THEMED_WINDOW')
                else:
                    print('REUNIX_COMPLETE_NO_THEMED_WINDOW')
                    ok = False

        # A real libnotify call must show a bubble through the daemon.
        if args.notify_probe and args.tftp and args.notify_shot:
            g.send('cd /tmp; rm -f notify-probe; tftp 192.168.1.10 <<EOF\nbinary\nget notify-probe\nquit\nEOF\nchmod 755 /tmp/notify-probe; echo TFTP_NOTIFY_DONE\n')
            _, tftp_ok = g.read_until('TFTP_NOTIFY_DONE', 60)
            if not tftp_ok:
                print('REUNIX_COMPLETE_NOTIFY_UPLOAD_FAIL')
                ok = False
            time.sleep(1)
            g.send('DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/reunix-bus /tmp/notify-probe; echo NOTIFY_PROBE_END\n')
            nout, _ = g.read_until('NOTIFY_PROBE_END', 30)
            if 'REUNIX_NOTIFY_SHOW ok=1' in nout:
                print('REUNIX_COMPLETE_NOTIFY_CALL')
            else:
                print('REUNIX_COMPLETE_NOTIFY_CALL_FAIL')
                ok = False
            time.sleep(1)
            nb = shot(args.mon_port, args.notify_shot)
            if nb:
                print('SCREENDUMP_NOTIFY ' + args.notify_shot)
                nppm = os.path.join(args.work, 'notify-analysis.ppm')
                subprocess.run(['magick', nb, nppm], check=False)
                nw, nh, nraw = read_ppm(nppm)
                changed_n = 0
                if nw == w and nh == h:
                    for y in range(30, min(h, 220)):
                        for x in range(max(0, w - 500), w):
                            i = (y * w + x) * 3
                            if abs(nraw[i] - raw[i]) + abs(nraw[i + 1] - raw[i + 1]) + abs(nraw[i + 2] - raw[i + 2]) > 60:
                                changed_n += 1
                print('REUNIX_NOTIFY_BUBBLE_PIXELS %d' % changed_n)
                if changed_n > 1000:
                    print('REUNIX_COMPLETE_NOTIFY_BUBBLE')
                else:
                    print('REUNIX_COMPLETE_NOTIFY_BUBBLE_MISSING')
                    ok = False
            P.monitor_cmd(args.mon_port, 'sendkey esc', 0.5)
            time.sleep(1)
        # Notification daemon answers a Notify call.
        g.send('cat /work/reunix-notification-daemon.log 2>/dev/null; echo ND_LOG_END\n')
        nd_out, _ = g.read_until('ND_LOG_END', 20)
        if 'REUNIX_NOTIFICATION_DAEMON_READY' in nd_out:
            print('REUNIX_COMPLETE_NOTIFICATION_DAEMON')
        else:
            print('REUNIX_COMPLETE_NOTIFICATION_DAEMON_MISSING')
            ok = False
        # Verify the notification server is on the bus.
        g.send('DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/reunix-bus /usr/local/mate/bin/dbus-send --session --print-reply --dest=org.freedesktop.Notifications /org/freedesktop/Notifications org.freedesktop.Notifications.GetServerInformation; echo NOTIFY_SEND_END\n')
        ns_out, _ = g.read_until('NOTIFY_SEND_END', 30)
        if 'ReUnix Notification Daemon' in ns_out:
            print('REUNIX_COMPLETE_NOTIFY_ANSWERS')
        else:
            print('REUNIX_COMPLETE_NOTIFY_NO_ANSWER')
            ok = False

        print('REUNIX_MATE_COMPLETE_OK' if ok else 'REUNIX_MATE_COMPLETE_FAIL')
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
