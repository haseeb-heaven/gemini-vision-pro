#!/usr/bin/env python3
# ReUnix project code; not part of original AT&T Unix.
# Boot a private copy of the UnixWare 1.0 (AT&T SVR4.2) guest under the LEMU
# QEMU fork for the mate-panel applet behavior test.  Reacts to guest STAGE
# markers by injecting real PS/2 pointer clicks through the QEMU monitor and
# capturing screendumps, so the panel applets are exercised through the same
# input path a user's mouse takes.
import argparse
import importlib.util
import os
import re
import select
import shutil
import socket
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
spec = importlib.util.spec_from_file_location(
    'w3probe', os.path.join(ROOT, 'tests', 'sysv', 'w3-s4-probe.py'))
w3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w3)

SCREEN_W = 800
SCREEN_H = 600

# Panel geometry (screen is 800x600; the panel is the bottom 33 px strip).
PANEL_Y = SCREEN_H - 17
# Window-list entries and workspace-switcher cells, read from the panel
# geometry dump (REUNIX_TREE) of the reference run.
CLICK_WINDOW_LIST = (300, PANEL_Y)
CLICK_ICONIFY = (300, PANEL_Y)
CLICK_WORKSPACE_2 = (586, PANEL_Y)
CLICK_CLOCK = (745, PANEL_Y)


class Mouse(object):
    def __init__(self, port, width=SCREEN_W, height=SCREEN_H):
        self.port = port
        self.w = width
        self.h = height
        # The ReUnix X server parks the pointer at the screen center.
        self.x = width // 2
        self.y = height // 2

    def move_to(self, x, y):
        dx = x - self.x
        dy = y - self.y
        while dx != 0 or dy != 0:
            sx = max(-120, min(120, dx))
            sy = max(-120, min(120, dy))
            w3.monitor_cmd(self.port, 'mouse_move %d %d' % (sx, sy), 0.12)
            self.x = max(0, min(self.w - 1, self.x + sx))
            self.y = max(0, min(self.h - 1, self.y + sy))
            dx = x - self.x
            dy = y - self.y
        time.sleep(0.25)

    def click(self, x, y):
        self.move_to(x, y)
        w3.monitor_cmd(self.port, 'mouse_button 1', 0.2)
        w3.monitor_cmd(self.port, 'mouse_button 0', 0.2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--kit', default=os.environ.get(
        'REUNIX_UNIXWARE_KIT',
        os.path.expanduser('~/.capy/work/sysv/unixware10/unixware10x86-lemu')))
    parser.add_argument('--image', default=os.environ.get('REUNIX_SVR4_PROBE_IMAGE', ''))
    parser.add_argument('--tftp', required=True)
    parser.add_argument('--work', required=True)
    parser.add_argument('--shots', required=True)
    parser.add_argument('--mon-port', type=int, default=4795)
    parser.add_argument('--telnet-port', type=int, default=26735)
    parser.add_argument('--ram', default='512')
    parser.add_argument('--upload', action='append', default=[])
    parser.add_argument('--command', default='sh /run-applets.sh')
    parser.add_argument('--expect', default='W3_S4_RC=0')
    args = parser.parse_args()

    qemu = os.path.join(args.kit, 'bin/macos-arm64/qemu-system-i386')
    image = args.image or os.path.join(args.kit, 'unixware10.qcow2')
    if not os.path.isfile(qemu):
        print('SKIP: LEMU qemu-system-i386 not found at', qemu)
        return 2
    if not os.path.isfile(image):
        print('SKIP: UnixWare 1.0 image not found at', image)
        return 2

    os.makedirs(args.work, exist_ok=True)
    os.makedirs(args.shots, exist_ok=True)
    copy = os.path.join(args.work, 'ux-probe.qcow2')
    subprocess.check_call(['cp', image, copy])
    log = open(os.path.join(args.work, 'boot.log'), 'w')
    q = subprocess.Popen([
        qemu, '-name', 'UnixWare 1.0 Pentium PC', '-M', 'pc-i440fx-11.2', '-cpu', 'pentium',
        '-m', args.ram, '-rtc', 'base=localtime', '-vga', 'std', '-display', 'none',
        '-drive', 'file=%s,if=none,id=hd0,format=qcow2' % copy,
        '-device', 'ide-hd,drive=hd0,bus=ide.0,unit=0,cyls=987,heads=16,secs=63,bios-chs-trans=none,cmd-during-drq=on',
        '-drive', 'if=floppy,index=0,id=fd0', '-global', 'isa-fdc.fallback=144',
        '-boot', 'order=c,menu=off', '-serial', 'null',
        '-netdev', 'user,id=n0,net=192.168.1.0/24,host=192.168.1.10,dns=192.168.1.1,hostfwd=tcp:127.0.0.1:%d-192.168.1.112:23,tftp=%s' % (args.telnet_port, args.tftp),
        '-device', 'wd8003,netdev=n0,iobase=0x300,irq=3',
        '-monitor', 'telnet:127.0.0.1:%d,server,nowait' % args.mon_port,
    ], stdout=log, stderr=subprocess.STDOUT)
    try:
        g = w3.Guest(args.telnet_port)
        if not g.login():
            print('FAIL: guest login did not complete')
            return 1
        os.makedirs(args.tftp, exist_ok=True)
        names = []
        for spec_ in args.upload:
            local, _, remote = spec_.partition('=')
            remote = remote or os.path.basename(local)
            if not os.path.isfile(local):
                print('FAIL: missing upload', local)
                return 1
            shutil.copyfile(local, os.path.join(args.tftp, remote))
            names.append(remote)
        get = ''.join('binary\nget %s\n' % n for n in names) + 'quit\n'
        g.send('tftp 192.168.1.10 <<EOF\n' + get + 'EOF\n')
        g.read_until(r'# ', 180)
        g.send('cd /\n')
        chmod_line = 'chmod +x'
        for name in names:
            entry = ' /' + name
            if len(chmod_line) + len(entry) > 96:
                g.send(chmod_line + '\n')
                chmod_line = 'chmod +x' + entry
            else:
                chmod_line += entry
        if chmod_line != 'chmod +x':
            g.send(chmod_line + '\n')
        g.send(args.command + '\n')

        mouse = Mouse(args.mon_port)

        def shot(name):
            png = os.path.join(args.shots, name)
            ppm = png[:-4] + '.ppm'
            if w3.screendump(args.mon_port, ppm):
                if w3.ppm_to_png(ppm, png):
                    print('SCREENDUMP %s' % png)
                try:
                    os.remove(ppm)
                except OSError:
                    pass

        stages = {
            'STAGE_SHOW': lambda: shot('mate-applets-start.png'),
            'STAGE_SHOW_LATE': lambda: shot('mate-applets-late.png'),
            'STAGE_CLICK_WINDOW': lambda: mouse.click(*CLICK_WINDOW_LIST),
            'STAGE_CLICK_ICONIFY': lambda: mouse.click(*CLICK_ICONIFY),
            'STAGE_CLICK_WORKSPACE': lambda: mouse.click(*CLICK_WORKSPACE_2),
            'STAGE_CLICK_CLOCK': lambda: mouse.click(*CLICK_CLOCK),
            'STAGE_CAPTURE_CALENDAR': lambda: shot('mate-applets-calendar.png'),
        }
        done = set()
        chunks = []
        deadline = time.time() + int(os.environ.get('REUNIX_PROBE_CMD_TIMEOUT', '600'))
        while time.time() < deadline:
            r, _, _ = select.select([g.s], [], [], 0.2)
            if r:
                try:
                    d = g.s.recv(8192)
                except Exception:
                    break
                if not d:
                    break
                chunks.append(g._clean(d))
                text = ''.join(chunks).replace('\r', '')
                for marker, action in stages.items():
                    if marker in text and marker not in done:
                        done.add(marker)
                        action()
                if re.search(r'W3_S4_RC=[0-9]+', text):
                    break
        text = ''.join(chunks).replace('\r', '')
        if os.environ.get('REUNIX_PROBE_RAW'):
            print(text)
        else:
            print('\n'.join(line for line in text.splitlines()
                            if 'REUNIX_' in line or 'W3_' in line or
                               'SCREENDUMP' in line or line.startswith('FAIL')))
        return 0 if args.expect in text else 1
    finally:
        try:
            m = socket.create_connection(('127.0.0.1', args.mon_port), timeout=3)
            m.sendall(b'quit\n')
            m.close()
        except Exception:
            pass
        time.sleep(1)
        q.kill()
        log.close()


if __name__ == '__main__':
    sys.exit(main())
