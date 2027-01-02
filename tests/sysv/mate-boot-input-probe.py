#!/usr/bin/env python3
# ReUnix project code; not part of original AT&T Unix.
# Boot the shipped ReUnix MATE image with no manual steps, wait past the
# session startup, then drive the guest through QEMU's monitor to prove PS/2
# pointer motion, a menu click, window focus and keyboard input reach X11
# clients on the normal-boot desktop.
import argparse
import importlib.util
import os
import re
import shutil
import json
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
    idx = data.index(b'255\n') + 4
    return data[idx:]


def pixel_diff(a, b):
    return sum(1 for i in range(0, min(len(a), len(b)), 3) if a[i:i + 3] != b[i:i + 3])


def main():
    parser = argparse.ArgumentParser()
    default_kit = os.path.expanduser('~/.capy/work/sysv/unixware10/unixware10x86-lemu')
    parser.add_argument('--kit', default=os.environ.get('REUNIX_UNIXWARE_KIT', default_kit))
    parser.add_argument('--image', required=True)
    parser.add_argument('--work', required=True)
    parser.add_argument('--tftp', required=True)
    parser.add_argument('--shot', required=True)
    parser.add_argument('--mon-port', type=int, default=4795)
    parser.add_argument('--telnet-port', type=int, default=26715)
    parser.add_argument('--settle', type=int, default=75)
    args = parser.parse_args()

    qemu = os.path.join(args.kit, 'bin/macos-arm64/qemu-system-i386')
    if not os.path.isfile(qemu):
        print('SKIP: LEMU qemu-system-i386 not found at', qemu)
        return 2
    os.makedirs(args.work, exist_ok=True)
    copy = os.path.join(args.work, 'mate-boot-input.qcow2')
    shutil.copyfile(args.image, copy)
    log = open(os.path.join(args.work, 'qemu.log'), 'w')
    q = subprocess.Popen([
        qemu, '-name', 'reunix-mate-boot-input', '-M', 'pc-i440fx-11.2',
        '-cpu', 'pentium', '-m', '384', '-rtc', 'base=localtime',
        '-vga', 'std', '-display', 'none',
        '-drive', 'file=%s,if=none,id=hd0,format=qcow2' % copy,
        '-device', 'ide-hd,drive=hd0,bus=ide.0,unit=0,cyls=987,heads=16,secs=63,bios-chs-trans=none,cmd-during-drq=on',
        '-drive', 'if=floppy,index=0,id=fd0', '-global', 'isa-fdc.fallback=144',
        '-boot', 'order=c,menu=off', '-serial', 'null',
        '-netdev', 'user,id=n0,net=192.168.1.0/24,host=192.168.1.10,dns=192.168.1.1,'
                   'hostfwd=tcp:127.0.0.1:%d-192.168.1.112:23,tftp=%s' % (args.telnet_port, args.tftp),
        '-device', 'wd8003,netdev=n0,iobase=0x300,irq=3',
        '-monitor', 'telnet:127.0.0.1:%d,server,nowait' % args.mon_port,
        '-qmp', 'tcp:127.0.0.1:%d,server,nowait' % (args.mon_port + 1),
    ], stdout=log, stderr=subprocess.STDOUT)

    def cmd(g, s, until, timeout=15):
        g.send(s)
        return g.read_until(until, timeout)[0]

    def both_cmd(g, s, until, timeout=20):
        out = cmd(g, s, until, timeout)
        return out.replace('\r', '')

    def move_to(tx, ty):
        for _ in range(16):
            P.monitor_cmd(args.mon_port, 'mouse_move -127 -127', 0.1)
        time.sleep(0.3)
        x = tx
        y = ty
        while x > 0 or y > 0:
            dx = min(127, x)
            dy = min(127, y)
            P.monitor_cmd(args.mon_port, 'mouse_move %d %d' % (dx, dy), 0.3)
            time.sleep(0.15)
            x -= dx
            y -= dy
        time.sleep(0.4)

    def click():
        P.monitor_cmd(args.mon_port, 'mouse_button 1', 0.4)
        time.sleep(0.25)
        P.monitor_cmd(args.mon_port, 'mouse_button 0', 0.4)
        time.sleep(0.7)

    def qmp_keys(keys):
        s = socket.create_connection(('127.0.0.1', args.mon_port + 1), timeout=5)
        s.settimeout(2.0)
        try:
            s.recv(4096)
        except Exception:
            pass
        s.sendall(b'{"execute": "qmp_capabilities"}\n')
        time.sleep(0.1)
        try:
            s.recv(4096)
        except Exception:
            pass
        for key in keys:
            for repeat in (0, 1):
                for down in (True, False):
                    req = {'execute': 'input-send-event', 'arguments': {'events': [
                        {'type': 'key', 'data': {'down': down,
                                                  'key': {'type': 'qcode', 'data': key}}}]}}
                    s.sendall((json.dumps(req) + '\n').encode())
                    time.sleep(0.35)
                    try:
                        s.recv(4096)
                    except Exception:
                        pass
                time.sleep(0.25)
        s.close()

    ok = True
    try:
        g = P.Guest(args.telnet_port)
        if not g.login():
            print('FAIL: guest login did not complete')
            return 1
        order_text = ''
        end = time.time() + 240
        while time.time() < end:
            out = both_cmd(g, 'cat /work/reunix-session-order.log 2>/dev/null; echo ORDER_MARK\n', 'ORDER_MARK', 20)
            order_text = out
            if 'REUNIX_AUTOSTART_ORDER_END' in order_text:
                break
            time.sleep(5)
        if 'REUNIX_AUTOSTART_ORDER_END' not in order_text:
            print('FAIL: autostart sequence never completed')
            return 1
        print('REUNIX_MATE_ORDER_ENDED')
        time.sleep(args.settle)

        tftp_ok = False
        for _ in range(3):
            out = both_cmd(g, 'cd /; tftp 192.168.1.10 <<EOF\nbinary\nget x11-input-probe\nquit\nEOF\n'
                              'chmod +x /x11-input-probe; echo TFTP_DONE\n', 'TFTP_DONE', 40)
            if 'TFTP_DONE' in out and 'Received' in out:
                tftp_ok = True
                break
            time.sleep(3)
        if not tftp_ok:
            print('FAIL: probe upload failed')
            return 1
        if not both_cmd(g, 'cat /work/xorg.log; echo XLOG_DONE\n', 'XLOG_DONE', 10).find('REUNIX_S4_PS2 ready') >= 0:
            print('FAIL: Xorg PS/2 input init marker missing')
            return 1

        shot_a = save_shot(args, 'before')
        P.monitor_cmd(args.mon_port, 'mouse_move 40 20', 0.4)
        time.sleep(0.8)
        shot_b = save_shot(args, 'after_move')
        diff = pixel_diff(read_ppm(shot_a), read_ppm(shot_b)) if shot_a and shot_b else -1
        print('REUNIX_MATE_MOUSE_DIFF %d' % diff)
        if diff <= 0:
            print('FAIL: pointer did not move')
            ok = False

        both_cmd(g, 'REUNIX_PROBE_FIXED=1 DISPLAY=:0 /x11-input-probe > /tmp/probe.out 2>&1 &\n', '# ', 10)
        time.sleep(3)
        move_to(80, 520)
        click()
        move_to(80, 550)
        click()
        move_to(550, 600)
        click()
        time.sleep(3)
        qmp_keys(('h', 'i', 'spc', 'o', 'k'))
        time.sleep(1)
        save_shot(args, 'final')

        out = both_cmd(g, 'cat /tmp/probe.out; echo PROBE_END\n', 'PROBE_END', 10)
        xlog = both_cmd(g, 'cat /work/xorg.log; echo XLOG_END\n', 'XLOG_END', 10)
        print('REUNIX_MATE_PROBE_MARKERS_BEGIN')
        for line in out.splitlines():
            if 'INPUT_PROBE_' in line:
                print(line.strip())
        print('REUNIX_MATE_PROBE_MARKERS_END')
        for line in xlog.splitlines():
            if 'REUNIX_' in line:
                print(line.strip())
        tokens = (
            'INPUT_PROBE_MENU_OPEN win=A',
            'INPUT_PROBE_MENU_ITEM win=A',
            'INPUT_PROBE_ACTIVATE win=B',
            'INPUT_PROBE_KEY win=B code=43 sym=0x68 ascii=1 ch=h',
            'INPUT_PROBE_KEY win=B code=31 sym=0x69 ascii=1 ch=i',
            'INPUT_PROBE_KEY win=B code=32 sym=0x6f ascii=1 ch=o',
            'INPUT_PROBE_KEY win=B code=45 sym=0x6b ascii=1 ch=k',
        )
        for token in tokens:
            if token not in out:
                print('FAIL missing marker:', token)
                ok = False
        print('REUNIX_MATE_INPUT_OK' if ok else 'REUNIX_MATE_INPUT_FAIL')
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


def save_shot(args, name):
    ppm = os.path.join(args.work, name + '.ppm')
    for _ in range(4):
        if P.screendump(args.mon_port, ppm) and os.path.isfile(ppm):
            break
        time.sleep(1)
    if name == 'final' and os.path.isfile(ppm):
        P.ppm_to_png(ppm, args.shot)
    return ppm if os.path.isfile(ppm) else None


if __name__ == '__main__':
    sys.exit(main())
