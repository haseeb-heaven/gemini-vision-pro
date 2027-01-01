#!/usr/bin/env python3
# ReUnix project code; not part of original AT&T Unix.
# Boot a private UnixWare 1.0 (AT&T SVR4.2) guest, run the U-app desktop
# launch script, capture screendumps at CAPTURE_* markers and inject a
# keyboard sequence (QEMU sendkey) at SEND_TERM_KEYS.
import argparse
import importlib.util
import os
import select
import shutil
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def load_probe():
    spec = importlib.util.spec_from_file_location(
        'w3probe', os.path.join(HERE, 'w3-s4-probe.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--image', default='')
    ap.add_argument('--tftp', required=True)
    ap.add_argument('--work', required=True)
    ap.add_argument('--mon-port', type=int, default=4780)
    ap.add_argument('--tel-port', type=int, default=26720)
    ap.add_argument('--ram', default='384')
    ap.add_argument('--upload', action='append', default=[])
    ap.add_argument('--command', default='sh /run.sh; echo W3_S4_RC=$?')
    ap.add_argument('--shot-dir', default='')
    ap.add_argument('--timeout', type=int, default=600)
    ap.add_argument('--keys-after', action='append', default=[])
    args = ap.parse_args()

    P = load_probe()
    kit = os.path.expanduser('~/.capy/work/sysv/unixware10/unixware10x86-lemu')
    qemu = os.path.join(kit, 'bin/macos-arm64/qemu-system-i386')
    image = args.image or os.path.join(kit, 'unixware10.qcow2')
    if not os.path.isfile(qemu) or not os.path.isfile(image):
        print('SKIP: LEMU qemu or UnixWare 1.0 image not found')
        return 2

    os.makedirs(args.work, exist_ok=True)
    os.makedirs(args.tftp, exist_ok=True)
    copy = os.path.join(args.work, 'ux-probe.qcow2')
    if os.path.exists(copy):
        os.remove(copy)
    subprocess.check_call(['cp', image, copy])
    log = open(os.path.join(args.work, 'boot.log'), 'w')
    q = subprocess.Popen([
        qemu, '-name', 'mate-uapps-desktop', '-M', 'pc-i440fx-11.2',
        '-cpu', 'pentium', '-m', args.ram, '-rtc', 'base=localtime',
        '-vga', 'std', '-display', 'none',
        '-drive', 'file=%s,if=none,id=hd0,format=qcow2' % copy,
        '-device', 'ide-hd,drive=hd0,bus=ide.0,unit=0,cyls=987,heads=16,'
                   'secs=63,bios-chs-trans=none,cmd-during-drq=on',
        '-drive', 'if=floppy,index=0,id=fd0', '-global', 'isa-fdc.fallback=144',
        '-boot', 'order=c,menu=off', '-serial', 'null',
        '-netdev', 'user,id=n0,net=192.168.1.0/24,host=192.168.1.10,'
                  'dns=192.168.1.1,hostfwd=tcp:127.0.0.1:%d-192.168.1.112:23,'
                  'tftp=%s' % (args.tel_port, args.tftp),
        '-device', 'wd8003,netdev=n0,iobase=0x300,irq=3',
        '-monitor', 'telnet:127.0.0.1:%d,server,nowait' % args.mon_port,
    ], stdout=log, stderr=subprocess.STDOUT)
    rc = 0
    try:
        g = P.Guest(args.tel_port)
        if not g.login():
            print('FAIL guest login')
            return 1
        names = []
        for spec in args.upload:
            local, _, remote = spec.partition('=')
            remote = remote or os.path.basename(local)
            shutil.copyfile(local, os.path.join(args.tftp, remote))
            names.append(remote)
        get = ''.join('binary\nget %s\n' % n for n in names) + 'quit\n'
        g.send('cd /\ntftp 192.168.1.10 <<EOF\n' + get + 'EOF\n')
        g.read_until(r'# ', 300)
        g.send('cd /\nchmod +x run.sh\n')
        g.send(args.command + '\n')
        text = ''
        end = time.time() + args.timeout
        pending_keys = []
        for spec in args.keys_after:
            km, _, kseq = spec.partition('=')
            pending_keys.append([km, kseq.split(',')])
        while time.time() < end:
            r, _, _ = select.select([g.s], [], [], 0.2)
            if not r:
                continue
            try:
                d = g.s.recv(8192)
            except Exception:
                break
            if not d:
                break
            chunk = g._clean(d).replace('\r', '')
            text += chunk
            print(chunk, end='', flush=True)
            for line in chunk.splitlines():
                if line.startswith('CAPTURE_') and args.shot_dir:
                    name = line[len('CAPTURE_'):].strip()
                    ppm = os.path.join(args.shot_dir, name + '.ppm')
                    png = os.path.join(args.shot_dir, name + '.png')
                    time.sleep(0.4)
                    if P.screendump(args.mon_port, ppm):
                        P.ppm_to_png(ppm, png)
                        try:
                            os.remove(ppm)
                        except OSError:
                            pass
                        print('\nSCREENDUMP %s' % png, flush=True)
            for item in list(pending_keys):
                km, kseq = item
                if km and km in text:
                    pending_keys.remove(item)
                    time.sleep(0.8)
                    P.monitor_cmd(args.mon_port, 'mouse_move 250 160', 0.5)
                    P.monitor_cmd(args.mon_port, 'mouse_button 1', 0.3)
                    for k in kseq:
                        P.monitor_cmd(args.mon_port, 'sendkey %s 80' % k, 2.0)
                    print('\nKEYS_SENT', flush=True)
            if 'W3_S4_RC=' in text:
                break
        if 'W3_S4_RC=0' not in text:
            rc = 1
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
    return rc


if __name__ == '__main__':
    sys.exit(main())
