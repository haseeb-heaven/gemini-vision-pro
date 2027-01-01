#!/usr/bin/env python3
# ReUnix project code; not part of original AT&T Unix.
# Boot a private copy of the UnixWare 1.0 (AT&T SVR4.2) guest under the LEMU
# QEMU fork, fetch the W3 SVR4 syscall-backend probe over QEMU TFTP, run it and
# report its markers.  Uses its own ports/dirs so it never touches another
# thread's VM.
import argparse
import json
import os
import re
import select
import shutil
import socket
import struct
import subprocess
import sys
import time
import zlib

IAC, DONT, DO, WONT, WILL = 255, 254, 253, 252, 251


class Guest:
    def __init__(self, port):
        self.port = port
        self.s = None

    def _clean(self, data):
        out = bytearray()
        resp = bytearray()
        i = 0
        while i < len(data):
            b = data[i]
            if b == IAC and i + 2 < len(data):
                cmd, opt = data[i + 1], data[i + 2]
                if cmd == DO:
                    resp += bytes([IAC, WONT, opt])
                elif cmd == WILL:
                    resp += bytes([IAC, DONT, opt])
                i += 3
                continue
            out.append(b)
            i += 1
        if resp:
            try:
                self.s.sendall(bytes(resp))
            except Exception:
                pass
        return out.decode('latin1', errors='replace')

    def send(self, text):
        self.s.sendall(text.encode())

    def read_until(self, pat, timeout=15):
        buf = ''
        end = time.time() + timeout
        while time.time() < end:
            r, _, _ = select.select([self.s], [], [], 0.2)
            if r:
                try:
                    d = self.s.recv(8192)
                except Exception:
                    break
                if not d:
                    break
                buf += self._clean(d)
                if re.search(pat, buf):
                    return buf, True
        return buf, False

    def login(self):
        end = time.time() + int(os.environ.get('REUNIX_LOGIN_TIMEOUT', '150'))
        while time.time() < end:
            try:
                self.s = socket.create_connection(('127.0.0.1', self.port), timeout=5)
                self.s.setblocking(False)
            except Exception:
                time.sleep(3)
                continue
            self.send('\n')
            _, ok = self.read_until(r'login:', 10)
            if ok:
                break
            self.s.close()
            self.s = None
            time.sleep(3)
        else:
            return False
        self.send('user\n')
        _, ok = self.read_until(r'Password:', 20)
        if not ok:
            return False
        self.send('user\n')
        out, ok = self.read_until(r'\(y/n\)\?|[\$#] ', 25)
        if '(y/n)?' in out:
            self.send('n\n')
            _, ok = self.read_until(r'[\$#] ', 15)
        if not ok:
            return False
        self.send('su -\n')
        _, ok = self.read_until(r'Password:', 20)
        if not ok:
            return False
        self.send('root\n')
        out, ok = self.read_until(r'\(y/n\)\?|# ', 20)
        if '(y/n)?' in out:
            self.send('n\n')
            _, ok = self.read_until(r'# ', 20)
        return ok


def monitor_cmd(port, cmd, wait=0.8):
    m = socket.create_connection(('127.0.0.1', port), timeout=5)
    time.sleep(0.2)
    try:
        m.recv(1024)
    except Exception:
        pass
    m.sendall((cmd + '\n').encode())
    time.sleep(wait)
    try:
        m.recv(4096)
    except Exception:
        pass
    m.close()


def qmp_send(port, events):
    try:
        s = socket.create_connection(('127.0.0.1', port), timeout=5)
    except Exception:
        print('FAIL: qmp connect %d' % port)
        return
    s.settimeout(1.0)
    try:
        s.recv(4096)
    except Exception:
        pass
    s.sendall(b'{"execute": "qmp_capabilities"}\n')
    time.sleep(0.15)
    try:
        s.recv(4096)
    except Exception:
        pass
    req = {'execute': 'input-send-event', 'arguments': {'events': events}}
    s.sendall((json.dumps(req) + '\n').encode())
    time.sleep(0.2)
    try:
        reply = s.recv(4096)
        if b'"error"' in reply:
            print('QMP error: %s' % reply[:160].decode('utf-8', 'replace'))
    except Exception:
        pass
    s.close()


def ppm_to_png(ppm_path, png_path):
    with open(ppm_path, 'rb') as f:
        data = f.read()
    if not data.startswith(b'P6'):
        return False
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
        return False
    raw = data[idx:idx + w * h * 3]
    if len(raw) < w * h * 3:
        return False
    rows = bytearray()
    for y in range(h):
        rows.append(0)
        rows += raw[y * w * 3:(y + 1) * w * 3]

    def chunk(tag, body):
        return (struct.pack('>I', len(body)) + tag + body +
                struct.pack('>I', zlib.crc32(tag + body) & 0xffffffff))
    png = b'\x89PNG\r\n\x1a\n'
    png += chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
    png += chunk(b'IDAT', zlib.compress(bytes(rows), 9))
    png += chunk(b'IEND', b'')
    with open(png_path, 'wb') as f:
        f.write(png)
    return True


def screendump(mon_port, ppm_path):
    try:
        os.remove(ppm_path)
    except OSError:
        pass
    for _ in range(4):
        try:
            monitor_cmd(mon_port, 'screendump ' + ppm_path, 1.0)
        except Exception:
            pass
        if os.path.isfile(ppm_path) and os.path.getsize(ppm_path) > 1000:
            return True
        time.sleep(1)
    return False


def main():
    parser = argparse.ArgumentParser()
    default_kit = os.path.expanduser('~/.capy/work/sysv/unixware10/unixware10x86-lemu')
    parser.add_argument('--kit', default=os.environ.get('REUNIX_UNIXWARE_KIT', default_kit))
    parser.add_argument('--image', default=os.environ.get('REUNIX_SVR4_PROBE_IMAGE', ''))
    parser.add_argument('--tftp', required=True)
    parser.add_argument('--work', required=True)
    parser.add_argument('--mon-port', type=int, default=4695)
    parser.add_argument('--telnet-port', type=int, default=26623)
    parser.add_argument('--ram', default='128')
    parser.add_argument('--upload', action='append', default=[],
                        help='local=remote file to stage on the TFTP server (repeatable)')
    parser.add_argument('--command', default='./probe; echo W3_S4_RC=$?')
    parser.add_argument('--expect', default='REUNIX_S4_PROBE_OK')
    parser.add_argument('--screendump-on', action='append', default=[],
                        help='MARKER=HOST_PNG: capture the guest screen when MARKER appears in the command output (repeatable)')
    parser.add_argument('--qmp-port', type=int, default=0,
                        help='QEMU QMP TCP port (defaults to mon_port + 1)')
    parser.add_argument('--monitor-on', action='append', default=[],
                        help='MARKER=HMP_COMMAND: run a QEMU monitor command when MARKER appears in the command output (repeatable)')
    args = parser.parse_args()

    kit = args.kit
    qemu = os.path.join(kit, 'bin/macos-arm64/qemu-system-i386')
    image = args.image or os.path.join(kit, 'unixware10.qcow2')
    if not os.path.isfile(qemu):
        print('SKIP: LEMU qemu-system-i386 not found at', qemu)
        return 2
    if not os.path.isfile(image):
        print('SKIP: UnixWare 1.0 image not found at', image)
        return 2

    os.makedirs(args.work, exist_ok=True)
    copy = os.path.join(args.work, 'ux-probe.qcow2')
    if os.environ.get('REUNIX_PROBE_REUSE_IMAGE') == '1' and os.path.isfile(copy):
        pass
    else:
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
        '-qmp', 'tcp:127.0.0.1:%d,server,nowait' % (args.qmp_port or (args.mon_port + 1)),
    ], stdout=log, stderr=subprocess.STDOUT)
    try:
        g = Guest(args.telnet_port)
        if not g.login():
            print('FAIL: guest login did not complete')
            return 1
        os.makedirs(args.tftp, exist_ok=True)
        uploads = args.upload or [os.path.join(args.tftp, 'probe') + '=probe']
        names = []
        for spec in uploads:
            local, _, remote = spec.partition('=')
            remote = remote or os.path.basename(local)
            if not os.path.isfile(local):
                print('FAIL: missing upload', local)
                return 1
            shutil.copyfile(local, os.path.join(args.tftp, remote))
            names.append(remote)
        get = ''.join('binary\nget %s\n' % n for n in names) + 'quit\n'
        g.send('tftp 192.168.1.10 <<EOF\n' + get + 'EOF\n')
        g.read_until(r'# ', 180)
        # Keep every guest tty input line under the SVR4 canonical line buffer;
        # a single long line is truncated before the shell sees the command.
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
        pending = []
        for spec in args.screendump_on:
            marker, _, target = spec.partition('=')
            pending.append(['shot', marker, target])
        for spec in args.monitor_on:
            marker, _, command = spec.partition('=')
            pending.append(['mon', marker, command])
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
                for item in list(pending):
                    if item[1] in text:
                        kind, marker, target = item
                        if kind == 'mon':
                            if target.startswith('qmp:'):
                                spec = target[4:].strip()
                                if spec[:1] in '[{':
                                    events = json.loads(spec)
                                else:
                                    parts = spec.split()
                                    events = [
                                        {'type': 'key',
                                         'data': {'down': parts[0] == 'down',
                                                  'key': {'type': 'qcode', 'data': key}}}
                                        for key in parts[1:]]
                                qmp_send(args.qmp_port or (args.mon_port + 1), events)
                            else:
                                monitor_cmd(args.mon_port, target, 0.8)
                            print('MONITOR %s' % target)
                            pending.remove(item)
                            continue
                        target = item[2]
                        want_png = target.endswith('.png')
                        ppm = target[:-4] + '.ppm' if want_png else target
                        if screendump(args.mon_port, ppm):
                            if want_png and not ppm_to_png(ppm, target):
                                print('FAIL: could not convert', ppm, 'to', target)
                                return 1
                            print('SCREENDUMP %s' % target)
                            pending.remove(item)
                        else:
                            print('FAIL: screendump %s' % ppm)
                            return 1
                if re.search(r'W3_S4_RC=[0-9]+', text):
                    break
        text = ''.join(chunks).replace('\r', '')
        if os.environ.get('REUNIX_PROBE_RAW'):
            print(text)
        else:
            print('\n'.join(line for line in text.splitlines()
                            if 'REUNIX_' in line or 'W3_' in line or 'MARCO_' in line or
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
