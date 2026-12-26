#!/usr/bin/env python3
# ReUnix project code; not part of original AT&T / Bell Labs Unix.
# Host-side QEMU driver for the ReUnix performance and reliability baselines.
# It boots a copy of the release image with a serial console profile, timestamps
# every serial line, and drives keyboard/mouse and screendumps over QMP.

import argparse
import hashlib
import json
import os
import re
import select
import shutil
import socket
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
V7FS = os.path.join(ROOT, "build", "v7fs_tool")
QEMU_ARGS = ["-M", "pc", "-rtc", "base=utc", "-vga", "std", "-display", "none",
             "-serial", "stdio", "-monitor", "none", "-nic", "none"]

PROFILE = """PATH=/usr/bin:/bin
export PATH
/etc/mount /dev/hd0e /usr >/dev/null 2>&1
echo PERF_PROFILE_START >/dev/sr0
chmod 0600 /etc/shadow >/dev/null 2>&1
mkdir /root >/dev/null 2>&1
chmod 0700 /root >/dev/null 2>&1
mkdir /home >/dev/null 2>&1
chmod 0755 /home >/dev/null 2>&1
mkdir /home/reunix >/dev/null 2>&1
chown reunix /home/reunix >/dev/null 2>&1
chmod 0700 /home/reunix >/dev/null 2>&1
mkdir /home/guest >/dev/null 2>&1
chown guest /home/guest >/dev/null 2>&1
chmod 0700 /home/guest >/dev/null 2>&1
/etc/update
sync
echo PERF_PROFILE_READY >/dev/sr0
/usr/bin/ude </dev/null >/dev/sr0 2>&1 &
echo PERF_UDE_SPAWNED >/dev/sr0
exec /bin/sh < /dev/sr0 > /dev/sr0 2>&1
"""

SHELL_PROFILE = """PATH=/usr/bin:/bin
export PATH
/etc/mount /dev/hd0e /usr >/dev/null 2>&1
echo PERF_PROFILE_START >/dev/sr0
exec /bin/sh < /dev/sr0 > /dev/sr0 2>&1
"""


def prepare_image(image, workdir, profile_text, name="test.img"):
    dest = os.path.join(workdir, name)
    shutil.copyfile(image, dest)
    subprocess.run([V7FS, "mknod", dest, "a", "/dev/sr0", "020666", "3", "0"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    prof = os.path.join(workdir, "profile")
    with open(prof, "w") as fh:
        fh.write(profile_text)
    subprocess.run([V7FS, "put", dest, "a", prof, "/.profile", "0755"],
                   check=True, stdout=subprocess.DEVNULL)
    return dest


class VM:
    def __init__(self, image, workdir, mem, log_path, serial_profile=PROFILE,
                 extra_conf=None):
        self.workdir = workdir
        os.makedirs(workdir, exist_ok=True)
        self.image = prepare_image(image, workdir, serial_profile)
        mk = os.path.join(workdir, "mk300.sh")
        with open(mk, "w") as fh:
            for i in range(300):
                fh.write("> /tmp/perf300/f%d\n" % i)
        subprocess.run([V7FS, "put", self.image, "a", mk, "/perf_mk300", "0755"],
                       check=True, stdout=subprocess.DEVNULL)
        rm = os.path.join(workdir, "rm300.sh")
        with open(rm, "w") as fh:
            for i in range(300):
                fh.write("/bin/rm -f /tmp/perf300/f%d\n" % i)
        subprocess.run([V7FS, "put", self.image, "a", rm, "/perf_rm300", "0755"],
                       check=True, stdout=subprocess.DEVNULL)
        if extra_conf:
            conf_path, conf_text, conf_dest = extra_conf
            with open(conf_path, "w") as fh:
                fh.write(conf_text)
            subprocess.run([V7FS, "put", self.image, "a", conf_path, conf_dest, "0644"],
                           check=True, stdout=subprocess.DEVNULL)
        self.sock = os.path.join(workdir, "qmp.sock")
        if os.path.exists(self.sock):
            os.unlink(self.sock)
        self.log_path = log_path
        self.logf = open(log_path, "w")
        self.lines = []
        self.buf = b""
        self.mem = mem
        self.cmd = ["qemu-system-i386", "-M", "pc", "-m", mem, "-rtc", "base=utc",
                    "-drive", f"file={self.image},format=raw,media=disk",
                    "-vga", "std", "-display", "none", "-serial", "stdio",
                    "-monitor", "none", "-nic", "none",
                    "-qmp", f"unix:{self.sock},server,nowait"]
        self.proc = None
        self.qmp = None
        self.t0 = None

    def start(self):
        self.t0 = time.monotonic()
        self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, bufsize=0)

    def connect_qmp(self):
        # QEMU can accept the unix socket before its monitor handshake is
        # live; reconnect until the QMP greeting arrives.
        deadline = time.monotonic() + 10
        while True:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(15.0)
            try:
                s.connect(self.sock)
                self.qmp = s
                self.qmp_buf = b""
                self.qmp_message()  # greeting
                self.qmp_cmd({"execute": "qmp_capabilities"})
                return
            except (FileNotFoundError, ConnectionRefusedError, socket.timeout, TimeoutError):
                try:
                    s.close()
                except Exception:
                    pass
                if time.monotonic() > deadline:
                    raise RuntimeError("QMP handshake failed")
                time.sleep(0.05)

    def now(self):
        return time.monotonic() - self.t0

    def qmp_message(self):
        while True:
            if b"\n" in self.qmp_buf:
                line, self.qmp_buf = self.qmp_buf.split(b"\n", 1)
                return json.loads(line)
            chunk = self.qmp.recv(65536)
            if not chunk:
                raise EOFError("QMP closed")
            self.qmp_buf += chunk

    def qmp_cmd(self, obj):
        self.qmp.sendall((json.dumps(obj) + "\n").encode())
        while True:
            msg = self.qmp_message()
            if "return" in msg or "error" in msg:
                return msg

    def key(self, *qcodes):
        self.qmp_cmd({"execute": "send-key",
                      "arguments": {"keys": [{"type": "qcode", "data": k}
                                             for k in qcodes]}})

    def type_text(self, text, delay=0.012):
        for ch in text:
            self.key(ch)
            time.sleep(delay)

    def mouse_move(self, dx, dy):
        self.qmp_cmd({"execute": "input-send-event",
                      "arguments": {"events": [
                          {"type": "rel", "data": {"axis": "x", "value": dx}},
                          {"type": "rel", "data": {"axis": "y", "value": dy}}]}})

    def pump(self, duration=0.0):
        end = time.monotonic() + duration
        while True:
            remain = end - time.monotonic()
            if remain < 0:
                remain = 0 if duration > 0 else 0
            r, _, _ = select.select([self.proc.stdout], [], [], max(0.0, remain) if duration > 0 else 0.0)
            if not r:
                break
            chunk = os.read(self.proc.stdout.fileno(), 65536)
            if not chunk:
                break
            now = self.now()
            self.buf += chunk
            while b"\n" in self.buf:
                line, self.buf = self.buf.split(b"\n", 1)
                text = line.decode("latin1").replace("\r", "")
                rec = {"t": now, "text": text}
                self.lines.append(rec)
                self.logf.write(f"{now:9.3f} {text}\n")
                self.logf.flush()
            if duration <= 0:
                # drain whatever is immediately available, then stop
                r2, _, _ = select.select([self.proc.stdout], [], [], 0)
                if not r2:
                    break

    def wait_line(self, exact, timeout, start=0):
        end = time.monotonic() + timeout
        while True:
            for rec in self.lines[start:]:
                if rec["text"].strip() == exact:
                    return rec
            if time.monotonic() >= end:
                return None
            self.pump(0.05)

    def wait_match(self, pattern, timeout, start=0, regex=False):
        rx = re.compile(pattern) if regex else None
        end = time.monotonic() + timeout
        while True:
            for i in range(start, len(self.lines)):
                text = self.lines[i]["text"]
                if (rx.search(text) if rx else pattern in text):
                    return i, self.lines[i]
            if time.monotonic() >= end:
                return None, None
            self.pump(0.05)

    def shell(self, command):
        self.proc.stdin.write((command + "\n").encode())
        self.proc.stdin.flush()

    def shell_run(self, command, timeout=20):
        """Run a command in the serial shell and return output lines and the
        begin/end marker timestamps."""
        begin = "PERF_BEGIN_%d" % (len(self.lines) + 1000)
        end = "PERF_END_%d" % (len(self.lines) + 1000)
        cmd = "echo %s; %s; echo %s" % (begin, command, end)
        start_idx = len(self.lines)
        self.shell(cmd)
        rb = self.wait_line(begin, timeout, start_idx)
        re_ = self.wait_line(end, timeout, start_idx)
        if rb is None or re_ is None:
            return None
        out = []
        seen_begin = False
        for rec in self.lines[start_idx:]:
            if rec["text"].strip() == end:
                break
            if seen_begin:
                out.append(rec["text"])
            elif rec["text"].strip() == begin:
                seen_begin = True
        return {"begin": rb["t"], "end": re_["t"], "elapsed_ms": (re_["t"] - rb["t"]) * 1000.0,
                "output": out}

    def shell_bg(self, command, timeout=10):
        begin = "PERF_BGBEGIN_%d" % (len(self.lines) + 2000)
        end = "PERF_BGEND_%d" % (len(self.lines) + 2000)
        start_idx = len(self.lines)
        self.shell("echo %s; %s & echo %s" % (begin, command, end))
        rb = self.wait_line(begin, timeout, start_idx)
        re_ = self.wait_line(end, timeout, start_idx)
        return rb is not None and re_ is not None

    def dump(self, path):
        if os.path.exists(path):
            os.unlink(path)
        t_cmd = time.monotonic()
        self.qmp_cmd({"execute": "screendump", "arguments": {"filename": path}})
        deadline = time.monotonic() + 2
        last_size = -1
        while time.monotonic() < deadline:
            if os.path.exists(path):
                size = os.path.getsize(path)
                if size > 100000 and size == last_size:
                    break
                last_size = size
            time.sleep(0.001)
        return {"t_cmd": t_cmd - self.t0, "t_done": self.now(),
                "ms": (time.monotonic() - t_cmd) * 1000.0,
                "sha": file_sha(path), "path": path}

    def stop(self):
        if self.proc:
            self.proc.kill()
            self.proc.wait()
        if self.qmp:
            try:
                self.qmp.close()
            except Exception:
                pass
        self.logf.close()


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_vmstat(lines):
    data = {}
    for line in lines:
        m = re.match(r"\s*procs\s+r:\s*(\d+)\s+total:\s*(\d+)", line)
        if m:
            data["runnable_procs"] = int(m.group(1))
            data["total_procs"] = int(m.group(2))
        m = re.match(r"\s*memory\s+free:\s*(\d+)\s+KiB\s+allocated:\s*(\d+)\s+KiB", line)
        if m:
            data["free_kib"] = int(m.group(1))
            data["allocated_kib"] = int(m.group(2))
        m = re.match(r"\s*cpu\s+user:\s*(\d+)\s+sys:\s*(\d+)\s+idle:\s*(\d+)", line)
        if m:
            data["user_ticks"] = int(m.group(1))
            data["sys_ticks"] = int(m.group(2))
            data["idle_ticks"] = int(m.group(3))
        m = re.match(r"\s*uptime\s+(\d+)\s+seconds", line)
        if m:
            data["uptime_s"] = int(m.group(1))
    return data


def run_boot(image, workdir, mem, out_path, do_session=False, soak_s=300):
    log_path = os.path.join(workdir, "serial.log")
    vm = VM(image, workdir, mem, log_path)
    result = {"qemu": " ".join(vm.cmd), "mem": mem}
    try:
        vm.start()
        ready_idx, ready = vm.wait_match("REUNIX_UDE_READY", 30)
        vm.connect_qmp()
        if ready is None:
            raise RuntimeError("UDE did not become ready")
        markers = {}
        for marker in ("Thompson-Ritchie Kernel -- ReUnix", "REUNIX_RTC_OK",
                       "REUNIX_ROOTFS_OK", "REUNIX_INIT_OK", "PERF_PROFILE_START",
                       "PERF_PROFILE_READY", "PERF_UDE_SPAWNED"):
            for rec in vm.lines:
                if rec["text"].startswith(marker):
                    markers[marker] = rec["t"]
                    break
        markers["REUNIX_UDE_READY"] = ready["t"]
        result["markers"] = markers
        result["boot_to_initial_ready_ms"] = round(ready["t"] * 1000.0, 1)
        result["ude_start_ms"] = round((ready["t"] - markers.get("PERF_UDE_SPAWNED", 0.0)) * 1000.0, 1)
        if "PERF_PROFILE_START" in markers and "PERF_PROFILE_READY" in markers:
            result["profile_setup_ms"] = round(
                (markers["PERF_PROFILE_READY"] - markers["PERF_PROFILE_START"]) * 1000.0, 1)
        # Login: username Enter, then password Enter.
        vm.pump(0.3)
        login_start = time.monotonic()
        vm.type_text("root", 0.012)
        vm.key("ret")
        time.sleep(0.08)
        vm.type_text("root", 0.012)
        t_submit = vm.now()
        vm.key("ret")
        idx, rec = vm.wait_match("REUNIX_SESSION_LOGIN user=root", 8, ready_idx)
        if rec is None:
            raise RuntimeError("UDE login did not complete")
        result["login_submit_to_session_ms"] = round((rec["t"] - t_submit) * 1000.0, 1)
        result["login_keys_to_session_ms"] = round((rec["t"] - (login_start - vm.t0)) * 1000.0, 1)
        vm.pump(0.6)
        # Idle sample 1
        vm.shell_run("echo READY")
        samples = []
        def vmstat_once():
            r = vm.shell_run("/usr/bin/vmstat", 10)
            return parse_vmstat(r["output"]) if r else {}
        s1 = vmstat_once()
        time.sleep(8.0)
        s2 = vmstat_once()
        result["idle_start"] = s1
        result["idle_end"] = s2
        if s1 and s2:
            dt = s2.get("uptime_s", 0) - s1.get("uptime_s", 0)
            du = s2["user_ticks"] - s1["user_ticks"]
            ds = s2["sys_ticks"] - s1["sys_ticks"]
            di = s2["idle_ticks"] - s1["idle_ticks"]
            tot = du + ds + di
            result["idle_window_s"] = dt
            result["idle_cpu"] = {
                "user_ticks": du, "sys_ticks": ds, "idle_ticks": di, "total_ticks": tot,
                "idle_pct": round(100.0 * di / tot, 2) if tot else None,
                "busy_pct": round(100.0 * (du + ds) / tot, 2) if tot else None,
            }
        if not do_session:
            return result
        # Session measurements: apps, window responsiveness, file ops, soak.
        session = {}
        # Create 300 files and list them through the serial shell.
        vm.shell_run("/usr/bin/mkdir /tmp/perf300", 10)
        cre = vm.shell_run("/bin/sh /perf_mk300", 120)
        listr = vm.shell_run("ls /tmp/perf300 > /tmp/perf300.list; /usr/bin/wc -l < /tmp/perf300.list", 60)
        delr = vm.shell_run("/bin/sh /perf_rm300; /usr/bin/rmdir /tmp/perf300", 120)
        session["file_create_300_ms"] = round(cre["elapsed_ms"], 1) if cre else None
        session["file_list_300_ms"] = round(listr["elapsed_ms"], 1) if listr else None
        session["file_list_300_lines"] = [l.strip() for l in (listr["output"] if listr else []) if l.strip()]
        session["file_delete_300_ms"] = round(delr["elapsed_ms"], 1) if delr else None

        # App launch latencies: keyboard shortcut -> UDE REUNIX_ACTION marker.
        shot = os.path.join(workdir, "shot.ppm")
        app_actions = [("Terminal", 1, ["ctrl", "alt", "t"]),
                       ("Files", 2, ["ctrl", "alt", "f"]),
                       ("Editor", 3, ["ctrl", "alt", "e"]),
                       ("Settings", 4, ["ctrl", "alt", "s"]),
                       ("Snake", 31, ["ctrl", "alt", "g"])]
        app_times = {}
        for name, action_id, keys in app_actions:
            vm.pump(0.2)
            start_idx = len(vm.lines)
            t_key = vm.now()
            vm.key(*keys)
            idx, rec = vm.wait_match("REUNIX_ACTION action=%d " % action_id, 5, start_idx)
            marker_ms = None
            if rec is not None:
                m = re.search(r"ms=(\d+)", rec["text"])
                if m:
                    marker_ms = int(m.group(1))
            app_times[name] = {
                "latency_ms": round((rec["t"] - t_key) * 1000.0, 1) if rec else None,
                "action_ms": marker_ms,
            }
        vm.key("q")
        vm.pump(0.4)
        session["app_launch"] = app_times

        # Window responsiveness: overview toggle (input -> action marker).
        resp = []
        for _ in range(5):
            start_idx = len(vm.lines)
            t_key = vm.now()
            vm.key("ctrl", "alt", "o")
            idx, rec = vm.wait_match("REUNIX_ACTION action=17 ", 3, start_idx)
            if rec is not None:
                resp.append(round((rec["t"] - t_key) * 1000.0, 1))
            vm.key("Escape")
            vm.pump(0.25)
        session["window_toggle_ms"] = resp
        # One end-to-end frame-change confirmation via screendump.
        vm.pump(0.2)
        base = vm.dump(shot)["sha"]
        t_key = vm.now()
        vm.key("ctrl", "alt", "o")
        changed = None
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            d = vm.dump(shot)
            if d["sha"] != base:
                changed = d["t_done"]
                break
            time.sleep(0.01)
        session["frame_change_ms"] = round((changed - t_key) * 1000.0, 1) if changed is not None else None
        vm.key("Escape")
        vm.pump(0.2)

        # Soak test.
        soak = []
        soak_start = time.monotonic()
        cycle = 0
        next_sample = time.monotonic()
        while time.monotonic() - soak_start < soak_s:
            if time.monotonic() >= next_sample:
                r = vm.shell_run("/usr/bin/vmstat", 10)
                sample = parse_vmstat(r["output"]) if r else {}
                sample["elapsed_s"] = round(time.monotonic() - soak_start, 1)
                soak.append(sample)
                next_sample = time.monotonic() + 30
            # periodic desktop activity: toggle overview and move pointer.
            vm.key("ctrl", "alt", "o")
            vm.pump(0.25)
            vm.key("Escape")
            vm.pump(0.15)
            vm.mouse_move(20, 10)
            vm.mouse_move(-20, -10)
            vm.pump(0.1)
            cycle += 1
            # check liveness every cycle
            if vm.proc.poll() is not None:
                session["soak_crash"] = True
                break
            time.sleep(1.0)
        r = vm.shell_run("/usr/bin/vmstat", 10)
        final = parse_vmstat(r["output"]) if r else {}
        final["elapsed_s"] = round(time.monotonic() - soak_start, 1)
        soak.append(final)
        session["soak"] = soak
        session["soak_cycles"] = cycle
        session["soak_crashed"] = vm.proc.poll() is not None
        # desktop still responsive after soak
        vm.pump(0.2)
        pre_idx = len(vm.lines)
        t_key = vm.now()
        vm.key("ctrl", "alt", "o")
        idx, rec = vm.wait_match("REUNIX_ACTION action=17 ", 3, pre_idx)
        session["post_soak_toggle_ms"] = round((rec["t"] - t_key) * 1000.0, 1) if rec else None
        vm.key("Escape")
        vm.pump(0.2)
        result["session"] = session
        return result
    finally:
        vm.stop()
        # copy serial log to requested output
        try:
            shutil.copyfile(log_path, out_path)
        except Exception:
            pass


def run_service_recovery(image, workdir, mem, out_path):
    conf = ("service runner type=daemon restart=always max=3 delay=100 "
            "cmd=/usr/bin/svctest 0 0\n"
            "service flaky type=daemon restart=always max=2 delay=100 "
            "cmd=/usr/bin/svctest 150 7\n")
    log_path = os.path.join(workdir, "serial.log")
    vm = VM(image, workdir, mem, log_path, serial_profile=SHELL_PROFILE,
            extra_conf=(os.path.join(workdir, "usvc.conf"), conf, "/etc/usvc.conf"))
    result = {"qemu": " ".join(vm.cmd), "mem": mem}
    try:
        vm.start()
        vm.pump(1.5)
        if vm.shell_run("echo READY", 25) is None:
            raise RuntimeError("shell profile did not start")
        vm.shell_run("mkdir /var/run/usvc", 5)
        start = vm.shell_run("/usr/bin/usvc start runner", 10)
        started = None
        for rec in vm.lines:
            m = re.search(r"USVC_STARTED runner pid=(\d+)", rec["text"])
            if m:
                started = (rec, int(m.group(1)))
                break
        if started is None:
            raise RuntimeError("runner did not start")
        pid = started[1]
        ok = vm.shell_bg("/usr/bin/usvc supervise runner --cycles 120 --interval 100", 5)
        vm.pump(0.5)
        t_kill = vm.now()
        kill_idx = len(vm.lines)
        vm.shell("kill %d" % pid)
        new_start = None
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            for r2 in vm.lines[kill_idx:]:
                if r2["t"] >= t_kill and "USVC_RESTART runner" in r2["text"]:
                    new_start = r2
                    break
            if new_start:
                break
            vm.pump(0.05)
        result["supervisor_background"] = ok
        result["kill_to_restart_ms"] = round((new_start["t"] - t_kill) * 1000.0, 1) if new_start else None
        result["runner_initial_pid"] = pid
        result["restart_marker"] = new_start["text"].strip() if new_start else None
        result["runner_markers"] = [{"t": round(r["t"], 3), "text": r["text"]} for r in vm.lines
                                    if ("USVC_RESTART runner" in r["text"] or "USVC_STARTED runner" in r["text"] or
                                                                "SVCCHILD_START" in r["text"])]
        vm.shell_run("/usr/bin/usvc stop runner", 5)
        # flaky service: fails twice and gives up under supervision
        vm.shell_run("/usr/bin/usvc start flaky", 10)
        vm.shell_run("/usr/bin/usvc supervise flaky --cycles 40 --interval 100", 30)
        result["flaky_markers"] = [r["text"] for r in vm.lines
                                   if r["text"].startswith(("USVC_RESTART flaky", "USVC_GAVE_UP",
                                                            "SVCCHILD_EXIT", "USVC_FAILED flaky"))]
        status = vm.shell_run("/usr/bin/usvc status flaky", 10)
        result["flaky_status"] = status["output"] if status else None
        return result
    finally:
        vm.stop()
        try:
            shutil.copyfile(log_path, out_path)
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--mem", default="32M")
    ap.add_argument("--boot-runs", type=int, default=3)
    ap.add_argument("--soak-seconds", type=int, default=300)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.work, exist_ok=True)
    metrics = {"image": os.path.abspath(args.image),
               "image_sha256": file_sha(args.image),
               "qemu_version": subprocess.check_output(
                   ["qemu-system-i386", "--version"]).decode().splitlines()[0],
               "host_os": "macOS arm64",
               "boot_runs": [], "mem": args.mem}
    def save():
        with open(os.path.join(args.out, "metrics.json"), "w") as fh:
            json.dump(metrics, fh, indent=2)
    for i in range(args.boot_runs):
        work = os.path.join(args.work, "boot%d" % (i + 1))
        out_log = os.path.join(args.out, "boot-run%d-serial.log" % (i + 1))
        print("boot run %d" % (i + 1), flush=True)
        metrics["boot_runs"].append(run_boot(args.image, work, args.mem, out_log))
        save()
    work = os.path.join(args.work, "session")
    out_log = os.path.join(args.out, "session-serial.log")
    print("session run", flush=True)
    metrics["session_run"] = run_boot(args.image, work, args.mem, out_log,
                                      do_session=True, soak_s=args.soak_seconds)
    save()
    work = os.path.join(args.work, "services")
    out_log = os.path.join(args.out, "service-recovery-serial.log")
    print("service recovery run", flush=True)
    metrics["service_recovery"] = run_service_recovery(args.image, work, args.mem, out_log)
    save()
    print("wrote", os.path.join(args.out, "metrics.json"))


if __name__ == "__main__":
    main()
