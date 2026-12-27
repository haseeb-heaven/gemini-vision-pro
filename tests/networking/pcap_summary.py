#!/usr/bin/env python3
"""ReUnix project code; not part of original AT&T Unix.
Summarize a QEMU filter-dump pcap capture: protocol counts and basic frame
validation. Exits nonzero when a --require protocol is absent or a captured
IPv4 header checksum is invalid.
"""
import argparse
import struct
import sys

REQUIRED_NAMES = ("eth", "arp", "ipv4", "icmp", "udp", "tcp")


def parse_pcap(path):
    with open(path, "rb") as handle:
        data = handle.read()
    if len(data) < 24:
        raise ValueError("short pcap header")
    magic = struct.unpack("<I", data[:4])[0]
    if magic == 0xA1B2C3D4:
        endian = "<"
        fixed_nsec = False
    elif magic == 0xD4C3B2A1:
        endian = ">"
        fixed_nsec = False
    elif magic == 0xA1B23C4D:
        endian = "<"
        fixed_nsec = True
    elif magic == 0x4D3CB2A1:
        endian = ">"
        fixed_nsec = True
    else:
        raise ValueError("unknown pcap magic 0x%08x" % magic)
    linktype = struct.unpack(endian + "I", data[20:24])[0]
    pos = 24
    packets = []
    while pos + 16 <= len(data):
        ts_sec, ts_frac, incl_len, _orig_len = struct.unpack(
            endian + "IIII", data[pos:pos + 16])
        pos += 16
        if pos + incl_len > len(data):
            break
        packets.append(data[pos:pos + incl_len])
        pos += incl_len
    return linktype, packets, fixed_nsec


def ip_checksum(hdr):
    if len(hdr) % 2:
        hdr = hdr + b"\0"
    acc = 0
    for i in range(0, len(hdr), 2):
        acc += (hdr[i] << 8) | hdr[i + 1]
        acc = (acc & 0xFFFF) + (acc >> 16)
    return (~acc) & 0xFFFF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pcap")
    ap.add_argument("--require", default=",".join(REQUIRED_NAMES))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    linktype, packets, _ = parse_pcap(args.pcap)
    counts = {name: 0 for name in REQUIRED_NAMES}
    counts["total"] = len(packets)
    bad_ip_csum = 0
    arp_requests = 0
    arp_replies = 0
    truncated = 0
    for pkt in packets:
        if len(pkt) < 14:
            truncated += 1
            continue
        counts["eth"] += 1
        etype = struct.unpack("!H", pkt[12:14])[0]
        if etype == 0x0806:
            if len(pkt) >= 14 + 28:
                counts["arp"] += 1
                op = struct.unpack("!H", pkt[14 + 6:14 + 8])[0]
                if op == 1:
                    arp_requests += 1
                elif op == 2:
                    arp_replies += 1
            else:
                truncated += 1
        elif etype == 0x0800:
            if len(pkt) < 14 + 20:
                truncated += 1
                continue
            ip = pkt[14:]
            ihl = (ip[0] & 0x0F) * 4
            if (ip[0] >> 4) != 4 or ihl < 20 or len(ip) < ihl:
                truncated += 1
                continue
            if ip_checksum(ip[:ihl]) != 0:
                bad_ip_csum += 1
            counts["ipv4"] += 1
            proto = ip[9]
            if proto == 1:
                counts["icmp"] += 1
            elif proto == 6:
                counts["tcp"] += 1
            elif proto == 17:
                counts["udp"] += 1
    missing = [name for name in args.require.split(",") if name and counts.get(name, 0) == 0]
    result = {
        "file": args.pcap,
        "linktype": linktype,
        "counts": counts,
        "arp_requests": arp_requests,
        "arp_replies": arp_replies,
        "bad_ip_checksum": bad_ip_csum,
        "truncated": truncated,
        "missing": missing,
    }
    if args.json:
        import json
        print(json.dumps(result))
    else:
        print("PCAP_SUMMARY eth=%d arp=%d ipv4=%d icmp=%d udp=%d tcp=%d "
              "arp_requests=%d arp_replies=%d bad_ip_checksum=%d truncated=%d" % (
                  counts["eth"], counts["arp"], counts["ipv4"], counts["icmp"],
                  counts["udp"], counts["tcp"], arp_requests, arp_replies,
                  bad_ip_csum, truncated))
        if missing:
            print("PCAP_MISSING " + ",".join(missing))
    if missing or bad_ip_csum != 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
