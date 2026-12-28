# ReUnix Networking (issue #53, #486, #575)

Status: end-to-end TCP/IP stack for the V7/IA-32 ReUnix kernel with a real NIC
driver, DNS resolver, DHCP client and QEMU integration evidence. All ReUnix
code is C11 (IA-32) and lives in ReUnix project files; historical sources stay
read-only.

## Scope delivered

- **NIC driver**: NE2000 ISA (QEMU `ne2k_isa`, iobase `0x300`, IRQ 9) using a
  PIO-only remote-DMA model with polled receive. No PCI enumeration, no ISA DMA
  controller, no interrupt-driven receive. Probed at boot from
  `os/kernel/reunix/net_kernel.c`; if no card is present the stack stays up with
  `ifconfig` reporting `DOWN`.
- **Protocol stack** (`os/kernel/reunix/net_core.c`, `net_tcp.c`, portable and
  host-testable):
  - Ethernet II framing and dispatch (IPv4 `0x0800`, ARP `0x0806`)
  - ARP request/reply, 8-entry cache, 4-entry pending-packet queue
  - IPv4 header validation and checksum; broadcast destinations (all-ones and
    subnet broadcast) transmit on the Ethernet broadcast address without ARP;
    IPv4 fragmentation on transmit (datagrams above 1480 bytes of payload are
    split on 8-byte boundaries) and bounded reassembly on receive (2 slots,
    up to 2048 bytes, 8 fragments per datagram, 30 s TTL, overlapping
    fragments rejected per RFC 5722, malformed/short fragments counted in
    `ip_reasm_fail`/`ip_drop`)
  - ICMP echo request auto-reply and raw ICMP socket delivery
  - UDP checksum, port lookup, and a 4-datagram receive queue per socket
  - TCP RFC 793 state machine: handshake, listen/accept, in-order receive with
    fixed 2 KiB window, MSS 536, go-back-N retransmission with exponential
    backoff (200 ms initial, 6 retries), FIN close with TIME_WAIT, RST handling,
    half-close (`shutdown(SHUT_WR)`). No congestion control, SACK, timestamps,
    window scaling, or out-of-order reassembly.
  - Static routing table with longest-prefix match and default gateway
- **Socket integration** (`os/kernel/reunix/net_inet.c`, `sys/socket.c`):
  AF_INET SOCK_STREAM/SOCK_DGRAM/SOCK_RAW. The legacy loopback path
  (`inet:<port>`, 127.0.0.1/0.0.0.0) is unchanged; non-loopback addresses use
  the `net:<a.b.c.d>:<port>` encoding in `posix_shim.c`.
  - Nonblocking mode (`fcntl O_NONBLOCK` + socketcall op 17): `recv`, `recvfrom`
    and `accept` return `EAGAIN` when not ready; `connect` returns
    `EINPROGRESS` and readiness is reported through `poll`/`select` (`POLLOUT`);
    `getsockname`/`getpeername` report the bound/connected endpoint
  - `poll`/`select` readiness for listening sockets (pending accept queue) and
    connected/TCP and UDP sockets
  - `setsockopt` accepts `SO_REUSEADDR`, `SO_BROADCAST`, `SO_KEEPALIVE`,
    `SO_SNDBUF`, `SO_RCVBUF`, `SO_REUSEPORT`, `SO_LINGER`, and stores
    `SO_RCVTIMEO`/`SO_SNDTIMEO`; receive timeouts are enforced by the socket
    wrapper and `SO_SNDTIMEO` is passed to the kernel so a blocked TCP send
    returns `EAGAIN` after the deadline. `getsockname`/`getpeername` return
    the local/remote endpoint through socketcall ops 18/19. Unknown options
    return `ENOPROTOOPT`.
- **Configuration API**: `socketcall` operations 13-16 expose netconf, counters,
  ARP cache, and routes. Defaults match QEMU user networking:
  10.0.2.15 / 255.255.255.0 / gateway 10.0.2.2.
- **Userland tools** (`os/user/cmd_*.c`): `ifconfig`, `ping` (IP or hostname),
  `netstat`, `arp`, `route [add]`, `nettest`, `netcfg`, `ntpdate`, `nslookup`,
  `dhclient`.

## DNS resolver

Implemented in the ReUnix C library over the UDP socket API:

- `reunix_dns_wire.h` encodes A/IN queries and parses responses (name
  compression, CNAME chains, NXDOMAIN, truncated and malformed message
  rejection).
- `posix_shim.c` provides `reunix_dns_query`, `reunix_dns_resolve`,
  `res_query`/`res_search`/`res_nquery`; `getaddrinfo` resolves literal IPv4,
  `localhost`, `/etc/hosts`, then DNS; `gethostbyname`, `dn_expand`,
  `ns_name_uncompress` and numeric `getnameinfo` are implemented.
- Nameserver selection: `/etc/hostname`/`/etc/resolv.conf`
  (`nameserver <ip>`, default `10.0.2.3` for QEMU user net); test overrides
  `REUNIX_DNS_SERVER` and `REUNIX_DNS_PORT`. `/etc/resolv.conf` is installed in
  the image and rewritten by `netcfg apply` and `dhclient`.
- `/usr/bin/nslookup <host>` prints `NSLOOKUP_OK name=... address=...`.

## DHCP client

`/usr/bin/dhclient` is an RFC 2131 DHCPv4 client using the kernel broadcast
send path and the UDP socket API: DISCOVER → OFFER → REQUEST → ACK, then
applies address/netmask/gateway through the netconf socketcall and writes
`/etc/resolv.conf`. Lease timers (options 51/58/59) are parsed, and
`dhclient --renew` performs an immediate RENEWING-state unicast REQUEST
(ciaddr set, no requested-address/server-id option) to the server and applies
the ACK. Verified against QEMU user-net's DHCP server, which leases
`10.0.2.15` to the emulated NE2000 MAC. Rebinding, lease release and a
background daemon loop remain unimplemented.

## Packet-level evidence

Every QEMU network test passes `-object filter-dump,...,file=...pcap` and runs
`tests/networking/pcap_summary.py`, which counts Ethernet/ARP/IPv4/ICMP/UDP/TCP
frames and validates IPv4 header checksums. Final captures and serial logs are
stored under `docs/evidence/networking/`:

| Capture | Required protocols | Result |
|---|---|---|
| `net-nic.pcap` | eth, arp, ipv4, icmp, udp, tcp | all present, 0 bad IPv4 checksums |
| `net-inbound.pcap` | eth, arp, ipv4, tcp | all present, 0 bad IPv4 checksums |
| `net-dns.pcap` | eth, arp, ipv4, icmp, udp, tcp | all present, 0 bad IPv4 checksums |
| `net-dhcp.pcap` | eth, arp, ipv4, udp, tcp | all present, 0 bad IPv4 checksums |
| `net-sockapi.pcap` | eth, arp, ipv4, udp, tcp | all present, 0 bad IPv4 checksums |
| `net-config-link.pcap` | eth, arp, ipv4, icmp | all present, 0 bad IPv4 checksums |

## Tests

Host unit tests (CTest, no QEMU):

- `tests/networking/test_net_stack.c` (`reunix-net-protocol-test`), 126 checks:
  checksums, routing table bounds, Ethernet/ARP, ICMP echo reply, UDP exchange,
  bad UDP checksum drop, bounded UDP receive queue, TCP handshake, 1500-byte
  transfer, retransmission after one and after repeated drops, multi-socket
  isolation, SYN retry exhaustion, FIN/TIME_WAIT, RST to a closed port,
  malformed Ethernet/ARP/IPv4/UDP/TCP frames, IPv4 fragmentation/reassembly
  (out-of-order, overlap rejection, TTL expiry, slot exhaustion, malformed
  fragment drop, transmit fragmentation), interface-down transmit failure, and
  PCB/route table exhaustion.
- `tests/networking/test_dns_wire.c` (`reunix-dns-wire-test`), 23 checks:
  query encoding, A parsing, compressed and uncompressed answer names, CNAME
  chain, wrong transaction ID, NXDOMAIN, truncated flag and short rdata.

QEMU integration tests (`tests/suites.manifest`):

- `tests/networking/run-qemu-net-nic-test.sh` (`PASS kernel-net-nic`):
  loopback regression, ifconfig, **ICMP ping to 10.0.2.2** (verified reply),
  TCP and UDP against host endpoints, ARP/route/netstat, pcap protocol check.
- `tests/networking/run-qemu-net-inbound-test.sh` (`PASS kernel-net-inbound`):
  guest TCP server with QEMU `hostfwd`, host client connects and exchanges
  `PING`/`PONG`.
- `tests/networking/run-qemu-net-dns-test.sh` (`PASS kernel-net-dns`): external
  DNS (`example.com` via QEMU slirp DNS), deterministic host DNS responder via
  10.0.2.2, then ping and TCP to the resolved name; a second responder returns
  truncated (TC) UDP replies so the client has to retry over TCP.
- `tests/networking/run-qemu-net-dhcp-test.sh` (`PASS kernel-net-dhcp`):
  stale address, `dhclient --renew` lease plus immediate renewal, applied
  interface configuration, DNS and TCP over the lease.
- `tests/networking/run-qemu-net-sockapi-test.sh` (`PASS kernel-net-sockapi`):
  socket options, `SO_RCVTIMEO` EAGAIN, enforced `SO_SNDTIMEO` EAGAIN on a
  stalled peer, `getsockname`/`getpeername` (UDP, TCP client, listener),
  `O_NONBLOCK` recv/accept/connect, `poll`/`select`, TCP half-close.
- `tests/networking/run-qemu-net-config-link-test.sh`
  (`PASS kernel-net-config-link`): ifconfig set/readback, route add/list, QMP
  link down (ping timeout) and link up (ping success).

All QEMU runs use `ne2k_isa,netdev=n0,iobase=0x300,irq=9` with QEMU 11.2.0 on
macOS arm64 (i386 guest). Driver error-injection and boundary tests are in
`tests/drivers/run-qemu-drv-boundary.sh` (`PASS drivers-boundary`).

## Packet buffer ownership

- `struct net_stack` is static (one instance in the kernel). It owns the
  transmit scratch frame (`txbuf`), ARP pending frames, TCP send/retransmit
  buffers, UDP datagram queues, and ICMP raw queues. No heap allocation and no
  dynamic lifetime.
- Receive frames: the NE2000 driver copies the frame from NIC ring memory into
  a static receive buffer and passes a borrowed pointer to `net_stack_input`.
- Transmit: callers build IP payloads on their own stack; `net_send_ip` builds
  the IP+Ethernet frame in `txbuf` and passes it to the NIC driver, which copies
  it into NIC memory before returning.

## Driver details

- Registers: CR/ISR/RSAR/RBCR/PSTART/PSTOP/BNRY/RCR/TCR/DCR + data port.
- Byte-wide PIO transfers (`DCR=0x48`); receive ring pages `0x46..0x80`;
  transmit buffer page `0x40`; `CURR` initialized to `PSTART+1`.
- QEMU stores the PROM MAC duplicated in 16-bit words, so the driver reads even
  PROM bytes.
- Receive is polled from process context (`net_kernel_poll()` inside socket
  syscalls and `poll()`); a clock tick (`net_clock_tick()`, called from V7
  `clock()`) advances the millisecond counter used for retransmission timers.
- A boot-time fix in `os/kernel/linker.ld` (mch.o sections placed first) keeps
  the V7/x86 real-mode PC16 relocations in range as the kernel text grows.
- The boot page tables are placed right after the kernel image, and the
  framebuffer page table occupies page 9 after `end`. With the kernel linked
  at `0x7fc00000` and loaded at `0x10000`, `end` must stay at or below
  `0x7fc86000` so that page 9 stays below the VGA legacy window at physical
  `0xa0000`. The reassembly pool is sized (2 slots, 2048 bytes) to keep that
  margin; growing the static network stack further needs a boot-time page
  table relocation first.

## Limitations and known gaps

- IPv4 fragmentation/reassembly is bounded: 2 reassembly slots, 2048-byte
  maximum datagram, 8 fragments per datagram, 30 s reassembly TTL; the
  socket receive queues still cap one datagram at 512 bytes (UDP and raw).
- No IPv6, multicast or packet forwarding.
- Single interface and static/default routing only; no route delete API.
- TCP: no congestion control, SACK, timestamps, window scaling or out-of-order
  reassembly; MSS options are ignored (always 536).
- DNS: A/IN only, UDP with TCP fallback when the reply sets TC (the TCP
  query/response uses a 2-byte length prefix; covered by the host DNS
  responder in the QEMU test), no PTR/reverse lookup, supports only one
  nameserver from `/etc/resolv.conf`.
- DHCP: initial lease acquisition only; no renew/rebind/release, no hostname or
  client-ID options beyond chaddr.
- Socket options: `SO_RCVTIMEO` and `SO_SNDTIMEO` are enforced;
  `getsockname`/`getpeername` are implemented; no `MSG_PEEK`, no
  scatter/gather I/O.
- NE2000 ISA is the only supported NIC; no e1000/RTL8139/PCI NIC support and no
  interrupt-driven receive.
- Link status is inferred from traffic timeouts (the NE2000 driver has no link
  register); traffic resumes after the link is restored.
- No ARP expiry/aging and no gratuitous ARP.
