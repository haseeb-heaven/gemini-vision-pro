# ReUnix Driver Support (IA-32 / QEMU PC)

Status of every device driver in the ReUnix V7/IA-32 kernel, the QEMU flags
used to exercise it, and the test evidence recorded on the integration
baseline (`integration/v7-baseline`, 2026-12-25, QEMU 11.2.0 on macOS arm64).

Only devices with a reproducible test are marked **validated**. Anything
listed under [Unsupported / unverified](#unsupported--unverified) is not
claimed to work.

## Test environment and QEMU device profile

`tools/run-qemu.sh` launches the guest with:

```sh
qemu-system-i386 -M pc -m 32M -rtc base=utc \
    -drive file=build-x86/reunix-<ver>-x86.img,format=raw,media=disk -vga std
# normal:   -display cocoa,zoom-to-fit=on -serial file:<log> -monitor none
# headless: -display none -serial file:<log> -monitor none
# debug:    -display none -serial file:<log> -monitor none \
#           -d int,cpu_reset,guest_errors -D <log> -no-reboot
```

No `-device` flags are passed: the QEMU `pc` (i440fx) machine supplies the
i8259 PICs, 8253/8254 PIT, CMOS RTC, i8042 PS/2 keyboard + mouse controller,
8250 UART at COM1, IDE (PIIX) controller for the raw disk image and the
`-vga std` Bochs/QEMU VGA adapter. The driver tests add:

```sh
-m 1024 -rtc base=utc -vga std -display none -serial stdio -monitor none \
+-qmp unix:<sock>,server,nowait        # only for kbd/mouse/fb input injection
```

The `-qmp` monitor is used to inject PS/2 key presses (`send-key`), relative
mouse motion / buttons (`input-send-event`) and to take a framebuffer
`screendump`; it is a host test channel, not a device driver in the guest.

`tests/drivers/run-driver-tests.sh` runs all driver tests. Each script boots a
temporary copy of the image with the serial-shell profile
(`tests/boot/serial-shell.profile`, `/bin/sh` on `/dev/sr0`), installs one
freestanding guest test binary in `/usr/bin/`, and asserts markers from the
captured serial log.

## Driver inventory

### ReUnix-specific drivers (`os/kernel/reunix/`)

| Driver | Device node | Major | Hardware / transport | QEMU device |
|---|---|---|---|---|
| `dev_fb.c` | `/dev/fb0` | char 8 (minor 0) | Bochs VBE linear framebuffer (`-vga std`): PCI vendor/device `1234:1111`, BAR0 via PCI config mechanism #1 (`0xcf8`/`0xcfc`), VBE DISPI ports `0x1ce`/`0x1cf`, 1280x720x32, mapped into kernel VA `0x80000000` through page table slot 512 | `-vga std` |
| `dev_fb.c` | ioctls on fb0 | — | `GET_INFO`, `BLIT_RECT`, `GET_MEM_INFO`, `GET_TIME_INFO`, `WAIT_TICK`, `GET_CPU_STAT`, `GET_PROCS`, `GET_MOUNTS`; RTC/memory/CPU statistics are read-only kernel views | same |
| `dev_input.c` | `/dev/mouse` | char 9 (minor 0) | PS/2 auxiliary port on 8042 (`0x60`/`0x64`), IRQ12, IntelliMouse 4-byte packet negotiation (200/100/80 sample-rate knock) | default `pc` PS/2 mouse |
| `dev_input.c` | `/dev/kbd` | char 10 (minor 0) | Raw scancode events pushed by the console keyboard handler (`os/kernel/dev/sc.c:scrint`, IRQ1) while `/dev/kbd` is open; `REUNIX_KBD_MOD_{SHIFT,CTRL,ALT}` | default `pc` PS/2 keyboard |
| `pty.c` | `/dev/ptym0..3`, `/dev/ptys0..3` | char 11 (minor 0..3 master, 4..7 slave) | Software pseudo-terminals, 1 KiB queues each direction, `TIOCGWINSZ`/`TIOCSWINSZ`, `poll()` readiness | none needed |
| `net_ne2k.c` | network interface `ne0` (netconf socketcall) | — | NE2000 ISA Ethernet (I/O `0x300`, IRQ 9), polled PIO remote-DMA, QEMU PROM MAC; stack in `net_core.c`, `net_inet.c`, `net_tcp.c` | `-device ne2k_isa,netdev=n0,iobase=0x300,irq=9` |

### Historical V7/x86 drivers (`os/kernel/dev/`, C11-modernized)

| Driver | Device / role | Ports / IRQ | Notes |
|---|---|---|---|
| `hd.c` | ATA PIO hard disk (block major 0, char major 4) | `0x1f0`, `0x3f6`, IRQ14 | Root filesystem; `hd0a` = minor 56 (partition entry), `hd0` = minor 2 (whole disk) |
| `md.c` | Memory disk `/dev/md0` (block 2) / `/dev/rmd0` (char 6) | RAM at 14 MiB, 4096 blocks | Used as scratch disk by tests |
| `sr.c` | 8250 UART serial tty `/dev/tty00` (major 3, minor 0 = COM1, minor 1 = COM2) | `0x3f8` IRQ4, `0x2f8` IRQ3 | Scripted QEMU tests use `/dev/sr0` (same major/minor 3:0) |
| `sc.c` | VGA text console `/dev/console` (major 0) + PS/2 keyboard IRQ1 + PIT ch2 speaker | text buffer `0xb8000`, CRTC `0x3d4/0x3d5`, keyboard `0x60`/`0x64` | Kernel `printf` also reaches the console through `putchar()` |
| `tty.c` | Line discipline shared by `sc`/`sr` | — | Used by console, serial and `/dev/tty` |
| `mem.c` | `/dev/mem` (major 1, minor 0), `/dev/kmem` (minor 1), `/dev/null` (minor 2) | — | `/dev/mem` limited to physical < 16 MiB |
| `sys.c` | `/dev/tty` controlling terminal (major 2) | — | Delegates to the process's tty |
| `fd.c` | Floppy controller | `0x3f2`..`0x3f7`, IRQ6 | Built, **not exercised** |
| `cd.c` | ATAPI CD-ROM | `0x170`/`0x370`, IRQ15 | Built, **not exercised** |
| `bio.c` | Buffer cache, `physio()`, `deverror()` | — | Common block-device path |
| `partab.c` | Parity table data | — | Used by tty parity handling |
| `dsort.c` | Disk seek-sort helper | — | Buffer scheduling |

### Device registration and machine glue

- `os/kernel/conf/c.c` — `bdevsw[]` (hd=0, fd=1, md=2), `cdevsw[]`
  (console=0, mem=1, tty=2, sr=3, hd=4, fd=5, md=6, cd=7, fb=8, mouse=9,
  kbd=10, pty=11), `linesw[]`, `rootdev = makedev(0, 56)`,
  `swapdev = makedev(0, 57)`. Device counts are derived from the sentinel
  rows (`os/kernel/sys/main.c`).
- `os/kernel/conf/mch.S` — GDT/IDT, i8259 remap to vectors `0x20..0x2f`,
  per-IRQ handler table (`inttbl`) and interrupt priority masks (`ipltbl`):
  timer IPL6; keyboard, serial, mouse IPL4; floppy, hard disk, CD IPL5.
  Also `copyin`/`copyout`/`fubyte`/`fuword`/`subyte`/`suword` user-pointer
  checks and the framebuffer page-table slot at `0x7ff99000`.
- `os/kernel/sys/machdep.c` — `clkstart()` programs PIT channel 0 mode 3 with
  divisor `(0x1234dd + HZ/2)/HZ` = 19886 (`HZ` is 60 in
  `os/kernel/h/param.h`), and `readrtc()` decodes the CMOS clock through
  `include/reunix/rtc_math.h`.
- `os/kernel/sys/clock.c` — tick processing at `HZ`.
- `os/kernel/sys/prf.c` — `printf` mirrors every kernel byte to COM1
  (`0x3f8`, polled) in addition to the VGA console, which is how headless
  boot diagnostics reach the serial log.
- `os/kernel/conf/hd0conf` — V7 device configuration list for the build.

### Historical sources kept read-only (`kernel/dev/`)

`kernel/dev/` holds the original V7/x86 driver sources for reference:
`bio.c`, `cd.c`, `dsort.c`, `fd.c`, `hd.c`, `md.c`, `mem.c`, `mklib`,
`mx1.c`, `mx2.c`, `partab.c`, `pk0.c`..`pk3.c`, `sc.c`, `sr.c`, `sys.c`,
`tty.c`. Per ADR-004 they are not edited. The historical `mx*` (multiplexer)
and `pk*` (packet/TCP-IP) drivers were **not** carried into the ReUnix kernel
and are not built; ReUnix networking instead uses the ReUnix-authored NE2000
driver and IPv4 stack in `os/kernel/reunix/net_*.c` (see `docs/NETWORKING.md`).

## Validated behaviour and evidence

Commands below were run from the repository root with
`REUNIX_MATERIALS=/Users/haseeb-mir/Documents/Code/ReUnix/reunix-materials`.
QEMU is 11.2.0; `qemu-system-i386` on PATH.

### Build and boot

```sh
./tools/build-reunix-image.sh
# exit 0: Built bootable image: build-x86/reunix-0.0.4-x86.img
#         sha256 bd5a351fa0fe1e9fdfd7e22105914bacdeceb951e9d95b93689b15aa43647725
./tools/test-boot.sh
# PASS test-boot: all serial markers found
```

The serial boot log shows the kernel diagnostic mirror:

```text
Thompson-Ritchie Kernel -- ReUnix
mem = 31832 KiB (detected=31 MiB, usable=31 MiB, reserved=0 MiB)
REUNIX_RTC_OK utc=1798166213
```

### Driver test suite

```sh
sh tests/drivers/run-driver-tests.sh
# PASS console / disk / fb / fb-missing / kbd / mouse / pty / rtc / rtc-edge / serial
# (PASS=10 FAIL=0 BLOCKED=0)
```

The runner's raw serial logs are kept under
`docs/evidence/drivers-issue-575/` together with the host CTest summary for
issue #575.

| Device | Test | Result and raw evidence |
|---|---|---|
| Framebuffer `/dev/fb0` | `tests/drivers/run-qemu-drv-fb.sh` (`drv_fb.c`) | `FBINFO rc=0 width=1280 height=720 pitch=5120 bpp=32 phys=0xfd000000`; blit 64x64 and clip at negative origin return 0; bad user pointer `0x3ffffff0` → `errno=14` (EFAULT) on both `GET_INFO` and `BLIT_RECT`; `BLIT_RECT` with width 0 → `errno=22` (EINVAL); `write()` of 4 bytes returns 4; `GET_MEM_INFO` reports 4096-byte pages; `GET_TIME_INFO rtc_valid=1`; `GET_CPU_STAT hz=60`; `WAIT_TICK 180 ticks elapsed=3 s`; second-process open/close keeps the fb usable. **Pixel format**: u32 `0x00123456` blitted at (10,10) reads back from a QMP `screendump` PPM as `18 52 86` (RGB `0x12,0x34,0x56`), i.e. 32-bit `0x00RRGGBB` little-endian. |
| Keyboard `/dev/kbd` | `tests/drivers/run-qemu-drv-kbd.sh` (`drv_kbd.c`) | QMP `send-key`: `a` → `sc=30 ascii=97 pressed=1 mods=0`, release `sc=30 ascii=0 pressed=0 mods=0`; `shift+b` → `sc=48 ascii=66 pressed=1 mods=1`, release `sc=48 ascii=0 pressed=0 mods=1`; `ctrl+d` → `sc=32 ascii=4 pressed=1 mods=2`, release `sc=32 ascii=0 pressed=0 mods=2`; **E0 extended scan**: `up` → `sc=72(as 0x48) ascii=0 pressed=1 mods=0`, release `pressed=0`; **LED ioctl**: `REUNIX_KBD_IOCTL_SET_LEDS 3` → `GET_LEDS=3`, out-of-range 8 → `EINVAL`, unknown ioctl → `ENOTTY` (`KBD_LEDS ok`); **interrupt storm**: 400 raw QMP key events while not reading → `KBD_STORM count=127` (ring bounded at 127 entries, no crash); `REUNIX_DRV_KBD_OK`. |
| Mouse `/dev/mouse` | `tests/drivers/run-qemu-drv-mouse.sh` (`drv_mouse.c`) | QMP `input-send-event`: rel (x=40,y=20) → `dx=40 dy=20 btn=0 wheel=0`; `wheel-up` → `dx=0 dy=0 btn=0 wheel=-1`; left button down → `btn=1`; up → `btn=0`; **interrupt storm**: 100 motion events while not reading → `MOUSE_STORM count=8 sum_dx=71` (queue stays bounded, motion preserved, no crash); `REUNIX_DRV_MOUSE_OK`. |
| RTC | `tests/drivers/run-qemu-drv-rtc.sh` | Boot with `-rtc base=2024-02-29T12:34:56` produces `REUNIX_RTC_OK utc=1709210096` in the serial log (leap-day BCD decode, century register, UTC epoch). |
| RTC boundaries | `tests/drivers/run-qemu-drv-rtc-edge.sh` | `-rtc base=1970-01-01T00:00:00` → `REUNIX_RTC_OK utc=0`; 1999-12-31 rollover → `utc=946684790` (in range); 2038-01-19T03:14:00 → `utc=2147483640` (≤ INT32_MAX); 2038-01-19T03:14:10 → `REUNIX_RTC_INVALID (range)` instead of wrapping `time` negative. |
| Serial `/dev/sr0` | `tests/drivers/run-qemu-drv-serial.sh` (`drv_serial.c`) | Default speed 13; invalid ioctl → ENOTTY; `TIOCSETP` speed 127 and -1 → EINVAL with speed unchanged; valid speed 14 roundtrip; 1024-byte write succeeds; zero write returns 0; serial minor 2 → ENXIO; absent COM2 (minor 1) open/write/close does not hang (`n=9`). |
| Framebuffer missing | `tests/drivers/run-qemu-drv-fb-missing.sh` (`drv_fb_missing.c`) | Boot with `-vga none`: `/dev/fb0` open fails with `errno=6` (ENXIO), kernel does not fault, `REUNIX_DRV_FB_MISSING_OK`. |
| Timer / PIT | `drv_fb.c` (`WAIT_TICK`, `GET_CPU_STAT`) | 180 one-tick waits span 3 s at `HZ=60`; `GET_CPU_STAT hz=60`. |
| Disk | `tests/drivers/run-qemu-drv-disk.sh` (`drv_disk.c`) | `/dev/rmd0`: 512-byte write/read roundtrip matches; 100-byte truncated read returns 100 matching bytes; 100-byte partial write roundtrip; final-block write succeeds; 1024-byte write crossing the end → EIO and leaves the final block intact; read at end / at offset `0x7fffffff` → EIO. `/dev/hd0`: reads 512 bytes (first byte `fc`). `/dev/rhd0a`: reads 512 bytes; read at block 10000 → EIO; write crossing block 10000 → EIO; unused partition slot 5 → every read returns EIO. |
| Console | `tests/drivers/run-qemu-drv-console.sh` (`drv_console.c`) | Marker written to `/dev/console` is found in the VGA text buffer at physical `0xb8000` (read through `/dev/mem`) and is **absent** from the serial log; marker written to `/dev/sr0` **is** in the serial log (`serial_marker=1 vga_marker_leaked=0`). |
| PTY | `tests/drivers/run-qemu-drv-pty.sh` (`drv_pty.c`) and `tests/kernel/run-qemu-pty-test.sh` | `TIOCSWINSZ`/`TIOCGWINSZ` 40x120 roundtrip; out-of-range pointers → EFAULT; unknown ioctl → ENOTTY (25); master↔slave data flow both directions; slave read returns 0 after master close; master write with no slave open returns `-1 errno=5` (EIO, see fix below); existing `/bin/sh`-over-PTY test still passes (`PASS kernel-pty`). |
| Serial diagnostics | every QEMU run (`tools/test-boot.sh`, driver tests) | Kernel `printf` mirror lands on COM1: boot banner, memory line and `REUNIX_RTC_OK` appear in the `-serial` capture. `/dev/sr0` write reaches the same stream. |
| Error injection / boundaries | `tests/drivers/run-qemu-drv-boundary.sh` (`drv_boundary.c`) | `REUNIX_DRV_BOUNDARY_OK`: `read`/`write`/`ioctl`/`lseek` on fd 999 → `EBADF`; `/dev/fb0` unknown ioctl rejected, bad-pointer `GET_INFO`/`GET_TIME_INFO`/`BLIT_RECT` → `EFAULT`; `/dev/rmd0` zero-length read = 0, far read/write → `EIO`; `/dev/hd0` read-only write rejected, invalid ioctl rejected; `/dev/kbd` and `/dev/mouse` zero-length reads = 0 and invalid ioctls rejected; `/dev/console` invalid ioctl rejected. |
| Networking | `tests/networking/run-qemu-net-*.sh` | NE2000 driver and stack evidence (ARP/IPv4/ICMP/UDP/TCP/DNS/DHCP), pcap captures under `docs/evidence/networking/`; see `docs/NETWORKING.md`. |

### RTC timezone note

The kernel only exposes the UTC epoch (`readrtc()` → `time` and
`REUNIX_FB_IOCTL_GET_TIME_INFO`). The user-configured local timezone is kept
in `/etc/reunix_tz` (offset in minutes, written at image build) and converted
in userland with `reunix_epoch_to_calendar()` from
`include/reunix/rtc_math.h` (used by UDE, `gui/ude/platform_v7.c`). Those
conversions — BCD/binary, 12/24-hour, leap-year validation and UTC+05:30
offset — are covered by `tests/ude/test_rtc.c` in the host `ude-tests` CTest
target (`ctest --test-dir build`: 34/34 passed).

### What scripted tests must use for the console

`/dev/console` (char major 0) is the VGA text console; its output goes to
`0xb8000` (and keyboard input comes from the PS/2 keyboard via IRQ1). It is
**not** captured by QEMU `-serial`. Scripted tests therefore run their shell
and assertion output on `/dev/sr0` (char major 3, minor 0 = 8250 COM1 on
`-serial`), as `tests/boot/serial-shell.profile` does. Kernel `printf`
diagnostics are visible on both because `prf.c` mirrors them to COM1.

## Audit notes

- **Registration**: static tables in `os/kernel/conf/c.c`; `openi()` checks
  `major < nchrdev` / `nblkdev` and returns ENXIO otherwise. No dynamic
  device registration. Minor numbers are validated per driver (`fbopen`,
  `mouseopen`, `kbdopen`, `pty_idx`, `sr open`, `scopen` minor > 0 → ENXIO).
- **IRQ handling**: legacy i8259 only. Handler table and priorities in
  `mch.S`; queues shared with interrupt handlers are protected with
  `spl5()`/`spl7()` (`dev_input.c`, `pty.c`). Mouse IRQ12 is masked at IPL5.
- **I/O ports and MMIO**: port access uses `inb/outb/inw/outw/inl/outl`
  (`os/kernel/h/` inline asm). The framebuffer MMIO is mapped at a kernel-only
  VA (`0x80000000`), above the 64 MiB user window (`0x4000000`), with
  user-visible pixel access only through `BLIT_RECT`/`write` copy-in checks.
- **User pointer validation**: `copyin`/`copyout` (`mch.S`) reject addresses
  outside the 64 MiB user VA window (`ckr`) and, for kernel-context copies,
  addresses below the u-area (`ckw`). Device ioctls use them
  (`fbioctl`, `ptyioctl`, `tty` ioctls). Note that user VA 0 is mapped (V7
  `icode` bootstrap page), so a NULL user pointer is a valid user address and
  is not rejected; only out-of-window addresses fail with EFAULT. Verified by
  the `BADPTR_HIGH`/`BADPTR_CTL`/`BLIT_BADPTR` checks.
- **Known fix from this audit**: `ptywrite()` previously only checked
  "peer not open" for the slave side; a master write with no slave open
  filled the 1 KiB buffer and then slept forever. It now returns EIO on the
  first write when the peer is closed. Covered by the `master_no_slave` case
  in `drv_pty.c`; `tests/kernel/run-qemu-pty-test.sh` still passes.

### Hardware driver error-injection and boundary audit (issue #575)

Real defects found and fixed in this audit (all plain C, 32-bit x86 target):

- **Framebuffer open lifetime** (`os/kernel/reunix/dev_fb.c`): a single
  `fb_is_open` flag meant closing any duplicate fd disabled VBE for every
  opener. Replaced with `fb_open_count`; VBE is disabled only when the last
  opener closes. Regression: `FB_DUP_CLOSE`.
- **Framebuffer blit overflow** (`dev_fb.c`): `blit.x + (int)blit.width`
  overflowed signed 32-bit for large `width`/`height` and accepted dimensions
  above the mode range. Clipping now uses 64-bit intermediate values and
  rejects width/height/stride above 65535 with `EINVAL`. Regression:
  `BLIT_WIDTH_MAX`, `BLIT_WIDTH_BIG`, `BLIT_HEIGHT_BIG`, `BLIT_EDGE`,
  `BLIT_FAR_RIGHT`, `BLIT_FAR_LEFT`, `FBWRITE_PARTIAL`, `FBWRITE_PAST_END`.
- **PS/2 open lifetime** (`os/kernel/reunix/dev_input.c`): opening a second
  keyboard/mouse fd reset queues and closing any fd deactivated the device.
  Both now keep an open count; state resets only on the first open/last close.
- **Keyboard/mouse queue storms**: verified the 128-entry rings bound memory
  and drop/fold rather than corrupt memory (`KBD_STORM count=127`,
  `MOUSE_STORM count=8 sum_dx=71`).
- **Serial minor and speed validation** (`os/kernel/dev/sr.c`): `srclose`,
  `srread`, `srwrite` and `srioctl` indexed `sr[minor(dev)]` without checking
  `minor >= NSR`; `srparam` indexed `srstab[tp->t_ispeed]` with an unvalidated
  signed `char` from `TIOCSETP`, allowing out-of-bounds reads. Added bounds
  checks (`ENXIO`) and speed-index validation (`EINVAL`, reset to 9600 bps).
  Regression: `run-qemu-drv-serial.sh` (bad minor 2, speed 127/-1).
- **Block-device bounds overflow** (`os/kernel/dev/hd.c`,
  `os/kernel/dev/md.c`): `b_blkno + nb > size` could wrap for large block
  offsets. Replaced with subtraction-based checks and negative-block
  rejection (`EIO`). Regression: `MD_READ_FAR`, `MD_WRITE_CROSS`,
  `HDA_WRITE_CROSS`.
- **RTC torn-read acceptance** (`os/kernel/sys/machdep.c`): if the CMOS
  double-read never stabilised after four attempts the previous code still
  decoded the torn registers. It now logs `REUNIX_RTC_INVALID (unstable)` and
  leaves the clock unset. An epoch above `INT32_MAX` is rejected with
  `REUNIX_RTC_INVALID (range)` so 32-bit `time_t` cannot wrap negative.
  Regression: `run-qemu-drv-rtc-edge.sh`.
- **RTC century decode** (`include/reunix/rtc_math.h`): century register
  values outside 19..20 fell back to guessing the century from the 2-digit
  year, so a corrupted century 21 decoded as year 2000. Any century 1..99 is
  now applied and then range-checked against 1970..2099. Regression:
  `tests/ude/test_rtc.c` (`ude-rtc`).
- **Driver harness image path** (`tests/drivers/common.sh`): the scripts
  computed `reunix-0.2.1-x86.img` while the build script produces
  `reunix-v10-0.2.1-x86.img`. Added `drivers_image_path()` using the same
  artifact naming rule.

## Unsupported / unverified

Not present in the kernel at all (confirmed by inspection of
`os/kernel/dev/`, `os/kernel/reunix/`, `os/kernel/conf/c.c` and the build in
`tools/build-kernel.sh`):

- **Network interface cards other than NE2000 ISA** — e1000, RTL8139,
  PCnet/AMD79C970, virtio-net, wireless and any PCI NIC are unsupported. The
  ISA NE2000 driver (`net_ne2k.c`) is the only network driver; the historical
  `pk0..pk3` packet drivers in `kernel/dev/` are not built.
- USB, AHCI/SATA, NVMe, SD/MMC, audio beyond the PC speaker, wireless, RTC
  alarm, programmable DMA controller, ACPI suspend, SMP/APIC, PCI bus
  enumeration beyond the Bochs VGA scan in `dev_fb.c`.
- Multiplexer (`mx1`/`mx2`) and packet (`pk*`) drivers present in the
  read-only historical tree only.
- No PS/2 break/parity error injection, no RTC alarm/periodic interrupt,
  no hardware flow control (RTS/CTS). Keyboard LED commands are exercised
  through the driver ioctl and PS/2 0xED handshake; E0 extended scan codes
  (arrows/navigation/keypad Enter/Slash) are decoded for `/dev/kbd` and the
  text console.

Present but **not exercised** by any test in this workstream (do not treat as
supported):

- Floppy disk `fd.c` (floppy controller IRQ6) and ATAPI CD-ROM `cd.c`
  (IRQ15).
- A physical UART on COM2 (`0x2f8`): the driver opens/writes/closes cleanly
  when no device answers, but no real COM2 device is tested.
- Console audible beep (PIT channel 2 + 8255 port `0x61`) and VGA scroll /
  visual output beyond the text-buffer marker check.
- `/dev/kmem`.

---

## W5 additions (2026-12-26, REUN-50)

Validated in QEMU 11.2.0 with `tests/kernel/run-qemu-w5-core-test.sh` and
`tests/kernel/run-qemu-w5-boot-test.sh`:

| Driver | Device node | Major | QEMU device / flags | Evidence |
|---|---|---|---|---|
| `os/kernel/reunix/dev_pcaudio.c` | `/dev/pcaudio` | char 12 | `pc` PC speaker (PIT channel 2, 8255 port 0x61; QEMU default) | `W5_PCAUDIO_OK freq=880 divisor=1355`, `PCAUDIO_TONE_OK freq=660 ticks=14` |
| `os/kernel/reunix/dev_lp.c` | `/dev/lp` | char 13 | `-parallel file:<path>` at LPT1 0x378/0x379/0x37a (polled) | `W5_LP_OK present=1 bytes_written=25`; host file contains `REUNIX_PARALLEL_PRINT_OK` and the printed motd job |
| `os/kernel/reunix/w5_svc.c` (syscall 73) | — | — | QEMU PIIX4 ACPI PM1a_CNT at 0x604 (S5 poweroff), 8042 reset | `kernel-w5-boot`: QEMU exits with status 0 after `usvc shutdown` |
| `net_kernel.c` NE2000 probe exposed via syscall 73 | `ne0` | — | `-netdev user,id=n0 -device ne2k_isa,netdev=n0,iobase=0x300,irq=9` | `W5_DEV ne0 ... present=1` (kernel-w5-net-time) |

With no parallel backend (`-nic none`, no `-parallel`) the LP status port reads
0xff and `/dev/lp` reports `ENXIO`/absent, as shown by `kernel-w5-core`-style
`devmgr list` (`DEV lp ... absent`). Correcting the list above: the NE2000 ISA
driver (`net_ne2k.c`) is present and validated by `networking-ne2000`; audio
has only the PC speaker tone driver; power management has only ACPI poweroff
and reset. USB, sound cards, ECP/EPP parallel modes and ACPI suspend remain
unsupported (`docs/DESKTOP_LIMITATIONS.md`).
