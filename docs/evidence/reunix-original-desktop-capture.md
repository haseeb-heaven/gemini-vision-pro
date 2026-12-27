# ReUnix Original showcase desktop capture (v0.2.1-v10)

Date: 2026-12-27
Host: macOS arm64, QEMU 11.2.0 (`qemu-system-i386`)
System: ReUnix Original — Research Unix V10 userland + native UDE desktop, IA-32
Image: release `v0.2.1-v10` asset `reunix-v10-0.2.1-x86.img` (152,764,416 bytes),
SHA-256 `d31647cea8e7c94f0779c4db5ffdcbefb8c14aba405d0fac1ca9660cf712cecb`
(`shasum -a 256 reunix-v10-0.2.1-x86.img`), booted from a working copy.

## Capture

The release `/.profile` starts `/usr/bin/ude` on `/dev/console`, so the image
boots straight into the UDE sign-in card. QEMU was started headless with the
monitor socket:

```sh
qemu-system-i386 -M pc -m 64 -rtc base=utc \
  -drive file=reunix-v10-0.2.1-x86.img,format=raw,media=disk \
  -nic none -vga std -display none \
  -serial file:serial.log \
  -monitor unix:reunix-v10-mon.sock,server,nowait
```

Through the monitor socket `sendkey` / `mouse_move` / `mouse_button`:

1. Signed in on the UDE sign-in card: typed `root`, Tab, `root`, Return.
2. Ran `cal 12 2026` in the Terminal window (real V10 `cal`).
3. Opened Files from the Applications menu and navigated `/` → `/usr` → `bin`
   so it lists `/usr/bin` (`buildall`, `compress`, `zcat`, `cdcat`, `ude`,
   `uname`, ...).
4. Launched System Monitor from the Applications menu and tiled the three
   windows (Terminal top, System Monitor bottom-left, Files right) so each is
   fully visible.
5. Captured the framebuffer with QEMU monitor `screendump` (1280×720
   framebuffer) and converted PPM to PNG with ImageMagick:

```text
$ magick identify reunix-original-desktop.ppm
reunix-original-desktop.ppm PPM 1280x720 1280x720+0+0 8-bit sRGB 2.63673MiB
$ magick reunix-original-desktop.ppm reunix-original-desktop.png
$ magick identify reunix-original-desktop.png
reunix-original-desktop.png PNG 1280x720 1280x720+0+0 8-bit sRGB 96c 16945B
$ shasum -a 256 reunix-original-desktop.png
dd1e8a6ae3ca3bba8a67f3b32920647639e80dfa7db91d2f7f63e3a26c2b4cfa  reunix-original-desktop.png
```

## What the screenshot shows

- ReUnix's own native UDE desktop (plain C, not Xfce) in its Breeze-style dark
  theme over the wallpaper.
- Top panel: `ReUnix` Applications launcher, workspaces 1–4, active window
  title, notification/clipboard indicators, user `root` and clock.
- Desktop icons (Apps, Trash, Terminal, Settings, Files, UnWclear, Editor,
  Games, Paint, Snake).
- Terminal window: `root@ReUnix1# cal 12 2026` with the December 2026 calendar
  printed by the V10 `cal` command.
- System Monitor window: Overview tab with CPU, RAM, Disk, Network, CPU/RAM
  history graphs and Refresh button.
- Files window: `/usr/bin` listing with permissions/sizes (`buildall`,
  `compress`, `uncompress`, `zcat`, `cdcat`, `chroot`, `fatdir`, `fatget`,
  `fatput`, `ptdisk`, `ude`, `clear`, `uname`, `elfhello`, `mmaptest`).
- Right-side UDE widgets: clock card and System widget (memory use, windows,
  workspace), and the bottom dock with quick-launch icons, task buttons, clock.
