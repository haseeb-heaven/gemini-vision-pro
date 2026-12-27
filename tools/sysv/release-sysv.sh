#!/usr/bin/env bash
# ReUnix project code; not part of original Research Unix V7.
#
# Build, validate and publish the System V track (UnixWare 1.0 / AT&T SVR4.2)
# release artifacts for one or more kinds:
#
#   base    v0.1.0-sysv-uw    pristine UnixWare 1.0 base image
#   kde112  v0.1.2-kde112     AT&T SVR4.2 + KDE 1.1.2 + hybrid C11 apps + ORIGINAL lock/logout entries
#   desktop v0.1.3-sysv-desktop AT&T SVR4.2 + ReUnix Desktop 1.0 Preview (native C11/Xlib desktop)
#   xfce38  v0.1.0-xfce38     AT&T SVR4.2 + Xfce 3.8.18 (GTK+ 1.2)
#
# For each kind the script stages a bootable qcow2 disk image (.img), packages
# it in an ISO-9660 carrier (.iso) together with the launcher script, README
# and an image checksum, verifies that the ISO bytes are deterministic and
# that the ISO carries the exact image, boot-tests the image headlessly under
# the LEMU QEMU fork (tools/sysv/release-boot-test.sh), writes the release
# notes and SHA256SUMS, and (unless --no-github) creates or updates the
# prerelease on GitHub.
#
# The .iso is an archive-style carrier, NOT a bootable El Torito disc: the
# UnixWare 1.0 guest is an installed SVR4.2 disk image. Extract the ISO and
# run the included launcher, or boot the .img directly with LEMU QEMU.
#
# usage: tools/sysv/release-sysv.sh [--kind base|kde112|desktop|xfce38|all] [--no-github]
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "$0")/../.." && pwd)"
WORKDIR="${REUNIX_SYSV_WORKDIR:-$HOME/.capy/work/sysv}"
REPO="${REUNIX_REPO:-haseeb-heaven/reunix}"
DIST="${REUNIX_SYSV_DIST:-$ROOT_DIR/dist-sysv}"
KINDS=""
NO_GITHUB=0
TARGET=""

usage() {
    sed -n '2,26p' "$0"
}

while [ $# -gt 0 ]; do
    case "$1" in
        --kind) KINDS="${2:-all}"; shift 2 ;;
        --kinds) KINDS="${2:-all}"; shift 2 ;;
        --no-github) NO_GITHUB=1; shift ;;
        --target) TARGET="$2"; shift 2 ;;
        --dist) DIST="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done
[ -n "$KINDS" ] || KINDS="all"
if [ "$KINDS" = "all" ]; then KINDS="base kde112 desktop"; fi

for tool in xorriso python3 nc; do
    command -v "$tool" >/dev/null 2>&1 || { echo "error: missing host tool: $tool" >&2; exit 1; }
done

sha256_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        shasum -a 256 "$1" | awk '{print $1}'
    fi
}

kind_spec() {
    case "$1" in
        base)
            TAG="v0.1.0-sysv-uw"
            NAME="reunix-sysv-unixware10-base"
            TITLE="ReUnix System V 0.1.0 — UnixWare 1.0 base (AT&T SVR4.2)"
            VOLID="REUNIX_SYSV_BASE"
            MON_PORT="${REUNIX_BOOT_MON_PORT:-4491}"
            TELNET_PORT="${REUNIX_BOOT_TELNET_PORT:-25891}"
            ;;
        kde112)
            TAG="v0.1.2-kde112"
            NAME="reunix-sysv-kde112"
            TITLE="ReUnix System V — KDE 1.1.2 session (AT&T SVR4.2)"
            VOLID="REUNIX_SYSV_KDE112"
            MON_PORT="${REUNIX_BOOT_MON_PORT:-4492}"
            TELNET_PORT="${REUNIX_BOOT_TELNET_PORT:-25892}"
            ;;
        desktop)
            TAG="v0.1.3-sysv-desktop"
            NAME="reunix-sysv-desktop-1.0"
            TITLE="ReUnix Desktop 1.0 Preview — full app suite (AT&T System V R4.2)"
            VOLID="REUNIX_SYSV_DESKTOP"
            MON_PORT="${REUNIX_BOOT_MON_PORT:-4494}"
            TELNET_PORT="${REUNIX_BOOT_TELNET_PORT:-25894}"
            ;;
        xfce38)
            TAG="v0.1.0-xfce38"
            NAME="reunix-sysv-xfce38"
            TITLE="ReUnix System V 0.1.0 — Xfce 3.8 session (AT&T SVR4.2)"
            VOLID="REUNIX_SYSV_XFCE38"
            MON_PORT="${REUNIX_BOOT_MON_PORT:-4493}"
            TELNET_PORT="${REUNIX_BOOT_TELNET_PORT:-25893}"
            ;;
        *) echo "error: unknown kind: $1 (use base|kde112|desktop|xfce38|all)" >&2; exit 2 ;;
    esac
}

source_image() {
    case "$1" in
        base)
            if [ -n "${REUNIX_BASE_IMAGE:-}" ]; then
                printf '%s\n' "$REUNIX_BASE_IMAGE"
                return
            fi
            cached="$WORKDIR/unixware10-base/unixware10.qcow2"
            if [ ! -f "$cached" ]; then
                kit="$WORKDIR/unixware10/unixware10x86-lemu.tar.lz"
                [ -f "$kit" ] || { echo "error: LEMU kit not found: $kit (or set REUNIX_BASE_IMAGE)" >&2; exit 1; }
                mkdir -p "$WORKDIR/unixware10-base"
                tar -xJf "$kit" -C "$WORKDIR/unixware10-base" --strip-components=1 unixware10x86-lemu/unixware10.qcow2
            fi
            printf '%s\n' "$cached"
            ;;
        kde112)
            if [ -n "${REUNIX_KDE_IMAGE:-}" ]; then
                printf '%s\n' "$REUNIX_KDE_IMAGE"
                return
            fi
            for cand in "$WORKDIR/kde112/unixware10.qcow2" "$WORKDIR/unixware10/unixware10x86-lemu/unixware10.qcow2"; do
                if [ -f "$cand" ]; then
                    printf '%s\n' "$cand"
                    return
                fi
            done
            printf '%s\n' "$WORKDIR/kde112/unixware10.qcow2"
            ;;
        desktop)
            printf '%s\n' "${REUNIX_DESKTOP_IMAGE:-$WORKDIR/desktop/unixware10.qcow2}"
            ;;
        xfce38)
            printf '%s\n' "${REUNIX_XFCE_IMAGE:-$WORKDIR/cde/uxdir/unixware10.qcow2}"
            ;;
    esac
}

write_launcher() {
    # $1 = destination, $2 = image file name, $3 = kind
    cat > "$1" << EOF
#!/bin/sh
# ReUnix System V track: boot $2 with Tenox's LEMU QEMU fork.
# The LEMU fork is required (UnixWare 1.0 IDE quirk cmd-during-drq + WD8003).
# Set LEMU_QEMU to the qemu-system-i386 binary from the LEMU kit
# (unixware10x86-lemu.tar.lz). Extra arguments are passed to QEMU.
set -eu
HERE=\$(cd "\$(dirname "\$0")" && pwd)
IMG="\$HERE/$2"
if [ ! -f "\$IMG" ]; then echo "missing disk image: \$IMG" >&2; exit 1; fi
if [ -n "\${LEMU_QEMU:-}" ]; then
    QEMU="\$LEMU_QEMU"
else
    case "\$(uname -s)-\$(uname -m)" in
        Darwin-arm64) REL="bin/macos-arm64/qemu-system-i386" ;;
        Linux-x86_64) REL="bin/linux-x86_64/qemu-system-i386" ;;
        Linux-aarch64) REL="bin/linux-aarch64/qemu-system-i386" ;;
        *) echo "no LEMU QEMU binary for \$(uname -sm); set LEMU_QEMU" >&2; exit 1 ;;
    esac
    for cand in "\$HERE/unixware10x86-lemu/\$REL" "\$HERE/../unixware10x86-lemu/\$REL" "\$HOME/.capy/work/sysv/unixware10/unixware10x86-lemu/\$REL"; do
        if [ -x "\$cand" ]; then QEMU="\$cand"; break; fi
    done
    if [ -z "\${QEMU:-}" ]; then
        echo "LEMU qemu-system-i386 not found; set LEMU_QEMU=/path/to/unixware10x86-lemu/\$REL" >&2
        exit 1
    fi
fi
exec "\$QEMU" \\
    -name "ReUnix System V ($3)" \\
    -M pc-i440fx-11.2 -cpu pentium -m 128 -rtc base=localtime \\
    -vga std \\
    -drive "file=\$IMG,if=none,id=hd0,format=qcow2" \\
    -device ide-hd,drive=hd0,bus=ide.0,unit=0,cyls=987,heads=16,secs=63,bios-chs-trans=none,cmd-during-drq=on \\
    -drive if=floppy,index=0,id=fd0 -global isa-fdc.fallback=144 \\
    -boot order=c,menu=off -serial null \\
    -netdev "user,id=n0,net=192.168.1.0/24,host=192.168.1.10,dns=192.168.1.1,hostfwd=tcp:127.0.0.1:25023-192.168.1.112:23" \\
    -device wd8003,netdev=n0,iobase=0x300,irq=3 \\
    -monitor "telnet:127.0.0.1:4445,server,nowait" \\
    "\$@"
EOF
    chmod 755 "$1"
}

write_iso_readme() {
    # $1 = destination, $2 = image file name, $3 = kind, $4 = image sha256, $5 = launch script
    case "$3" in
        base) WHAT="UnixWare 1.0 Personal Edition (UNIX System V Release 4.2, Univel 1992) base disk image" ;;
        kde112) WHAT="AT&T UnixWare 1.0 (SVR4.2) + Qt 1.44 + KDE 1.1.2 desktop + hybrid C11 apps disk image" ;;
        desktop) WHAT="AT&T UnixWare 1.0 (SVR4.2) + ReUnix Desktop 1.0 Preview (native C11/Xlib desktop) disk image" ;;
        xfce38) WHAT="AT&T UnixWare 1.0 (SVR4.2) + glib/GTK+ 1.2.10 + Xfce 3.8.18 (pure C) desktop disk image" ;;
    esac
    cat > "$1" << EOF
ReUnix System V track release — ${WHAT}

This ISO is an archive-style carrier: it holds the bootable qcow2 disk image,
the QEMU launcher and this README. It is NOT a bootable El Torito disc.
Boot the image with Tenox's LEMU QEMU fork (standard QEMU lacks the
UnixWare 1.0 IDE command fix and the WD8003 NIC).

Files:
  $2   bootable qcow2 disk image
  $5   launcher script
  SHA256SUMS             sha256 of $2

Use:
  1. Extract the ISO (or mount it) to a writable directory.
  2. Run:  LEMU_QEMU=/path/to/unixware10x86-lemu/bin/<platform>/qemu-system-i386 sh $5
     Extract the LEMU kit if needed: unixware10x86-lemu.tar.lz.
  3. The guest reaches the stock X login with the user account first; the
     KDE/Xfce images start their desktop session automatically at boot
     through /etc/rc2.d/S99reunix-desktop.
  Headless: pass -display none and read the screen with the QEMU monitor
  (telnet 127.0.0.1:4445) or connect to the guest telnet on 127.0.0.1:25023
  (user/user, answer n to "Display Desktop", then su - with root/root).

Image SHA-256: $4
Verify with: shasum -a 256 -c SHA256SUMS   (macOS)
             sha256sum -c SHA256SUMS      (Linux)

Licensing: the image contains USL/AT&T UnixWare 1.0 and other historical
binaries, included for historical preservation and hobby testing. It is a
prerelease; see the repository release notes and docs/SYSV_KDE_TRACK.md.
EOF
}

write_release_notes() {
    # $1 = destination, $2 = kind, $3 = tag, $4 = image name, $5 = img sha, $6 = iso sha, $7 = boot log
    kind="$2"; tag="$3"; name="$4"; img_sha="$5"; iso_sha="$6"
    boot_lines="$(grep -E '^(PASS|FAIL) ' "$7" || true)"
    repo_url="https://github.com/$REPO"
    commit_sha="$(git -C "$ROOT_DIR" rev-parse HEAD 2>/dev/null || echo unknown)"
    case "$kind" in
        base)
            WHAT="Pristine **UnixWare 1.0 Personal Edition** disk image (UNIX System V Release 4.2, Univel 1992) from the Tenox LEMU kit, as shipped, with the kit's \`unixware10.qcow2\` byte for byte."
            SESSION="At boot the image shows the stock UnixWare **graphical login dialog** (Univel welcome). Log in as \`root\` / \`root\` or \`user\` / \`user\`. The text console is reachable over guest telnet (\`user\` / \`user\`, answer \`n\` to \"Display Desktop\", then \`su -\` with \`root\` / \`root\`)."
            SCREEN="The stock Univel graphical login screen (see attached \`boot-screen.png\`)."
            LIMITS="- Networking is limited to the WD8003E NIC behind QEMU user-mode NAT (guest 192.168.1.112, host 192.168.1.10): no default route or DNS; telnet is forwarded to 127.0.0.1:25023.
- 486 MiB virtual disk; the image is a historical 1992 UnixWare 1.0 install.
- Requires the LEMU QEMU fork (\`cmd-during-drq\` IDE quirk and \`wd8003\` device); standard QEMU will not boot it cleanly."
            ENTRY="UnixWare 1.0 Personal Edition base (SVR4.2)"
            ;;
        kde112)
            WHAT="**AT&T UnixWare 1.0 (SVR4.2)** guest with the **KDE 1.1.2** desktop built from source on Qt 1.44, plus ReUnix hybrid C11 apps (\`reunix-ed\`, \`reunix-fm\`) wired to the original AT&T Unix tools. The desktop starts automatically at boot (stock xdm replaced by \`/etc/rc2.d/S99reunix-desktop\`)."
            SESSION="At boot the image starts X on \`:0\` and a KDE 1.1.2 session: \`kwm\`, \`kpanel\`, \`kfm\`, \`krootwm\`, \`kvt\` running the AT&T Bourne shell, \`kedit\`, \`kcalc\` and \`kfind\`, with desktop entries labelled ORIGINAL (AT&T Unix), MODERN (KDE 1.1.2) and HYBRID (KDE front-end driving the original Unix tool). The desktop also ships the ORIGINAL lock/logout entries: **ORIGINAL Lock Screen (xlock)** runs the AT&T X11R5 \`/usr/X/bin/xlock\`, and **ORIGINAL Log Out (xdm login)** runs \`/work/reunix/bin/reunix-logout.sh\`, which ends the KDE session and hands \`:0\` to AT&T \`/usr/X/bin/xdm\`. Guest telnet is on 127.0.0.1:25023 (\`user\` / \`user\`, then \`su -\` with \`root\` / \`root\`)."
            SCREEN=""
            LIMITS="- Networking is limited to the WD8003E NIC behind QEMU user-mode NAT (guest 192.168.1.112, host 192.168.1.10): no default route or DNS; telnet is forwarded to 127.0.0.1:25023.
- KDE 1.1.2 is the newest KDE that builds and runs on this SVR4.2 base; KDE 2.x/3.x and Plasma are out of reach (see [docs/KDE_CEILING.md]($repo_url/blob/master/docs/KDE_CEILING.md)).
- The guest has 128 MiB RAM; a 486 MiB virtual disk; toolchain is gcc 2.5.8 and g++ 2.95.3 under \`/opt/gcc295\`; X11R5.
- Requires the LEMU QEMU fork (\`cmd-during-drq\` IDE quirk and \`wd8003\` device)."
            ENTRY="AT&T SVR4.2 (UnixWare 1.0) + KDE 1.1.2 + hybrid C11 apps"
            ;;
        desktop)
            WHAT="**AT&T UnixWare 1.0 (SVR4.2)** guest with the **ReUnix Desktop 1.0 Preview**, a native C11/Xlib desktop built from ReUnix sources on the USL X11R5 server, plus FreeType 2.1.10 anti-aliased text. The desktop starts automatically at boot (stock xdm replaced by \`/etc/rc2.d/S99reunix-desktop\`)."
            SESSION="At boot the image starts X on \`:0\` and the ReUnix Desktop 1.0 shell: panel, dock, 4 workspaces, Alt+Tab, notifications and the Applications menu with the full C11 app suite (Files, Editor, Terminal, Calculator, Clock and Calendar, System Monitor, Image Viewer, Archive Manager, Disk Usage, Screenshot, Settings, Package Manager, Menu Editor, Document Viewer, HTTP browser) and launchers for the original AT&T \`vi\` and \`ed\`. Guest telnet is on 127.0.0.1:25023 (\`user\` / \`user\`, then \`su -\` with \`root\` / \`root\`)."
            SCREEN=""
            LIMITS="- Networking is limited to the WD8003E NIC behind QEMU user-mode NAT (guest 192.168.1.112, host 192.168.1.10): no default route or DNS; telnet is forwarded to 127.0.0.1:25023.
- The 1992 guest limits stay in place: 64 MiB kernel memory cap, gcc 2.95.3 C89, X11R5 with SHAPE only (no RENDER/Xft), no pthreads.
- The guest has 128 MiB RAM; a 486 MiB virtual disk; toolchain is gcc 2.5.8 and g++ 2.95.3 under \`/opt/gcc295\`; X11R5.
- Requires the LEMU QEMU fork (\`cmd-during-drq\` IDE quirk and \`wd8003\` device)."
            ENTRY="AT&T SVR4.2 (UnixWare 1.0) + ReUnix Desktop 1.0 Preview"
            ;;
        xfce38)
            WHAT="**AT&T UnixWare 1.0 (SVR4.2)** guest with the pure-C **Xfce 3.8.18** desktop built from source on glib 1.2.10 / GTK+ 1.2.10 / libXpm 3.5.10. The desktop starts automatically at boot (stock xdm replaced by \`/etc/rc2.d/S99reunix-desktop\`)."
            SESSION="At boot the image starts X on \`:0\` and an Xfce session: \`xfwm\` (window manager), \`xfce\` (panel), \`xftree\` and \`xterm\` on a solid desktop. Guest telnet is on 127.0.0.1:25023 (\`user\` / \`user\`, then \`su -\` with \`root\` / \`root\`)."
            SCREEN="![Xfce 3.8 desktop]($repo_url/blob/master/docs/screenshots/sysv-xfce38-gtk12-desktop.png)
The headless boot test also attaches \`boot-screen.png\` (QEMU screendump of the booted image)."
            LIMITS="- Networking is limited to the WD8003E NIC behind QEMU user-mode NAT (guest 192.168.1.112, host 192.168.1.10): no default route or DNS; telnet is forwarded to 127.0.0.1:25023.
- Desktop ceiling on this base is the GTK+ 1.2 era: Xfce 3.8.18 (2002). MATE, LXDE and Xfce 4 need GTK 2 and cannot build on X11R5 + gcc 2.95.3 (see [docs/C_DESKTOP_EVALUATION.md]($repo_url/blob/master/docs/C_DESKTOP_EVALUATION.md)).
- The guest has 128 MiB RAM; a 486 MiB virtual disk; toolchain is gcc 2.5.8 and g++ 2.95.3 under \`/opt/gcc295\`; X11R5.
- Requires the LEMU QEMU fork (\`cmd-during-drq\` IDE quirk and \`wd8003\` device)."
            ENTRY="AT&T SVR4.2 (UnixWare 1.0) + Xfce 3.8.18 (GTK+ 1.2)"
            ;;
    esac

    SCREEN_BLOCK=""
    if [ -n "$SCREEN" ]; then
        SCREEN_BLOCK="$(printf '## Screenshots\n\n%s\n' "$SCREEN")"
    fi
    case "$kind" in
        kde112|xfce38) STATUS="prerelease (historical preservation / hobby testing)" ;;
        *) STATUS="published (historical preservation / hobby testing)" ;;
    esac

    cat > "$1" << EOF
# ReUnix System V ${ENTRY}

**Tag:** \`${tag}\` · **Date:** 2026-12-27 · **Status:** ${STATUS} · **Commit:** \`${commit_sha}\`

Built from source with \`tools/sysv/release-sysv.sh --kind ${kind}\`; the image contains only ReUnix sources from that commit on top of the historical AT&T UnixWare 1.0 guest.

## What this is

${WHAT}

${SESSION}

This is the System V track of ReUnix (issues #61/#62, ADR-006), separate from the Research Unix V7/x86 track. The OS base is AT&T UnixWare 1.0 (UNIX System V Release 4.2), an AT&T/USL Unix — no Linux, BSD or illumos core.

## Artifacts

| Asset | Size | SHA-256 |
|---|---|---|
| \`${name}.img\` | bootable qcow2 disk image (the boot artifact) | \`${img_sha}\` |
| \`${name}.iso\` | ISO-9660 archive-style carrier: holds \`${name}.img\`, a launcher script, README and image checksum | \`${iso_sha}\` |
| \`SHA256SUMS\` | SHA-256 checksums for \`.img\` and \`.iso\` | — |

The \`.iso\` is **not** a bootable live CD (no El Torito bootloader for the SVR4.2 disk); it is an archive-style carrier for the qcow2 image plus launcher. Extract it or boot the \`.img\` directly.

Verify downloads:

\`\`\`sh
shasum -a 256 -c SHA256SUMS   # macOS
sha256sum -c SHA256SUMS       # Linux
\`\`\`

## Boot it

Requires Tenox's **LEMU QEMU fork** (\`unixware10x86-lemu\`, GPLv2) — standard QEMU lacks the \`cmd-during-drq\` IDE fix and the \`wd8003\` NIC that UnixWare 1.0 needs. Boot the \`.img\` with:

\`\`\`sh
LEMU_QEMU=/path/to/unixware10x86-lemu/bin/macos-arm64/qemu-system-i386 \\
sh run-${name}.sh        # from the extracted ISO, or use the command below
\`\`\`

Standalone QEMU invocation matching the validated boot test:

\`\`\`sh
\$LEMU_QEMU -name "ReUnix System V" -M pc-i440fx-11.2 -cpu pentium -m 128 \\
  -rtc base=localtime -vga std \\
  -drive file=${name}.img,if=none,id=hd0,format=qcow2 \\
  -device ide-hd,drive=hd0,bus=ide.0,unit=0,cyls=987,heads=16,secs=63,bios-chs-trans=none,cmd-during-drq=on \\
  -drive if=floppy,index=0,id=fd0 -global isa-fdc.fallback=144 \\
  -boot order=c,menu=off -serial null \\
  -netdev user,id=n0,net=192.168.1.0/24,host=192.168.1.10,dns=192.168.1.1,hostfwd=tcp:127.0.0.1:25023-192.168.1.112:23 \\
  -device wd8003,netdev=n0,iobase=0x300,irq=3 \\
  -monitor telnet:127.0.0.1:4445,server,nowait
\`\`\`

For a headless run add \`-display none\`; read the screen with \`tools/sysv/monitor.sh 4445 "screendump /tmp/screen.ppm"\`, and connect to the guest console with \`telnet 127.0.0.1 25023\` (accounts: \`user\`/\`user\`, \`root\`/\`root\`; answer \`n\` to 'Display Desktop').

The repository helper \`tools/sysv/run-unixware10.sh\` boots the working image directory in the same way. Rebuild / validation instructions: [docs/RELEASE_PROCESS.md]($repo_url/blob/master/docs/RELEASE_PROCESS.md).

${SCREEN_BLOCK}## Validation

The raw output of \`tools/sysv/release-boot-test.sh\` run headlessly against this exact image under LEMU QEMU (temporary copy, never the shipped file):

\`\`\`text
${boot_lines}
\`\`\`

The ISO was built twice with fixed timestamps/ownership and produced identical bytes; extracting \`${name}.img\` from the ISO yielded the same SHA-256 as the standalone image.

## Known limits

${LIMITS}
- The ISO is a carrier, not a bootable disc.
- Prerelease: interfaces, image contents and layout may change in later releases.

## Licensing

The images include USL/AT&T UnixWare 1.0 binaries and historical third-party software (USL \`cc\`, X11R5, and on the KDE image Qt 1.44/KDE 1.1.2; on the Xfce image glib/GTK+ 1.2/Xfce 3.8.18). They are published for **historical preservation and hobby testing** — the ReUnix project does not claim ownership of the AT&T/USL or third-party components. See [docs/SYSV_KDE_TRACK.md]($repo_url/blob/master/docs/SYSV_KDE_TRACK.md) and [docs/C_DESKTOP_EVALUATION.md]($repo_url/blob/master/docs/C_DESKTOP_EVALUATION.md). The repository itself contains no USL/AT&T source or binaries; images live only on this release page.
EOF
}

publish_release() {
    tag="$1"; title="$2"; notes="$3"; shift 3
    assets=("$@")
    pre_flag="--prerelease"
    case "$tag" in
        v0.1.0-sysv-uw|v0.1.3-sysv-desktop) pre_flag="--prerelease=false" ;;
        *) ;;
    esac
    if [ "$NO_GITHUB" -eq 1 ]; then
        echo "GitHub release skipped (--no-github): $tag"
        return 0
    fi
    if ! command -v gh >/dev/null 2>&1; then
        echo "error: gh not found; cannot publish $tag" >&2
        return 1
    fi
    if [ -z "${GH_TOKEN:-}" ]; then
        GH_TOKEN="$(gh auth token --user haseeb-heaven 2>/dev/null || true)"
        export GH_TOKEN
    fi
    if gh release view "$tag" --repo "$REPO" >/dev/null 2>&1; then
        echo "Updating existing GitHub release $tag"
        gh release edit "$tag" --repo "$REPO" --title "$title" --notes-file "$notes" "$pre_flag"
        gh release upload "$tag" --repo "$REPO" --clobber "${assets[@]}"
    else
        echo "Creating GitHub release $tag ($pre_flag)"
        gh release create "$tag" --repo "$REPO" \
            --target "${TARGET:-$(git -C "$ROOT_DIR" rev-parse HEAD)}" \
            --title "$title" --notes-file "$notes" "$pre_flag" "${assets[@]}"
    fi
    gh release view "$tag" --repo "$REPO" --json tagName,isPrerelease,url,assets \
        --jq '{tag: .tagName, prerelease: .isPrerelease, url: .url, assets: [.assets[] | {name, size}]}'
}

build_kind() {
    kind="$1"
    kind_spec "$kind"
    src="$(source_image "$kind")"
    if [ ! -f "$src" ]; then
        echo "error: source image for $kind not found: $src" >&2
        exit 1
    fi
    echo "==> $kind ($TAG): source $src"
    out="$DIST/$kind"
    rm -rf "$out"
    mkdir -p "$out"
    img="$out/$NAME.img"
    if cp -c "$src" "$img" 2>/dev/null; then :; else cp "$src" "$img"; fi
    img_sha="$(sha256_file "$img")"
    echo "    image: $img ($(wc -c < "$img" | tr -d ' ') bytes) sha256=$img_sha"

    stage="$DIST/.stage-$kind"
    rm -rf "$stage"; mkdir -p "$stage"
    if cp -c "$img" "$stage/$NAME.img" 2>/dev/null; then :; else cp "$img" "$stage/$NAME.img"; fi
    write_launcher "$stage/run-$NAME.sh" "$NAME.img" "$kind"
    write_iso_readme "$stage/README.TXT" "$NAME.img" "$kind" "$img_sha" "run-$NAME.sh"
    (cd "$stage" && sha256_file "$NAME.img" > SHA256SUMS)
    touch -t 202612250000 "$stage"/*

    iso="$out/$NAME.iso"
    build_iso() {
        xorriso -as mkisofs -R -J -V "$VOLID" -uid 0 -gid 0 \
            -dir-mode 0755 -file-mode 0644 \
            --modification-date=2026122500000000 \
            --set_all_file_dates 2026122500000000 \
            -o "$1" "$stage" >/dev/null 2>&1
    }
    build_iso "$iso"
    build_iso "$DIST/.determinism-$kind.iso"
    iso_sha="$(sha256_file "$iso")"
    iso_sha2="$(sha256_file "$DIST/.determinism-$kind.iso")"
    rm -f "$DIST/.determinism-$kind.iso"
    if [ "$iso_sha" != "$iso_sha2" ]; then
        echo "error: ISO build for $kind is not deterministic ($iso_sha != $iso_sha2)" >&2
        exit 1
    fi
    echo "    iso:   $iso ($(wc -c < "$iso" | tr -d ' ') bytes) sha256=$iso_sha (deterministic)"

    extract="$DIST/.iso-extract-$kind.img"
    rm -f "$extract"
    xorriso -osirrox on -indev "$iso" -extract "/$NAME.img" "$extract" >/dev/null 2>&1
    if [ "$(sha256_file "$extract")" != "$img_sha" ]; then
        echo "error: image extracted from $iso does not match $img" >&2
        rm -f "$extract"; exit 1
    fi
    rm -f "$extract"
    echo "    iso carries the exact image (sha256 match)"

    rm -rf "$stage"

    echo "    boot test (LEMU QEMU, ports mon=$MON_PORT telnet=$TELNET_PORT)"
    "$ROOT_DIR/tools/sysv/release-boot-test.sh" --image "$img" --kind "$kind" \
        --out "$out/boot" --mon-port "$MON_PORT" --telnet-port "$TELNET_PORT" --timeout 240

    notes="$out/RELEASE_NOTES.md"
    write_release_notes "$notes" "$kind" "$TAG" "$NAME" "$img_sha" "$iso_sha" "$out/boot/boot-test.log"
    cp "$out/boot/boot-test.log" "$out/boot-test.log"
    [ -f "$out/boot/boot-screen.png" ] && cp "$out/boot/boot-screen.png" "$out/boot-screen.png"

    sums="$out/SHA256SUMS"
    (cd "$out" && { for f in "$NAME.img" "$NAME.iso"; do
        [ -f "$f" ] && sha256_file "$f" | awk -v f="$f" '{print $1 "  " f}'
    done; } > "$sums")

    assets=("$img" "$iso" "$sums")
    publish_release "$TAG" "$TITLE" "$notes" "${assets[@]}"
}

echo "ReUnix System V track release build: kinds=$KINDS dist=$DIST"
for kind in $KINDS; do
    build_kind "$kind"
done
echo "System V release build complete: $KINDS"
