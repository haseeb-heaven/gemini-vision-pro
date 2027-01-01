#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Normal-boot guest test (AT&T UnixWare 1.0 / SVR4.2, 32-bit x86): boot the
# ReUnix MATE image with no manual steps, confirm the autostart sequence
# completes and every session component is alive (dbus-daemon, mate-session,
# mate-settings-daemon, marco, mate-panel, caja), and capture a screendump of
# the real MATE panel.
set -eu

ROOT=$(unset CDPATH; cd -- "$(dirname -- "$0")/../.." && pwd)
WORK="${REUNIX_MATE_BOOT_WORK:-$ROOT/build-x86/svr4/guest-mate-normal-boot}"
IMAGE="${REUNIX_MATE_BOOT_IMAGE:-$WORK/reunix-sysv-mate-1.0.img}"
SHOT="${REUNIX_MATE_BOOT_SHOT:-$WORK/mate-normal-boot.png}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4793}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26719}"

mkdir -p "$WORK"
if [ ! -f "$IMAGE" ]; then
    echo "== building ReUnix MATE 1.0 image"
    REUNIX_MATE_IMAGE_OUT="$(dirname "$IMAGE")" \
    REUNIX_MATE_MON_PORT=4794 REUNIX_MATE_TELNET_PORT=26729 \
        sh "$ROOT/tools/sysv/mate/build-mate-image.sh" --no-iso >&2 || {
        echo "FAIL image build failed" >&2
        exit 1
    }
fi

python3 "$ROOT/tests/sysv/mate-normal-boot-probe.py" \
    --image "$IMAGE" --work "$WORK" --shot "$SHOT" \
    --mon-port "$MON_PORT" --telnet-port "$TELNET_PORT"
