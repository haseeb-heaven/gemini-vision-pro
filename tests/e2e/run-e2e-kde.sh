#!/usr/bin/env bash
# ReUnix project code; not part of original AT&T Unix.
# Automated QEMU end-to-end validation of the KDE 1.1.2 image
# (v0.1.0-kde112) on AT&T System V R4.2 (UnixWare 1.0, LEMU QEMU).
#
# Exit: 0 PASS, 1 FAIL, 2 BLOCKED (missing release image / LEMU QEMU).
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
IMAGE_DIR="${REUNIX_E2E_IMAGE_DIR:-$HOME/.capy/work/reun57/images}"
IMAGE="${REUNIX_E2E_KDE112_IMAGE:-$IMAGE_DIR/reunix-sysv-kde112.img}"
EXPECTED_SHA="135dd1289ff96a7d9dcadcbb4027e5f996e1ebf6010b22abade0b9545d2d4930"
KIT="${REUNIX_UNIXWARE_KIT:-$HOME/.capy/work/sysv/unixware10/unixware10x86-lemu}"
case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) LEMU_DEFAULT="$KIT/bin/macos-arm64/qemu-system-i386" ;;
    Linux-x86_64) LEMU_DEFAULT="$KIT/bin/linux-x86_64/qemu-system-i386" ;;
    Linux-aarch64) LEMU_DEFAULT="$KIT/bin/linux-aarch64/qemu-system-i386" ;;
    *) LEMU_DEFAULT="$KIT/bin/macos-arm64/qemu-system-i386" ;;
esac
LEMU_QEMU="${REUNIX_E2E_LEMU_QEMU:-$LEMU_DEFAULT}"
WORK_ROOT="${REUNIX_E2E_WORKDIR:-$HOME/.capy/work/reun57/e2e}"
WORK="$WORK_ROOT/kde112"
EVIDENCE="${REUNIX_E2E_EVIDENCE:-$REPO/docs/evidence/e2e}"
TELNET_PORT="${REUNIX_E2E_KDE_TELNET_PORT:-25872}"
CC_BIN="${CC:-cc}"

blocked() {
    echo "BLOCKED kde112: $1"
    exit 2
}

[[ -x "$LEMU_QEMU" ]] || blocked "missing LEMU QEMU at $LEMU_QEMU (set REUNIX_E2E_LEMU_QEMU)"
[[ -f "$IMAGE" ]] || blocked "missing release image $IMAGE (set REUNIX_E2E_KDE112_IMAGE)"
ACTUAL_SHA="$(shasum -a 256 "$IMAGE" | awk '{print $1}')"
if [[ "${REUNIX_E2E_REQUIRE_RELEASE_SHA:-1}" = "1" ]]; then
    [[ "$ACTUAL_SHA" = "$EXPECTED_SHA" ]] || blocked "image sha256 mismatch: $ACTUAL_SHA (expected $EXPECTED_SHA)"
else
    echo "local image: $IMAGE sha256 $ACTUAL_SHA (release SHA check skipped)"
fi
if nc -z 127.0.0.1 "$TELNET_PORT" >/dev/null 2>&1; then
    blocked "telnet port $TELNET_PORT already in use (not touching another VM)"
fi
command -v "$CC_BIN" >/dev/null 2>&1 || blocked "missing C compiler $CC_BIN"

mkdir -p "$WORK" "$EVIDENCE"
BIN="$WORK/e2e_kde"
"$CC_BIN" -O2 -std=c11 -Wall -Wextra -o "$BIN" \
    "$HERE/src/e2e_common.c" "$HERE/src/e2e_kde.c" || blocked "compile failed"

OVERLAY="$WORK/overlay.qcow2"
rm -f "$OVERLAY"
if ! cp -c "$IMAGE" "$OVERLAY" 2>/dev/null; then
    cp "$IMAGE" "$OVERLAY" || blocked "cannot copy image"
fi
rm -f "$EVIDENCE/kde-e2e.log" "$EVIDENCE/kde112.checks.tsv"
REUNIX_E2E_LEMU_QEMU="$LEMU_QEMU" "$BIN" "$OVERLAY" "$WORK" "$EVIDENCE" "$TELNET_PORT"
RC=$?
cp "$WORK/qemu.log" "$EVIDENCE/kde112-qemu.log" 2>/dev/null || true
rm -f "$OVERLAY"
if [[ "$RC" -eq 0 ]]; then
    echo "KDE112_RESULT=PASS"
else
    echo "KDE112_RESULT=FAIL"
fi
exit "$RC"
