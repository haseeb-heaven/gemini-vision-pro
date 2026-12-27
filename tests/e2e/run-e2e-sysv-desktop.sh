#!/usr/bin/env bash
# ReUnix project code; not part of original AT&T Unix.
# Automated QEMU end-to-end validation of the ReUnix Desktop 1.0 Preview image
# (v0.1.2-sysv-desktop) on AT&T System V R4.2 (UnixWare 1.0, LEMU QEMU).
#
# Exit: 0 PASS, 1 FAIL, 2 BLOCKED (missing release image / LEMU QEMU).
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
IMAGE_DIR="${REUNIX_E2E_IMAGE_DIR:-$HOME/.capy/work/reun57/images}"
IMAGE="${REUNIX_E2E_SVR4_DESKTOP_IMAGE:-$IMAGE_DIR/reunix-sysv-desktop-1.0.img}"
EXPECTED_SHA="0cec4bdee1997d8efa5fd64b9defef70cb85a24f1eaf31de21aa69d5e6ce4518"
KIT="${REUNIX_UNIXWARE_KIT:-$HOME/.capy/work/sysv/unixware10/unixware10x86-lemu}"
case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) LEMU_DEFAULT="$KIT/bin/macos-arm64/qemu-system-i386" ;;
    Linux-x86_64) LEMU_DEFAULT="$KIT/bin/linux-x86_64/qemu-system-i386" ;;
    Linux-aarch64) LEMU_DEFAULT="$KIT/bin/linux-aarch64/qemu-system-i386" ;;
    *) LEMU_DEFAULT="$KIT/bin/macos-arm64/qemu-system-i386" ;;
esac
LEMU_QEMU="${REUNIX_E2E_LEMU_QEMU:-$LEMU_DEFAULT}"
WORK_ROOT="${REUNIX_E2E_WORKDIR:-$HOME/.capy/work/reun57/e2e}"
WORK="$WORK_ROOT/svr4-desktop"
EVIDENCE="${REUNIX_E2E_EVIDENCE:-$REPO/docs/evidence/e2e}"
TELNET_PORT="${REUNIX_E2E_SVR4_TELNET_PORT:-25871}"
CC_BIN="${CC:-cc}"

blocked() {
    echo "BLOCKED svr4-desktop: $1"
    exit 2
}

[[ -x "$LEMU_QEMU" ]] || blocked "missing LEMU QEMU at $LEMU_QEMU (set REUNIX_E2E_LEMU_QEMU)"
[[ -f "$IMAGE" ]] || blocked "missing release image $IMAGE (set REUNIX_E2E_SVR4_DESKTOP_IMAGE)"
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
BIN="$WORK/e2e_sysv_desktop"
"$CC_BIN" -O2 -std=c11 -Wall -Wextra -o "$BIN" \
    "$HERE/src/e2e_common.c" "$HERE/src/e2e_sysv_desktop.c" || blocked "compile failed"

OVERLAY="$WORK/overlay.qcow2"
rm -f "$OVERLAY"
if ! cp -c "$IMAGE" "$OVERLAY" 2>/dev/null; then
    cp "$IMAGE" "$OVERLAY" || blocked "cannot copy image"
fi
rm -f "$EVIDENCE/svr4-desktop-e2e.log" "$EVIDENCE/svr4-desktop.checks.tsv"
REUNIX_E2E_LEMU_QEMU="$LEMU_QEMU" "$BIN" "$OVERLAY" "$WORK" "$EVIDENCE" "$TELNET_PORT"
RC=$?
cp "$WORK/qemu.log" "$EVIDENCE/svr4-desktop-qemu.log" 2>/dev/null || true
rm -f "$OVERLAY"
if [[ "$RC" -eq 0 ]]; then
    echo "SVR4_DESKTOP_RESULT=PASS"
else
    echo "SVR4_DESKTOP_RESULT=FAIL"
fi
exit "$RC"
