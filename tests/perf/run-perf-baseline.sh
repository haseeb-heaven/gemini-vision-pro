#!/bin/sh
# ReUnix project code; not part of original AT&T / Bell Labs Unix.
# Reproduce the ReUnix performance and reliability baselines in QEMU.
# The driver boots a copy of the ReUnix Original image, timestamps every
# serial line, logs in to the UDE desktop, and writes raw logs + metrics.json.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
VERSION_STR=$(tr -d '[:space:]' < "$ROOT/VERSION")
VERSION_NUM=$(printf '%s' "$VERSION_STR" | sed -n '1s/-[^-]*$//p')
ARTIFACT_ID="$VERSION_NUM"
case "$VERSION_STR" in
    *-v[0-9]*) ARTIFACT_ID="${VERSION_STR##*-}-${VERSION_NUM}" ;;
    *) ;;
esac
IMAGE="${REUNIX_IMAGE:-$ROOT/build-x86/reunix-${ARTIFACT_ID}-x86.img}"
OUT="${REUNIX_PERF_OUT:-$ROOT/docs/evidence/perf}"
WORK="${REUNIX_PERF_WORK:-$HOME/.capy/work/reunix-perf-work}"
MEM="${REUNIX_PERF_MEM:-32M}"
BOOT_RUNS="${REUNIX_PERF_BOOT_RUNS:-3}"
SOAK_SECONDS="${REUNIX_PERF_SOAK_SECONDS:-300}"
MATERIALS="${REUNIX_MATERIALS:-$ROOT/reunix-materials}"

if ! command -v qemu-system-i386 >/dev/null 2>&1; then
    echo "FAIL perf-baseline: qemu-system-i386 not found" >&2
    exit 2
fi
if ! command -v python3 >/dev/null 2>&1; then
    echo "FAIL perf-baseline: python3 is required for the QMP/serial driver" >&2
    exit 2
fi
if [ ! -f "$IMAGE" ]; then
    if [ -f "$MATERIALS/extracted/v7x86-vm/v7x86-0.8a-vm/hd0.img" ]; then
        REUNIX_MATERIALS="$MATERIALS" "$ROOT/tools/build-reunix-image.sh"
    else
        echo "FAIL perf-baseline: image not found: $IMAGE" >&2
        exit 1
    fi
fi

mkdir -p "$OUT" "$WORK"
exec python3 "$ROOT/tests/perf/perf_driver.py" \
    --image "$IMAGE" --out "$OUT" --work "$WORK" --mem "$MEM" \
    --boot-runs "$BOOT_RUNS" --soak-seconds "$SOAK_SECONDS"
