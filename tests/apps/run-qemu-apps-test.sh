#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Boot the ReUnix Original image headless and run the application integration
# guest script: userland utility behaviour, a C application built with the
# on-target toolchain, a multi-stage pipeline and the UDE app catalog.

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
LOG="${REUNIX_LOG:-$ROOT/build-x86/apps-test.log}"
QEMU_BIN="${QEMU:-qemu-system-i386}"
V7FS="$ROOT/build/v7fs_tool"
TIMEOUT="${REUNIX_APPS_QEMU_TIMEOUT:-90}"

if ! command -v "$QEMU_BIN" >/dev/null 2>&1; then
    echo "SKIP apps-qemu: qemu-system-i386 not found"
    exit 0
fi
if [ ! -f "$IMAGE" ]; then
    echo "FAIL apps-qemu: image not found: $IMAGE" >&2
    exit 1
fi
if [ ! -x "$V7FS" ]; then
    echo "FAIL apps-qemu: missing $V7FS (build the host tools first)" >&2
    exit 1
fi

WORK=$(mktemp -d)
cleanup() {
    if [ -n "${QPID:-}" ]; then
        kill "$QPID" 2>/dev/null || true
        wait "$QPID" 2>/dev/null || true
    fi
    rm -rf "$WORK"
}
trap cleanup EXIT INT TERM

cp "$IMAGE" "$WORK/test.img"
if ! "$V7FS" ls "$WORK/test.img" a /dev 2>/dev/null | grep -q ' sr0$'; then
    "$V7FS" mknod "$WORK/test.img" a /dev/sr0 020666 3 0
fi
"$V7FS" put "$WORK/test.img" a "$ROOT/tests/apps/guest-apps-test.sh" /apps-test.sh 0755
cat > "$WORK/profile" <<'EOF'
PATH=/usr/bin:/bin
export PATH
HOME=/
export HOME
/etc/mount /dev/hd0e /usr >/dev/null 2>&1
exec /bin/sh /apps-test.sh < /dev/sr0 > /dev/sr0 2>&1
EOF
"$V7FS" put "$WORK/test.img" a "$WORK/profile" /.profile 0755

"$QEMU_BIN" -M pc -m 1024 -rtc base=utc \
    -drive "file=$WORK/test.img",format=raw,media=disk \
    -nic none -vga std -display none -serial stdio -monitor none \
    > "$WORK/raw.log" 2>&1 &
QPID=$!

elapsed=0
while kill -0 "$QPID" 2>/dev/null; do
    if grep -q '=== APPS_GUEST_END ===' "$WORK/raw.log" 2>/dev/null; then
        sleep 1
        kill "$QPID" 2>/dev/null || true
        break
    fi
    if [ "$elapsed" -ge "$TIMEOUT" ]; then
        kill "$QPID" 2>/dev/null || true
        break
    fi
    sleep 1
    elapsed=$((elapsed + 1))
done
wait "$QPID" 2>/dev/null || true
QPID=""
tr -d '\000' < "$WORK/raw.log" > "$LOG"

if ! grep -Fq '=== APPS_GUEST_END ===' "$LOG"; then
    echo "FAIL apps-qemu: guest script did not finish" >&2
    tail -30 "$LOG" >&2
    exit 1
fi
if grep -q 'FAIL-apps-' "$LOG"; then
    echo "FAIL apps-qemu: guest checks failed:" >&2
    grep 'FAIL-apps-' "$LOG" >&2
    tail -30 "$LOG" >&2
    exit 1
fi
missing=""
for marker in PASS-apps-grep-ere-brace PASS-apps-grep-bre-brace \
    PASS-apps-grep-posix-class PASS-apps-grep-word PASS-apps-grep-empty-pattern \
    PASS-apps-printf-float PASS-apps-printf-precision PASS-apps-seq-no-decrement \
    PASS-apps-cc PASS-apps-run PASS-apps-make PASS-apps-pipeline \
    PASS-apps-ude-binary PASS-apps-catalog-terminal \
    PASS-apps-catalog-calculator PASS-apps-catalog-monitor; do
    if ! grep -Fq "$marker" "$LOG"; then
        missing="${missing}  - ${marker}
"
    fi
done
if [ -n "$missing" ]; then
    echo "FAIL apps-qemu: missing guest markers:" >&2
    printf '%s' "$missing" >&2
    tail -30 "$LOG" >&2
    exit 1
fi
echo "PASS apps-qemu: userland + application integration verified in the guest (log: $LOG)"
exit 0
