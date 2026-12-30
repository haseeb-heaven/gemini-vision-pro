#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Boot the ReUnix Original image headless and exercise the Research Unix V10
# userland commands over the serial shell.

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
LOG="${REUNIX_LOG:-$ROOT/build-x86/v10-userland-test.log}"
QEMU_BIN="${QEMU:-qemu-system-i386}"
V7FS="$ROOT/build/v7fs_tool"

if ! command -v "$QEMU_BIN" >/dev/null 2>&1; then
    echo "SKIP v10-userland: qemu-system-i386 not found"
    exit 0
fi
if [ ! -f "$IMAGE" ]; then
    echo "FAIL v10-userland: image not found: $IMAGE" >&2
    exit 1
fi

WORK=$(mktemp -d)
QPID=""
cleanup() {
    if [ -n "$QPID" ]; then
        kill "$QPID" 2>/dev/null || true
        wait "$QPID" 2>/dev/null || true
    fi
    exec 3>&- 2>/dev/null || true
    rm -rf "$WORK"
}
trap cleanup EXIT INT TERM

cp "$IMAGE" "$WORK/boot.img"
if ! "$V7FS" ls "$WORK/boot.img" a /dev 2>/dev/null | grep -q ' sr0$'; then
    "$V7FS" mknod "$WORK/boot.img" a /dev/sr0 020666 3 0
fi
cat > "$WORK/profile" <<'EOF'
PATH=/usr/bin:/bin
export PATH
/etc/mount /dev/hd0e /usr >/dev/null 2>&1
exec /bin/sh < /dev/sr0 > /dev/sr0 2>&1
EOF
"$V7FS" put "$WORK/boot.img" a "$WORK/profile" /.profile 0755

mkfifo "$WORK/serial.in"
: > "$WORK/raw.log"
"$QEMU_BIN" -M pc -m 32M -rtc base=utc \
    -drive "file=$WORK/boot.img,format=raw,media=disk" \
    -vga std -display none -serial stdio -monitor none \
    < "$WORK/serial.in" > "$WORK/raw.log" 2>&1 &
QPID=$!
exec 3>"$WORK/serial.in"

(
    sleep 3
    n=0
    for cmd in \
        "basename /usr/bin/cat" \
        "echo abc | wc -c" \
        "printf 'b\\na\\na\\n' | uniq" \
        "printf 'abc\\ndef\\n' | tr a-z A-Z" \
        "echo hello | tee /tmp/v10tee.txt" \
        "cat /tmp/v10tee.txt" \
        "pwd" \
        "echo ok > /tmp/v10file" \
        "cat /tmp/v10file" \
        "cal 12 2026 | head -3" \
        "yes | head -2" \
        "true; echo true_rc=\$?" \
        "false; echo false_rc=\$?" \
        "printf 'V10_TEST_%s\\n' DONE"; do
        n=$((n + 1))
        sync_marker="REUNIX_V10_SYNC_$n"
        printf '%s; printf "REUNIX_V10_SYNC_%%s\\n" %s\n' "$cmd" "$n" >&3
        tries=0
        while ! grep -Fq -- "$sync_marker" "$WORK/raw.log" 2>/dev/null; do
            tries=$((tries + 1))
            [ "$tries" -ge 120 ] && break
            sleep 0.25
        done
    done
) >/dev/null 2>&1 &

elapsed=0
while kill -0 "$QPID" 2>/dev/null; do
    if grep -q 'V10_TEST_DONE' "$WORK/raw.log" 2>/dev/null && [ "$elapsed" -ge 6 ]; then
        sleep 1
        kill "$QPID" 2>/dev/null || true
        break
    fi
    if [ "$elapsed" -ge 30 ]; then
        kill "$QPID" 2>/dev/null || true
        break
    fi
    sleep 1
    elapsed=$((elapsed + 1))
done
wait "$QPID" 2>/dev/null || true
QPID=""
exec 3>&-

tr -d '\000' < "$WORK/raw.log" > "$LOG"

missing=""
check() {
    marker="$1"
    if ! grep -Fq -- "$marker" "$LOG"; then
        missing="${missing}  - ${marker}
"
    fi
}
check "cat"
check "      4"
check "ABC"
check "hello"
check "ok"
check "December 2026"
check "true_rc=0"
check "false_rc=1"
check "V10_TEST_DONE"

if [ -z "$missing" ]; then
    echo "PASS v10-userland: V10 commands verified in the guest (log: $LOG)"
    exit 0
fi
echo "FAIL v10-userland: missing guest output:" >&2
printf '%s' "$missing" >&2
tail -30 "$LOG" >&2
exit 1
