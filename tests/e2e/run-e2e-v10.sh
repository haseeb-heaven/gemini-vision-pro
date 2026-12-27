#!/usr/bin/env bash
# ReUnix project code; not part of original AT&T Unix.
# Automated QEMU end-to-end validation of the ReUnix Research Unix V10 release
# image (v0.2.2-v10) with the native C11 UDE desktop.
#
# Exit: 0 PASS, 1 FAIL, 2 BLOCKED (missing release image / tools).
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
IMAGE_DIR="${REUNIX_E2E_IMAGE_DIR:-$HOME/.capy/work/reun57/images}"
IMAGE="${REUNIX_E2E_V10_IMAGE:-$IMAGE_DIR/reunix-v10-0.2.2-x86.img}"
EXPECTED_SHA="9198e5e79bdf153f24e3e7ccdd08c19b8e7c01d39d3869f7f58b54a45d7fa62b"
WORK_ROOT="${REUNIX_E2E_WORKDIR:-$HOME/.capy/work/reun57/e2e}"
WORK="$WORK_ROOT/v10"
EVIDENCE="${REUNIX_E2E_EVIDENCE:-$REPO/docs/evidence/e2e}"
QEMU_BIN="${REUNIX_E2E_QEMU:-qemu-system-i386}"
V7FS="$REPO/build/v7fs_tool"
CC_BIN="${CC:-cc}"

blocked() {
    echo "BLOCKED v10: $1"
    exit 2
}

command -v "$QEMU_BIN" >/dev/null 2>&1 || blocked "missing $QEMU_BIN"
command -v "$CC_BIN" >/dev/null 2>&1 || blocked "missing C compiler $CC_BIN"
[[ -f "$IMAGE" ]] || blocked "missing release image $IMAGE (set REUNIX_E2E_V10_IMAGE)"
ACTUAL_SHA="$(shasum -a 256 "$IMAGE" | awk '{print $1}')"
if [[ "${REUNIX_E2E_REQUIRE_RELEASE_SHA:-1}" = "1" ]]; then
    [[ "$ACTUAL_SHA" = "$EXPECTED_SHA" ]] || blocked "image sha256 mismatch: $ACTUAL_SHA (expected $EXPECTED_SHA)"
else
    echo "local image: $IMAGE sha256 $ACTUAL_SHA (release SHA check skipped)"
fi

if [[ ! -x "$V7FS" ]]; then
    if ! cmake -S "$REPO" -B "$REPO/build" >/dev/null 2>&1; then
        blocked "could not configure v7fs_tool"
    fi
    if ! cmake --build "$REPO/build" --target v7fs_tool -j4 >/dev/null 2>&1; then
        blocked "could not build v7fs_tool"
    fi
fi
[[ -x "$V7FS" ]] || blocked "missing $V7FS"

mkdir -p "$WORK" "$EVIDENCE"
BIN="$WORK/e2e_v10"
"$CC_BIN" -O2 -std=c11 -Wall -Wextra -o "$BIN" \
    "$HERE/src/e2e_common.c" "$HERE/src/e2e_v10.c" || blocked "compile failed"

TEST_IMG="$WORK/v10.img"
rm -f "$TEST_IMG"
if ! cp -c "$IMAGE" "$TEST_IMG" 2>/dev/null; then
    cp "$IMAGE" "$TEST_IMG" || blocked "cannot copy image"
fi
"$V7FS" mknod "$TEST_IMG" a /dev/sr0 020666 3 0 >/dev/null 2>&1 || true
cat > "$WORK/profile" <<'EOF'
PATH=/usr/bin:/bin
export PATH
/etc/mount /dev/hd0e /usr >/dev/null 2>&1
chmod 0600 /etc/shadow >/dev/null 2>&1
mkdir /root >/dev/null 2>&1
chmod 0700 /root >/dev/null 2>&1
mkdir /home >/dev/null 2>&1
chmod 0755 /home >/dev/null 2>&1
mkdir /home/reunix >/dev/null 2>&1
chown reunix /home/reunix >/dev/null 2>&1
chmod 0700 /home/reunix >/dev/null 2>&1
mkdir /home/guest >/dev/null 2>&1
chown guest /home/guest >/dev/null 2>&1
chmod 0700 /home/guest >/dev/null 2>&1
exec /etc/getty console < /dev/sr0 > /dev/sr0 2>&1
EOF
"$V7FS" put "$TEST_IMG" a "$WORK/profile" /.profile 0755 >/dev/null 2>&1 || blocked "cannot patch profile"

rm -f "$EVIDENCE/v10-e2e.log" "$EVIDENCE/v10.checks.tsv"
REUNIX_E2E_QEMU="$(command -v "$QEMU_BIN")" "$BIN" "$TEST_IMG" "$WORK" "$EVIDENCE"
RC=$?
cp "$WORK/qemu.log" "$EVIDENCE/v10-qemu.log" 2>/dev/null || true
rm -f "$TEST_IMG"
if [[ "$RC" -eq 0 ]]; then
    echo "V10_RESULT=PASS"
else
    echo "V10_RESULT=FAIL"
fi
exit "$RC"
