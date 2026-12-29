#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# QEMU filesystem stress and fault-injection tests (issue #577).
#
# Session 1: streaks of create/write/read/unlink churn, concurrent
#            multi-process create/unlink/link races, rename races, inode
#            table exhaustion/recovery and multi-block directory growth.
# Session 2: corrupt directory entry (out-of-range inode number) — the
#            kernel must not panic and fsck must repair the filesystem.
# Session 3: corrupt /usr superblock (s_isize > s_fsize) — mount must reject
#            it with a clean error instead of corrupting or hanging.
# Session 4: repeated abrupt power loss (SIGKILL of QEMU) during filesystem
#            churn; fsck repairs, previously synced data stays intact.
#
# Usage: tests/filesystem/run-qemu-fs-stress-tests.sh [--image PATH] [--log-dir DIR]

set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
VERSION_STR=$(tr -d '[:space:]' < "$ROOT/VERSION")
VERSION_NUM=$(sed -n '1s/-[^-]*$//p' "$ROOT/VERSION" | tr -d '[:space:]')
ARTIFACT_ID="$VERSION_NUM"
case "$VERSION_STR" in
    *-v[0-9]*) ARTIFACT_ID="${VERSION_STR##*-}-${VERSION_NUM}" ;;
    *) ;;
esac
IMAGE="$ROOT/build-x86/reunix-${ARTIFACT_ID}-x86.img"
if [ ! -f "$IMAGE" ]; then
    IMAGE="$ROOT/build-x86/reunix-${VERSION_NUM}-x86.img"
fi
LOG_DIR="$ROOT/build-x86/fs-stress-tests"
MEM="1024M"
QEMU_BIN="${QEMU:-qemu-system-i386}"
V7FS="$ROOT/build/v7fs_tool"
ELF2AOUT="$ROOT/build/elf2aout"

while [ $# -gt 0 ]; do
    case "$1" in
        --image) IMAGE="$2"; shift 2 ;;
        --log-dir) LOG_DIR="$2"; shift 2 ;;
        --mem) MEM="$2"; shift 2 ;;
        -h|--help)
            echo "usage: $0 [--image PATH] [--log-dir DIR] [--mem SIZE]"
            exit 0 ;;
        *) echo "error: unknown option: $1" >&2; exit 2 ;;
    esac
done

skip() {
    printf 'SKIP filesystem-stress-tests: %s\n' "$1"
    exit 2
}

for tool in clang ld.lld "$QEMU_BIN"; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        skip "missing $tool"
    fi
done
if [ ! -f "$IMAGE" ]; then
    skip "image not found: $IMAGE (run ./tools/build-reunix-image.sh)"
fi
if [ ! -x "$V7FS" ] || [ ! -x "$ELF2AOUT" ]; then
    skip "host tools not built (run cmake -S . -B build && cmake --build build)"
fi

mkdir -p "$LOG_DIR"
WORK=$(mktemp -d)
FAILED=0
Q_PID=""
Q_RAW=""
Q_FIFO=""

cleanup() {
    if [ -n "$Q_PID" ] && kill -0 "$Q_PID" 2>/dev/null; then
        kill "$Q_PID" 2>/dev/null || true
        wait "$Q_PID" 2>/dev/null || true
    fi
    exec 3>&- 2>/dev/null || true
    rm -rf "$WORK"
}
trap cleanup EXIT INT TERM

pass() { printf 'PASS %s\n' "$1"; }
fail() { printf 'FAIL %s\n' "$1"; FAILED=1; }

if [ ! -f "$ROOT/build-x86/user-obj/v7_libc.o" ]; then
    "$ROOT/tools/build-v7-userland.sh" >/dev/null
fi
CFLAGS="-target i386-unknown-none-elf -march=i386 -m32 -std=c11 -Os -ffreestanding -fno-builtin -fno-stack-protector -fno-pic -fno-pie -nostdinc -Wall -Wextra -DREUNIX_V7_TARGET -I$ROOT/os/user/include -I$ROOT/include"
clang $CFLAGS -c "$ROOT/tests/filesystem/fs_stress.c" -o "$WORK/fs_stress.o"
ld.lld -m elf_i386 -z norelro -T "$ROOT/os/user/linker.ld" -o "$WORK/fs_stress.elf" \
    "$ROOT/build-x86/user-obj/v7_crt0.o" \
    "$ROOT/build-x86/user-obj/v7_syscalls.o" \
    "$ROOT/build-x86/user-obj/v7_libc.o" \
    "$ROOT/build-x86/user-obj/v7_locale.o" \
    "$WORK/fs_stress.o"
"$ELF2AOUT" --magic 0407 "$WORK/fs_stress.elf" "$WORK/fsstress"

prepare_image() {
    cp "$1" "$2"
    if ! "$V7FS" ls "$2" a /dev 2>/dev/null | grep -q ' sr0$'; then
        "$V7FS" mknod "$2" a /dev/sr0 020666 3 0
    fi
    "$V7FS" put "$2" a "$ROOT/tests/filesystem/serial-shell.profile" /.profile 0755
    "$V7FS" put "$2" a "$WORK/fsstress" /bin/fsstress 0755
}

start_qemu() {
    Q_RAW="$2"
    : > "$Q_RAW"
    Q_FIFO="$WORK/serial.in.$$"
    rm -f "$Q_FIFO"
    mkfifo "$Q_FIFO"
    "$QEMU_BIN" -M pc -m "$MEM" -rtc base=utc \
        -drive "file=$1,format=raw,media=disk" \
        -vga std -display none -serial stdio -monitor none \
        < "$Q_FIFO" > "$Q_RAW" 2>&1 &
    Q_PID=$!
    exec 3>"$Q_FIFO"
}

send_line() {
    printf '%s\n' "$1" >&3
}

wait_for_text() {
    marker="$1"
    limit="$2"
    ticks=0
    while ! tr -d '\000' < "$Q_RAW" | grep -Fq -- "$marker"; do
        if ! kill -0 "$Q_PID" 2>/dev/null; then
            return 1
        fi
        sleep 0.5
        ticks=$((ticks + 1))
        if [ "$ticks" -gt $((limit * 2)) ]; then
            return 1
        fi
    done
    return 0
}

has_prompt() {
    tail_out=$(tr -d '\000\015' < "$Q_RAW" | tail -c 16)
    case "${tail_out}" in
        *'# ') return 0 ;;
        *) return 1 ;;
    esac
}

boot_to_shell() {
    if ! wait_for_text "REUNIX_RTC_OK" 90; then
        fail "boot RTC marker ($(basename "$Q_RAW"))"
        return 1
    fi
    ticks=0
    while ! has_prompt; do
        if ! kill -0 "$Q_PID" 2>/dev/null; then
            fail "boot shell prompt ($(basename "$Q_RAW"))"
            return 1
        fi
        sleep 0.5
        ticks=$((ticks + 1))
        if [ "$ticks" -gt 120 ]; then
            fail "boot shell prompt timeout ($(basename "$Q_RAW"))"
            return 1
        fi
    done
    pass "boot to shell ($(basename "$Q_RAW"))"
    return 0
}

CMD_SEQ=0
LAST_MARKER=""

shell_cmd() {
    CMD_SEQ=$((CMD_SEQ + 1))
    LAST_MARKER="FS_CMD_DONE_${CMD_SEQ}_END"
    marker_left="${LAST_MARKER%_*}_"
    marker_right="${LAST_MARKER##*_}"
    send_line "$1; echo '${marker_left}''${marker_right}'"
    ticks=0
    while ! tr -d '\000' < "$Q_RAW" | grep -Fq -- "${LAST_MARKER}"; do
        if ! kill -0 "$Q_PID" 2>/dev/null; then
            fail "shell died during: $1"
            return 1
        fi
        sleep 0.5
        ticks=$((ticks + 1))
        if [ "$ticks" -gt 2400 ]; then
            fail "shell timeout: $1"
            return 1
        fi
    done
    return 0
}

capture_cmd() {
    before_lines=$(wc -l < "$Q_RAW" | tr -d ' ')
    shell_cmd "$1"
    tail -n +"$((before_lines + 1))" "$Q_RAW" | tr -d '\000\015' |
        grep -vF -- "${LAST_MARKER}" > "$2" || true
}

stop_qemu() {
    if [ -n "$Q_PID" ] && kill -0 "$Q_PID" 2>/dev/null; then
        kill "$Q_PID" 2>/dev/null || true
        wait "$Q_PID" 2>/dev/null || true
    fi
    exec 3>&- 2>/dev/null || true
    Q_PID=""
}

expect_in() {
    label="$1"
    text="$2"
    file="$3"
    if grep -Fq -- "$text" "$file"; then
        pass "$label"
    else
        fail "$label (missing: $text)"
        tail -20 "$file" >&2
    fi
}

dcheck_bad() {
    tr -d '\000\015' < "$1" | grep -Eq '^[0-9]|error|bad|missing|duplicate|cannot'
}

host_check_clean() {
    label="$1"
    img="$2"
    if "$V7FS" check "$img" a > "$WORK/hostcheck" 2>&1 &&
       "$V7FS" check "$img" e >> "$WORK/hostcheck" 2>&1; then
        pass "$label"
    else
        fail "$label"
        cat "$WORK/hostcheck" >&2
    fi
}

# ---------------------------------------------------------------------------
# Session 1: stress churn, concurrent races, inode exhaustion, dir growth.
# ---------------------------------------------------------------------------
prepare_image "$IMAGE" "$WORK/base.img"
start_qemu "$WORK/base.img" "$LOG_DIR/session1-stress.log"
if boot_to_shell; then
    shell_cmd "mkdir /tmp/fst"

    for mode in churn race rename dirgrow; do
        start_line=$(wc -l < "$LOG_DIR/session1-stress.log" | tr -d ' ')
        shell_cmd "/bin/fsstress $mode"
        upper=$(printf '%s' "$mode" | tr 'a-z' 'A-Z')
        if wait_for_text "FS_STRESS_${upper}_OK" 480; then
            pass "fsstress $mode completed without kernel failure"
        else
            fail "fsstress $mode did not complete"
            tr -d '\000' < "$LOG_DIR/session1-stress.log" | tail -30 >&2
        fi
        if tail -n +"$((start_line + 1))" "$LOG_DIR/session1-stress.log" | grep -Fq "FAIL "; then
            fail "fsstress $mode reported failures"
            tail -n +"$((start_line + 1))" "$LOG_DIR/session1-stress.log" | grep -F "FAIL " | tail -10 >&2
        fi
    done

    # Inode exhaustion: fill the inode table, verify ENOSPC, release, reuse.
    shell_cmd "/bin/fsstress inodes"
    if wait_for_text "FS_STRESS_INODES_OK" 900; then
        pass "fsstress inodes exhausted, recovered and reused inodes"
    else
        fail "fsstress inodes did not complete"
        tr -d '\000' < "$LOG_DIR/session1-stress.log" | tail -30 >&2
    fi

    capture_cmd "icheck /dev/hd0a" "$WORK/out"
    expect_in "icheck reports no missing blocks after stress" "missing    0" "$WORK/out"
    capture_cmd "dcheck /dev/hd0a" "$WORK/out"
    if dcheck_bad "$WORK/out"; then
        fail "dcheck reported problems after stress"
        cat "$WORK/out" >&2
    else
        pass "dcheck reports no directory inconsistencies after stress"
    fi
    capture_cmd "df /dev/hd0a" "$WORK/df_after"
    tr -d '\000\015' < "$WORK/df_after" | head -5

    # Seed a victim file on /usr for the directory-entry corruption session
    # and one on the root filesystem for the power-loss persistence check.
    shell_cmd "echo payload-abc123 > /tmp/fst/victim"
    shell_cmd "echo payload-abc123 > /usr/tmp/victim"
    shell_cmd "sync"
    sleep 2
fi
stop_qemu
cp "$WORK/base.img" "$WORK/after1.img"
host_check_clean "host v7fs_tool check clean after stress session" "$WORK/after1.img"

# ---------------------------------------------------------------------------
# Session 2: corrupt a directory entry's inode number on the host.
# The name stays, the inode number becomes an out-of-range value (65535,
# past the /usr filesystem i-list of 50008 inodes).  The kernel must reject
# the entry cleanly without reading or rewriting arbitrary blocks, and fsck
# must be able to repair the directory.
# ---------------------------------------------------------------------------
cp "$WORK/after1.img" "$WORK/corrupt-dent.img"
"$V7FS" put "$WORK/corrupt-dent.img" a "$ROOT/tests/filesystem/serial-shell-nomount.profile" /.profile 0755
VICTIM_OFF=$(LC_ALL=C grep -abo 'victim' "$WORK/corrupt-dent.img" 2>/dev/null | awk -F: '$1 > 21504000 { print $1; exit }')
if [ -n "$VICTIM_OFF" ] && [ "$VICTIM_OFF" -gt 21504000 ]; then
    DINO_OFF=$((VICTIM_OFF - 2))
    pass "located /usr directory entry for victim at offset $VICTIM_OFF"
    printf '\377\377' | dd of="$WORK/corrupt-dent.img" bs=1 seek="$DINO_OFF" conv=notrunc 2>/dev/null
    start_qemu "$WORK/corrupt-dent.img" "$LOG_DIR/session2-dircorrupt.log"
    if boot_to_shell; then
        capture_cmd "cat /usr/tmp/victim" "$WORK/out"
        if grep -Fq "payload-abc123" "$WORK/out"; then
            fail "corrupt directory entry unexpectedly returned original data"
        else
            pass "corrupt directory entry does not return original data"
        fi
        # The kernel must still be alive and serving the shell.
        capture_cmd "echo alive > /tmp/fst/probe" "$WORK/out"
        capture_cmd "cat /tmp/fst/probe" "$WORK/out"
        expect_in "kernel still functional after corrupt dent lookup" "alive" "$WORK/out"
        capture_cmd "rm /usr/tmp/victim" "$WORK/out"
        if grep -Eq "nonexistent|error" "$WORK/out"; then
            pass "unlink of corrupt directory entry fails cleanly"
        else
            fail "unlink of corrupt directory entry unexpectedly succeeded"
            cat "$WORK/out" >&2
        fi
        if kill -0 "$Q_PID" 2>/dev/null; then
            pass "unlink of corrupt directory entry did not kill the kernel"
        else
            fail "kernel died during unlink of corrupt directory entry"
        fi
        # /usr is unmounted in this session, so fsck can repair it.
        capture_cmd "/etc/fsck -y /dev/hd0e" "$WORK/fsck"
        if grep -Fq "OUT OF RANGE" "$WORK/fsck" &&
           grep -Eq "FILE SYSTEM WAS MODIFIED|DONE" "$WORK/fsck"; then
            pass "V7 fsck detected and repaired the corrupt /usr directory entry"
        else
            fail "V7 fsck did not detect/repair the corrupt directory entry"
            cat "$WORK/fsck" >&2
        fi
        capture_cmd "/etc/mount /dev/hd0e /usr" "$WORK/out"
        capture_cmd "ls /usr/bin" "$WORK/out"
        expect_in "/usr usable after fsck directory repair" "ls" "$WORK/out"
        shell_cmd "sync"
        sleep 1
    fi
    stop_qemu
else
    fail "could not locate /usr victim directory entry in image"
fi

# ---------------------------------------------------------------------------
# Session 3: corrupt the /usr superblock (s_isize larger than s_fsize).
# hd0e starts at sector 63 + 42000; its superblock is at sector 42064.
# The kernel must reject the mount instead of accepting a bogus geometry.
# ---------------------------------------------------------------------------
cp "$WORK/after1.img" "$WORK/corrupt-sb.img"
SB_SECTOR=42064
SB_REL=$((SB_SECTOR * 512))
# s_isize (u16 at offset 0) = 0xFF00 (65280), s_fsize unchanged 255000.
printf '\000\377' | dd of="$WORK/corrupt-sb.img" bs=1 seek="$SB_REL" conv=notrunc 2>/dev/null
pass "patched /usr superblock s_isize to 0xFF00"
start_qemu "$WORK/corrupt-sb.img" "$LOG_DIR/session3-superblock.log"
if boot_to_shell; then
    capture_cmd "/etc/mount /dev/hd0e /usr" "$WORK/out"
    capture_cmd "ls /usr/bin" "$WORK/out"
    if grep -Fq " not found" "$WORK/out"; then
        pass "corrupt superblock mount rejected (/usr/bin not found)"
    else
        fail "corrupt superblock was mounted"
        cat "$WORK/out" >&2
    fi
    if grep -Fq "bad super block" "$LOG_DIR/session3-superblock.log"; then
        pass "kernel reported bad super block"
    else
        fail "kernel did not report bad super block"
        tr -d '\000' < "$LOG_DIR/session3-superblock.log" | tail -20 >&2
    fi
    if grep -Fq "panic" "$LOG_DIR/session3-superblock.log"; then
        fail "kernel panicked on corrupt superblock"
    else
        pass "no kernel panic on corrupt superblock"
    fi
    capture_cmd "echo alive2 > /tmp/fst/alive2" "$WORK/out"
    capture_cmd "cat /tmp/fst/alive2" "$WORK/out"
    expect_in "root filesystem still usable after corrupt superblock" "alive2" "$WORK/out"
    shell_cmd "sync"
    sleep 1
fi
stop_qemu

# ---------------------------------------------------------------------------
# Session 4: repeated abrupt power loss during filesystem churn on /usr.
# Kill QEMU with SIGKILL while fsstress churn is active; reboot; fsck; verify
# the session-1 synced root victim file is intact and /usr is usable again.
# ---------------------------------------------------------------------------
cp "$WORK/after1.img" "$WORK/powerloss.img"
PL_ROUND=0
while [ "$PL_ROUND" -lt 2 ]; do
    PL_ROUND=$((PL_ROUND + 1))
    start_qemu "$WORK/powerloss.img" "$LOG_DIR/session4-powerloss-${PL_ROUND}.log"
    if boot_to_shell; then
        send_line "/bin/fsstress churn /usr/tmp/fst"
        if wait_for_text "PASS churn" 120; then
            sleep 1
            kill -KILL "$Q_PID" 2>/dev/null || true
            wait "$Q_PID" 2>/dev/null || true
            Q_PID=""
            exec 3>&- 2>/dev/null || true
            pass "power-loss round $PL_ROUND: QEMU killed mid-churn"
        else
            fail "power-loss round $PL_ROUND: churn did not start"
            stop_qemu
        fi
    fi
    # Re-boot with the recovery profile (no /usr mount) and repair /usr.
    "$V7FS" put "$WORK/powerloss.img" a "$ROOT/tests/filesystem/serial-shell-nomount.profile" /.profile 0755
    start_qemu "$WORK/powerloss.img" "$LOG_DIR/session4-powerloss-${PL_ROUND}-recover.log"
    if boot_to_shell; then
        capture_cmd "/etc/fsck -y /dev/hd0e" "$WORK/fsck"
        if grep -Fq "DONE" "$WORK/fsck" || [ "$(grep -c . "$WORK/fsck")" -gt 2 ]; then
            pass "power-loss round $PL_ROUND: fsck repaired /usr"
        else
            fail "power-loss round $PL_ROUND: fsck produced no output"
            cat "$WORK/fsck" >&2
        fi
        capture_cmd "/etc/mount /dev/hd0e /usr" "$WORK/out"
        capture_cmd "cat /tmp/fst/victim" "$WORK/out"
        expect_in "power-loss round $PL_ROUND: synced root data intact" "payload-abc123" "$WORK/out"
        capture_cmd "/bin/fsstress churn /usr/tmp/fst" "$WORK/out"
        expect_in "power-loss round $PL_ROUND: /usr writable after fsck" "FS_STRESS_CHURN_OK" "$WORK/out"
        shell_cmd "sync"
        sleep 1
    fi
    stop_qemu
    # Restore the session profile so the next round boots to the serial shell.
    prepare_image "$WORK/powerloss.img" "$WORK/powerloss-next.img"
    mv "$WORK/powerloss-next.img" "$WORK/powerloss.img"
done
host_check_clean "host v7fs_tool check clean after power-loss rounds" "$WORK/powerloss.img"

if [ "$FAILED" -eq 0 ]; then
    echo "FS STRESS TESTS PASSED (logs: $LOG_DIR)"
    exit 0
fi
echo "FS STRESS TESTS FAILED (logs: $LOG_DIR)" >&2
exit 1
