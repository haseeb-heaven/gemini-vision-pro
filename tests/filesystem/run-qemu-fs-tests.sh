#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Scripted QEMU filesystem tests: boots temporary copies of the ReUnix IA-32
# image, drives the V7 shell over the serial port, and runs the guest
# fs_probe binary. Covers file I/O, mkdir/rmdir, mv, hard links, permissions,
# large/sparse files, disk-full, free-space accounting, remount/reboot
# persistence, data corruption and interrupted writes.
#
# Usage: tests/filesystem/run-qemu-fs-tests.sh [--image PATH] [--log-dir DIR]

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
LOG_DIR="$ROOT/build-x86/fs-tests"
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
    printf 'SKIP filesystem-tests: %s\n' "$1"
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

# Build the guest probe against the V7 libc, like tests/kernel/security_guard.c.
if [ ! -f "$ROOT/build-x86/user-obj/v7_libc.o" ]; then
    "$ROOT/tools/build-v7-userland.sh" >/dev/null
fi
CFLAGS="-target i386-unknown-none-elf -march=i386 -m32 -std=c11 -Os -ffreestanding -fno-builtin -fno-stack-protector -fno-pic -fno-pie -nostdinc -Wall -Wextra -DREUNIX_V7_TARGET -I$ROOT/os/user/include -I$ROOT/include"
clang $CFLAGS -c "$ROOT/tests/filesystem/fs_probe.c" -o "$WORK/fs_probe.o"
ld.lld -m elf_i386 -z norelro -T "$ROOT/os/user/linker.ld" -o "$WORK/fs_probe.elf" \
    "$ROOT/build-x86/user-obj/v7_crt0.o" \
    "$ROOT/build-x86/user-obj/v7_syscalls.o" \
    "$ROOT/build-x86/user-obj/v7_libc.o" \
    "$ROOT/build-x86/user-obj/v7_locale.o" \
    "$WORK/fs_probe.o"
"$ELF2AOUT" --magic 0407 "$WORK/fs_probe.elf" "$WORK/fsprobe"

prepare_image() {
    cp "$1" "$2"
    if ! "$V7FS" ls "$2" a /dev 2>/dev/null | grep -q ' sr0$'; then
        "$V7FS" mknod "$2" a /dev/sr0 020666 3 0
    fi
    "$V7FS" put "$2" a "$ROOT/tests/filesystem/serial-shell.profile" /.profile 0755
    "$V7FS" put "$2" a "$WORK/fsprobe" /bin/fsprobe 0755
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

prompt_count() {
    tr -d '\000\015' < "$Q_RAW" | grep -o '# ' | wc -l | tr -d ' '
}

boot_to_shell() {
    if ! wait_for_text "REUNIX_RTC_OK" 30; then
        fail "boot RTC marker ($(basename "$Q_RAW"))"
        return 1
    fi
    ticks=0
    while [ "$(prompt_count)" -lt 1 ]; do
        if ! kill -0 "$Q_PID" 2>/dev/null; then
            fail "boot shell prompt ($(basename "$Q_RAW"))"
            return 1
        fi
        sleep 0.5
        ticks=$((ticks + 1))
        if [ "$ticks" -gt 60 ]; then
            fail "boot shell prompt timeout ($(basename "$Q_RAW"))"
            return 1
        fi
    done
    pass "boot to shell ($(basename "$Q_RAW"))"
    return 0
}

CMD_SEQ=0
shell_cmd() {
    CMD_SEQ=$((CMD_SEQ + 1))
    marker="__REUNIX_FS_DONE_${CMD_SEQ}__"
    send_line "$1; echo __REUNIX_FS_DONE_''${CMD_SEQ}__"
    ticks=0
    while ! tr -d '\000\015' < "$Q_RAW" | grep -Fq -- "${marker}"; do
        if ! kill -0 "$Q_PID" 2>/dev/null; then
            fail "shell died during: $1"
            return 1
        fi
        sleep 0.2
        ticks=$((ticks + 1))
        if [ "$ticks" -gt 1500 ]; then
            fail "shell timeout: $1"
            return 1
        fi
    done
    return 0
}

capture_cmd() {
    before_lines=$(wc -l < "$Q_RAW" | tr -d ' ')
    shell_cmd "$1"
    tail -n +"$((before_lines + 1))" "$Q_RAW" | tr -d '\000\015' > "$2"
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

expect_not_in() {
    label="$1"
    text="$2"
    file="$3"
    if grep -Fxq -- "$text" "$file"; then
        fail "$label (unexpected: $text)"
        tail -20 "$file" >&2
    else
        pass "$label"
    fi
}

expect_line() {
    label="$1"
    text="$2"
    file="$3"
    if grep -Fxq -- "$text" "$file"; then
        pass "$label"
    else
        fail "$label (missing line: $text)"
        tail -20 "$file" >&2
    fi
}

df_free() {
    tr -d '\000\015' < "$1" | awk '$1 == "/dev/hd0a" { print $2; exit }'
}

dcheck_bad() {
    tr -d '\000\015' < "$1" | grep -Eq '^[0-9]|error|bad|missing|duplicate|cannot'
}

# ---------------------------------------------------------------------------
# Session 1: core filesystem behaviour on a fresh image copy.
# ---------------------------------------------------------------------------
prepare_image "$IMAGE" "$WORK/base.img"
start_qemu "$WORK/base.img" "$LOG_DIR/session1.log"
if boot_to_shell; then
    shell_cmd "mkdir /tmp/fsp"
    capture_cmd "ls /tmp" "$WORK/out"
    expect_line "mkdir created /tmp/fsp" "fsp" "$WORK/out"

    shell_cmd "/bin/fsprobe basic"
    wait_for_text "FSPROBE_BASIC_OK" 60 && pass "fsprobe basic" || fail "fsprobe basic"
    if grep -Fq "FSPROBE_BASIC_FAILED" "$LOG_DIR/session1.log"; then
        fail "fsprobe basic reported failures"
        grep -F "FAIL " "$LOG_DIR/session1.log" | tail -20 >&2
    fi

    # mkdir / rmdir / mv (V7 rename is link+unlink) / ln / chmod.
    capture_cmd "mkdir /tmp/fsp/dir1" "$WORK/out"
    capture_cmd "ls /tmp/fsp" "$WORK/out"
    expect_line "mkdir /tmp/fsp/dir1 visible" "dir1" "$WORK/out"
    capture_cmd "echo one > /tmp/fsp/dir1/f" "$WORK/out"
    capture_cmd "cat /tmp/fsp/dir1/f" "$WORK/out"
    expect_line "shell redirect and cat" "one" "$WORK/out"
    capture_cmd "rmdir /tmp/fsp/dir1" "$WORK/out"
    # V7 rmdir prints "not empty"; the V10 userland rmdir (installed first in
    # PATH on /usr/bin) prints "name: error" via perror.
    if grep -Eq "not empty|: error" "$WORK/out"; then
        pass "rmdir refuses non-empty directory"
    else
        fail "rmdir refuses non-empty directory"
        cat "$WORK/out" >&2
    fi
    capture_cmd "mv /tmp/fsp/dir1/f /tmp/fsp/renamed" "$WORK/out"
    capture_cmd "ls /tmp/fsp/dir1" "$WORK/out"
    expect_not_in "mv removed old name" "f" "$WORK/out"
    capture_cmd "ls /tmp/fsp" "$WORK/out"
    expect_line "mv created new name" "renamed" "$WORK/out"
    capture_cmd "cat /tmp/fsp/renamed" "$WORK/out"
    expect_line "mv preserved content" "one" "$WORK/out"
    capture_cmd "icheck /dev/hd0a" "$WORK/before_rmdir"
    capture_cmd "rmdir /tmp/fsp/dir1" "$WORK/out"
    capture_cmd "ls /tmp/fsp" "$WORK/out"
    expect_not_in "rmdir removed empty directory" "dir1" "$WORK/out"
    capture_cmd "sync" "$WORK/out"
    capture_cmd "icheck /dev/hd0a" "$WORK/after_rmdir"
    B_FILES=$(awk '/^files/ {print $2}' "$WORK/before_rmdir")
    A_FILES=$(awk '/^files/ {print $2}' "$WORK/after_rmdir")
    if [ -n "$B_FILES" ] && [ -n "$A_FILES" ] && [ "$A_FILES" -eq $((B_FILES - 1)) ]; then
        pass "rmdir released the directory inode ($B_FILES -> $A_FILES files)"
    else
        fail "rmdir inode count before=$B_FILES after=$A_FILES"
    fi
    capture_cmd "df /dev/hd0a" "$WORK/out"
    capture_cmd "mv /tmp/fsp/renamed /usr/tmp/renamed2" "$WORK/out"
    capture_cmd "ls /tmp/fsp" "$WORK/out"
    expect_not_in "cross-device mv removed source" "renamed" "$WORK/out"
    capture_cmd "cat /usr/tmp/renamed2" "$WORK/out"
    expect_line "cross-device mv copied content" "one" "$WORK/out"
    capture_cmd "ln /usr/tmp/renamed2 /usr/tmp/renamed3" "$WORK/out"
    capture_cmd "cat /usr/tmp/renamed3" "$WORK/out"
    expect_line "shell ln hard link readable" "one" "$WORK/out"
    capture_cmd "chmod 600 /usr/tmp/renamed3" "$WORK/out"
    capture_cmd "ls -l /usr/tmp/renamed3" "$WORK/out"
    expect_in "chmod reflected by ls -l" "-rw-------" "$WORK/out"

    # mount/umount cycle for the /usr partition.
    capture_cmd "/etc/umount /dev/hd0e" "$WORK/out"
    capture_cmd "ls /usr/bin" "$WORK/out"
    expect_in "umount hides /usr" "not found" "$WORK/out"
    capture_cmd "/etc/mount /dev/hd0e /usr" "$WORK/out"
    capture_cmd "/usr/bin/uname -a" "$WORK/out"
    expect_in "remount restores /usr" "i386" "$WORK/out"

    shell_cmd "sync"
    capture_cmd "df /dev/hd0a" "$WORK/df_before_fill"
    DF_BEFORE_FILL=$(df_free "$WORK/df_before_fill")
    expect_in "df baseline reported" "/dev/hd0a" "$WORK/df_before_fill"

    # Disk-full probe: fills the root filesystem, checks ENOSPC, unlinks,
    # verifies the space is reusable.
    shell_cmd "/bin/fsprobe fill"
    wait_for_text "FSPROBE_FILL_OK" 120 && pass "disk full reports ENOSPC and recovers" || fail "disk full probe"
    grep -F "FSPROBE_FILL_ERRNO=28" "$LOG_DIR/session1.log" >/dev/null \
        && pass "disk full errno is ENOSPC (28)" || fail "disk full errno not 28"

    shell_cmd "sync"
    capture_cmd "df /dev/hd0a" "$WORK/df_after_fill"
    DF_AFTER_FILL=$(df_free "$WORK/df_after_fill")
    if [ -n "$DF_BEFORE_FILL" ] && [ "$DF_AFTER_FILL" = "$DF_BEFORE_FILL" ]; then
        pass "free space restored after disk-full delete ($DF_AFTER_FILL blocks)"
    else
        fail "free space mismatch after disk-full: before=$DF_BEFORE_FILL after=$DF_AFTER_FILL"
    fi

    # Free-space accounting across create/delete cycles and indirect blocks.
    shell_cmd "/bin/fsprobe accounting"
    wait_for_text "FSPROBE_ACCOUNTING_OK" 120 && pass "free-space accounting cycles" || fail "free-space accounting"
    shell_cmd "sync"
    capture_cmd "df /dev/hd0a" "$WORK/df_after_acct"
    DF_AFTER_ACCT=$(df_free "$WORK/df_after_acct")
    if [ -n "$DF_BEFORE_FILL" ] && [ "$DF_AFTER_ACCT" = "$DF_BEFORE_FILL" ]; then
        pass "free blocks stable after accounting cycles ($DF_AFTER_ACCT)"
    else
        fail "free blocks changed after accounting: before=$DF_BEFORE_FILL after=$DF_AFTER_ACCT"
    fi

    capture_cmd "icheck /dev/hd0a" "$WORK/out"
    expect_in "icheck reports no missing blocks" "missing    0" "$WORK/out"
    capture_cmd "dcheck /dev/hd0a" "$WORK/out"
    if dcheck_bad "$WORK/out"; then
        fail "dcheck reported problems"
        cat "$WORK/out" >&2
    else
        pass "dcheck reports no directory inconsistencies"
    fi

    # Files for persistence, corruption and truncation checks.
    shell_cmd "/bin/fsprobe persist-write"
    wait_for_text "FSPROBE_PERSIST_WRITE_OK" 30 && pass "persistence files written" || fail "persist-write"
    shell_cmd "/bin/fsprobe write-target"
    wait_for_text "FSPROBE_TARGET_WRITTEN" 30 && pass "corruption target written" || fail "write-target"
    shell_cmd "/bin/fsprobe write-trunc"
    wait_for_text "FSPROBE_TRUNC_TARGET_WRITTEN" 30 && pass "truncation target written" || fail "write-trunc"

    shell_cmd "sync"
    sleep 2
fi
stop_qemu
cp "$WORK/base.img" "$WORK/after1.img"
if "$V7FS" check "$WORK/after1.img" a > "$WORK/hostcheck" 2>&1 && "$V7FS" check "$WORK/after1.img" e >> "$WORK/hostcheck" 2>&1; then
    pass "host v7fs_tool check clean after session 1"
else
    fail "host v7fs_tool check after session 1"
    cat "$WORK/hostcheck" >&2
fi

# ---------------------------------------------------------------------------
# Session 2: reboot persistence (root and /usr partitions, remount).
# ---------------------------------------------------------------------------
start_qemu "$WORK/base.img" "$LOG_DIR/session2.log"
if boot_to_shell; then
    capture_cmd "/bin/fsprobe persist-read" "$WORK/out"
    expect_in "reboot persistence on root and /usr" "FSPROBE_PERSIST_READ_OK" "$WORK/out"
    capture_cmd "ls /tmp/fsp" "$WORK/out"
    expect_line "persisted root file listed" "persist-root" "$WORK/out"
    capture_cmd "/etc/umount /dev/hd0e" "$WORK/out"
    capture_cmd "/etc/mount /dev/hd0e /usr" "$WORK/out"
    capture_cmd "ls /usr/tmp" "$WORK/out"
    expect_line "persisted /usr file listed after remount" "persist-usr" "$WORK/out"
    shell_cmd "sync"
    capture_cmd "icheck /dev/hd0a" "$WORK/out"
    expect_in "icheck clean after reboot" "missing    0" "$WORK/out"
    capture_cmd "dcheck /dev/hd0a" "$WORK/out"
    if dcheck_bad "$WORK/out"; then
        fail "dcheck reported problems after reboot"
        cat "$WORK/out" >&2
    else
        pass "dcheck clean after reboot"
    fi
    shell_cmd "sync"
    sleep 2
fi
stop_qemu
cp "$WORK/base.img" "$WORK/after2.img"
if "$V7FS" check "$WORK/after2.img" a > "$WORK/hostcheck" 2>&1 && "$V7FS" check "$WORK/after2.img" e >> "$WORK/hostcheck" 2>&1; then
    pass "host v7fs_tool check clean after reboot persistence"
else
    fail "host v7fs_tool check after reboot persistence"
    cat "$WORK/hostcheck" >&2
fi

# ---------------------------------------------------------------------------
# Session 3: corrupt one data block of /usr/tmp/target on the host.
# V7 has no data checksums, so the read succeeds with altered bytes while
# structural checks stay clean.
# ---------------------------------------------------------------------------
cp "$WORK/after2.img" "$WORK/corrupt.img"
CORRUPT_OFF=$(LC_ALL=C grep -abo 'CORRUPTME-0123456789DATA' "$WORK/corrupt.img" 2>/dev/null | awk -F: '$1 > 21504000 { print $1; exit }')
if [ -n "$CORRUPT_OFF" ]; then
    pass "located corruption target data block (offset $CORRUPT_OFF)"
    printf 'XXXXXXXX' | dd of="$WORK/corrupt.img" bs=1 seek="$CORRUPT_OFF" conv=notrunc 2>/dev/null
    start_qemu "$WORK/corrupt.img" "$LOG_DIR/session3-corrupt.log"
    if boot_to_shell; then
        capture_cmd "/bin/fsprobe read-target" "$WORK/out"
        expect_in "corrupted data is returned without checksum error" "FSPROBE_TARGET_CHANGED" "$WORK/out"
        capture_cmd "icheck /dev/hd0a" "$WORK/out"
        expect_in "structural check unaffected by data corruption" "missing    0" "$WORK/out"
        capture_cmd "dcheck /dev/hd0a" "$WORK/out"
        if dcheck_bad "$WORK/out"; then
            fail "dcheck reported problems after data corruption"
            cat "$WORK/out" >&2
        else
            pass "dcheck clean after data corruption"
        fi
        shell_cmd "sync"
        sleep 2
    fi
    stop_qemu
else
    fail "could not locate corruption target in image"
fi

# ---------------------------------------------------------------------------
# Session 4: truncate the disk image so a /usr data block is past EOF.
# The kernel must surface an I/O error rather than returning stale data.
# ---------------------------------------------------------------------------
cp "$WORK/after1.img" "$WORK/trunc.img"
TRUNC_OFF=$(LC_ALL=C grep -abo 'TRUNCATEME-USR-TARGET-0123456789' "$WORK/trunc.img" 2>/dev/null | awk -F: '$1 > 21504000 { print $1; exit }')
if [ -n "$TRUNC_OFF" ]; then
    TRUNC_BLOCKS=$((TRUNC_OFF / 512))
    dd if="$WORK/after1.img" of="$WORK/trunc-keep.img" bs=512 count="$TRUNC_BLOCKS" 2>/dev/null
    mv "$WORK/trunc-keep.img" "$WORK/trunc.img"
    pass "truncated image at block $TRUNC_BLOCKS (past /usr target could exist)"
    start_qemu "$WORK/trunc.img" "$LOG_DIR/session4-truncated.log"
    if boot_to_shell; then
        capture_cmd "/bin/fsprobe read-trunc" "$WORK/out"
        expect_in "truncated image read reports EIO" "FSPROBE_TRUNC_EIO_OK" "$WORK/out"
        shell_cmd "sync"
        sleep 1
    fi
    stop_qemu
else
    fail "could not locate truncation target in image"
fi

# ---------------------------------------------------------------------------
# Session 5: interrupted write (kill QEMU without sync or close), then reboot
# and verify the filesystem is still mountable/usable and run the V7 checkers.
# ---------------------------------------------------------------------------
cp "$WORK/after2.img" "$WORK/crash.img"
start_qemu "$WORK/crash.img" "$LOG_DIR/session5-crash1.log"
if boot_to_shell; then
    send_line "/bin/fsprobe crash-write"
    if wait_for_text "FSPROBE_CRASH_WRITING" 30; then
        pass "interrupted-write probe reached mid-write state"
        kill -KILL "$Q_PID" 2>/dev/null || true
        wait "$Q_PID" 2>/dev/null || true
        Q_PID=""
        exec 3>&- 2>/dev/null || true
    else
        fail "interrupted-write probe did not reach mid-write state"
        stop_qemu
    fi
fi
"$V7FS" put "$WORK/crash.img" a "$ROOT/tests/filesystem/serial-shell-nomount.profile" /.profile 0755
start_qemu "$WORK/crash.img" "$LOG_DIR/session5-crash2.log"
if boot_to_shell; then
    capture_cmd "/bin/fsprobe crash-check" "$WORK/out"
    expect_in "filesystem usable after interrupted write" "FSPROBE_CRASH_CHECKED" "$WORK/out"
    expect_in "write after interrupted write succeeds" "PASS write after crash recovery" "$WORK/out"
    capture_cmd "ls /tmp/fsp" "$WORK/out"
    expect_line "persisted root data intact after crash" "persist-root" "$WORK/out"
    capture_cmd "icheck /dev/hd0e" "$WORK/out"
    if grep -Fq "missing    0" "$WORK/out"; then
        pass "icheck clean on /usr before fsck (no interrupted state)"
    else
        printf 'NOTE icheck reported /usr state after interrupted write:\n'
        cat "$WORK/out"
    fi
    capture_cmd "/etc/fsck -y /dev/hd0e" "$WORK/fsck"
    if grep -Fq "DONE" "$WORK/fsck" || [ "$(grep -c . "$WORK/fsck")" -gt 2 ]; then
        pass "V7 fsck ran on the interrupted /usr filesystem"
    else
        fail "V7 fsck produced no output"
        cat "$WORK/fsck" >&2
    fi
    capture_cmd "icheck /dev/hd0e" "$WORK/out"
    expect_in "icheck clean after fsck repair" "missing    0" "$WORK/out"
    capture_cmd "dcheck /dev/hd0e" "$WORK/out"
    if dcheck_bad "$WORK/out"; then
        fail "dcheck still reports problems after fsck"
        cat "$WORK/out" >&2
    else
        pass "dcheck clean after fsck repair"
    fi
    capture_cmd "/etc/mount /dev/hd0e /usr" "$WORK/out"
    capture_cmd "/bin/fsprobe persist-read" "$WORK/out"
    expect_in "persisted /usr data intact after crash and fsck" "FSPROBE_PERSIST_READ_OK" "$WORK/out"
    shell_cmd "sync"
    sleep 1
fi
stop_qemu

if [ "$FAILED" -eq 0 ]; then
    echo "FS TESTS PASSED (logs: $LOG_DIR)"
    exit 0
fi
echo "FS TESTS FAILED (logs: $LOG_DIR)" >&2
exit 1
