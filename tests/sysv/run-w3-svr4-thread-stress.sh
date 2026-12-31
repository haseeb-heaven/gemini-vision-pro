#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Run the SVR4.2 guest thread/heap probe: detached and joined thread loops,
# live worker threads, and a 30 MB touched-heap allocation that must succeed
# past the UnixWare anonymous-memory ceiling through the file-backed fallback.
#
# env: REUNIX_SVR4_WORK (scratch dir), REUNIX_SVR4_TFTP, REUNIX_SVR4_RAM (128)
set -eu

ROOT=$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="$ROOT/build-x86/svr4"
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-thread-stress}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-thread-stress}"
RAM="${REUNIX_SVR4_RAM:-128}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4725}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26655}"
RC=0

if [ ! -f "$OUT/w3threadstress" ]; then
    echo "building S4 thread/heap stress probe"
    mkdir -p "$OUT"
    REUNIX_SYSROOT="$ROOT/build-x86/sysroot-s4" \
        sh "$ROOT/tools/w3/i386-reunix-cc" -w -std=c11 -O2 \
        "$ROOT/os/user/cmd_w3_s4_thread_stress_test.c" -o "$OUT/w3threadstress"
    llvm-strip "$OUT/w3threadstress" 2>/dev/null || true
fi

mkdir -p "$WORK" "$TFTP"
log="$WORK/thread-stress.log"
REUNIX_LOGIN_TIMEOUT="${REUNIX_LOGIN_TIMEOUT:-400}" \
python3 "$ROOT/tests/sysv/w3-s4-probe.py" --tftp "$TFTP" --work "$WORK/guest" \
    --mon-port "$MON_PORT" --telnet-port "$TELNET_PORT" --ram "$RAM" \
    --upload "$OUT/w3threadstress=w3threadstress" \
    --command "ulimit -f 65536; ulimit -d unlimited; ulimit -v unlimited; ulimit -m unlimited; /w3threadstress; echo W3_S4_RC=\$?" \
    --expect "REUNIX_S4_THREAD_STRESS_OK" > "$log" 2>&1 || RC=1

check_marker() {
    if grep -Fq "$1" "$log"; then
        echo "PASS $2"
    else
        echo "FAIL $2" >&2
        RC=1
    fi
}

grep 'REUNIX_' "$log" || true
check_marker "REUNIX_S4_THREAD_STRESS slots=32" "slots-32"
check_marker "detached=200" "detached-200"
check_marker "joined=200" "joined-200"
check_marker "alive=3 active=4" "alive-threads"
check_marker "alias_check=ok" "heap-alias-check"
check_marker "REUNIX_S4_HEAP 64k_blocks=480" "heap-30mb"
check_marker "REUNIX_S4_THREAD_STRESS_OK" "thread-stress"
check_marker "W3_S4_RC=0" "guest-exit"
rm -f "$WORK/guest/ux-probe.qcow2"
exit "$RC"
