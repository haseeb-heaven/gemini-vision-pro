#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Run the user-space thread layer probes (raw pthread, emulated _Thread_local
# TLS, and real GLib g_thread_new / GPrivate / GThreadPool / GTask) inside a
# private UnixWare 1.0 (SVR4.2) guest under the 64 MiB cap.
#
# env: REUNIX_SVR4_WORK (scratch dir), REUNIX_SVR4_TFTP, REUNIX_SVR4_RAM (64)
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="$ROOT/build-x86/svr4"
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-glib-threads}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-glib-threads}"
RAM="${REUNIX_SVR4_RAM:-64}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4718}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26648}"
RC=0

if [ ! -f "$OUT/w3glibthreads" ] || [ ! -f "$OUT/w3tlstest" ] || [ ! -f "$OUT/w3threads" ]; then
    echo "building S4 GLib chain and thread probes"
    mkdir -p "$OUT"
    sh "$ROOT/tools/w3/build-svr4-chain.sh" all > "$OUT/glib-threads-build.log" 2>&1 || {
        echo "FAIL build: see $OUT/glib-threads-build.log" >&2
        exit 1
    }
fi

mkdir -p "$WORK" "$TFTP"
log="$WORK/glib-threads.log"
REUNIX_LOGIN_TIMEOUT="${REUNIX_LOGIN_TIMEOUT:-400}" \
python3 "$ROOT/tests/sysv/w3-s4-probe.py" --tftp "$TFTP" --work "$WORK/guest" \
    --mon-port "$MON_PORT" --telnet-port "$TELNET_PORT" --ram "$RAM" \
    --upload "$OUT/w3threads=w3threads" \
    --upload "$OUT/w3tlstest=w3tlstest" \
    --upload "$OUT/w3glibthreads=w3glibthreads" \
    --command "/w3threads; /w3tlstest; /w3glibthreads; echo W3_S4_RC=\$?" \
    --expect "W3_S4_RC=0" > "$log" 2>&1 || RC=1

check_marker() {
    if grep -Fq "$1" "$log"; then
        echo "PASS $2"
    else
        echo "FAIL $2" >&2
        RC=1
    fi
}

grep 'REUNIX_' "$log" || true
check_marker "REUNIX_S4_THREADS_OK" "raw-pthread"
check_marker "REUNIX_S4_TLS_OK" "emutls-thread-local"
check_marker "REUNIX_GLIB_THREADS_OK" "glib-threads"
check_marker "W3_S4_RC=0" "guest-exit"
rm -f "$WORK/guest/ux-probe.qcow2"
exit "$RC"
