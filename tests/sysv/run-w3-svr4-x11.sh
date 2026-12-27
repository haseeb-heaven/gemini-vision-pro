#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Run the S4 user-space STREAMS/TLI socket and RENDER-capable X11 server tests
# in a private UnixWare 1.0 guest under the 64 MiB cap.
#
# env: REUNIX_SVR4_WORK, REUNIX_SVR4_TFTP, REUNIX_SVR4_RAM, REUNIX_SVR4_MON_PORT,
#      REUNIX_SVR4_TELNET_PORT
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="$ROOT/build-x86/svr4"
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-x11}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-x11}"
RAM="${REUNIX_SVR4_RAM:-64}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4716}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26646}"
RC=0

run_guest() {
    name="$1"; shift
    log="$WORK/$name.log"
    mkdir -p "$TFTP"
    if "$@" > "$log" 2>&1; then
        echo "PASS $name"
    else
        echo "FAIL $name" >&2
        tail -8 "$log" >&2
        return 1
    fi
}

mkdir -p "$WORK"
run_guest tli_sockets python3 "$ROOT/tests/sysv/w3-s4-probe.py" \
    --tftp "$TFTP" --work "$WORK/guest-tli" --mon-port "$MON_PORT" \
    --telnet-port "$TELNET_PORT" --ram "$RAM" \
    --upload "$OUT/w3s4sockd=w3s4sockd" --upload "$OUT/w3s4sockc=w3s4sockc" \
    --command "/w3s4sockd & sleep 1; /w3s4sockc; echo W3_S4_RC=\$?" \
    --expect W3CLI_OK || RC=1
run_guest x11_render python3 "$ROOT/tests/sysv/w3-s4-probe.py" \
    --tftp "$TFTP" --work "$WORK/guest-x11" --mon-port "$((MON_PORT + 1))" \
    --telnet-port "$((TELNET_PORT + 1))" --ram "$RAM" \
    --upload "$OUT/Xorg=Xorg" --upload "$OUT/x11wire=x11wire" \
    --command "/Xorg > /tmp/xorg.log 2>&1 & sleep 1; /x11wire; echo W3_S4_RC=\$?" \
    --expect REUNIX_X11_WIRE_OK || RC=1
exit "$RC"
