#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Run the Xlib surface + libc regression probe (save-set, grabs, XWindowEvent,
# regions, fonts, GC queries, RandR helpers, malloc wrappers, select/clock)
# against the ReUnix X11 server inside a private UnixWare 1.0 guest.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="$ROOT/build-x86/svr4"
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-x11-surface}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-x11-surface}"
RAM="${REUNIX_SVR4_RAM:-96}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4751}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26691}"
log="$WORK/x11-surface.log"

for f in Xorg x11surface; do
    if [ ! -f "$OUT/$f" ]; then
        echo "FAIL $f: $OUT/$f not built (run tools/w3/build-svr4-x11.sh)" >&2
        exit 1
    fi
done

mkdir -p "$WORK" "$TFTP"
RC=0
if python3 "$ROOT/tests/sysv/w3-s4-probe.py" --tftp "$TFTP" --work "$WORK/guest" \
        --mon-port "$MON_PORT" --telnet-port "$TELNET_PORT" --ram "$RAM" \
        --upload "$OUT/Xorg=Xorg" --upload "$OUT/x11surface=x11surface" \
        --command "/Xorg > /tmp/xorg.log 2>&1 & sleep 1; /x11surface; echo W3_S4_RC=\$?" \
        --expect REUNIX_X11_SURFACE_RC=0 > "$log" 2>&1; then
    :
else
    RC=1
fi

if grep -q 'REUNIX_X11_SURFACE_FAIL' "$log"; then
    grep 'REUNIX_X11_SURFACE_FAIL' "$log" >&2
    RC=1
fi
if [ "$RC" = 0 ]; then
    grep -E 'REUNIX_X11_SURFACE_|W3_S4_RC' "$log" | tail -40
    echo "PASS x11-surface"
else
    tail -30 "$log" >&2
    echo "FAIL x11-surface" >&2
fi
exit "$RC"
