#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Run the W3 SVR4.2 GTK-chain probes (FreeType, Fontconfig, pixman, Cairo,
# gdk-pixbuf, ATK, user-space threads) in a private UnixWare 1.0 guest under
# the 64 MiB cap and require each marker.
#
# env: REUNIX_SVR4_WORK (scratch dir), REUNIX_SVR4_TFTP, REUNIX_SVR4_RAM (64)
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="$ROOT/build-x86/svr4"
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-gtk-chain}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-gtk-chain}"
RAM="${REUNIX_SVR4_RAM:-64}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4705}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26635}"
RC=0

run_one() {
    name="$1"; bin="$2"; marker="$3"
    if [ ! -f "$OUT/$bin" ]; then
        echo "FAIL $name: $OUT/$bin not built (run tools/w3/build-svr4-gtk.sh all)" >&2
        return 1
    fi
    log="$WORK/$name.log"
    mkdir -p "$TFTP"
    if python3 "$ROOT/tests/sysv/w3-s4-probe.py" --tftp "$TFTP" --work "$WORK/guest-$name" \
            --mon-port "$MON_PORT" --telnet-port "$TELNET_PORT" --ram "$RAM" \
            --upload "$OUT/$bin=$bin" --command "/$bin; echo W3_S4_RC=\$?" \
            --expect "$marker" > "$log" 2>&1; then
        grep -E 'REUNIX_|W3_S4_RC' "$log"
        echo "PASS $name"
    else
        echo "FAIL $name" >&2
        tail -5 "$log" >&2
        return 1
    fi
}

mkdir -p "$WORK"
run_one freetype_fontconfig_pixman_cairo w3gtkchain REUNIX_W3_CHAIN_OK || RC=1
run_one threads w3threads REUNIX_S4_THREADS_OK || RC=1
run_one gdk_pixbuf_atk w3gtktoolkit REUNIX_W3_TOOLKIT_OK || RC=1
exit "$RC"
