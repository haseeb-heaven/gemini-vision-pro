#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Run the upstream MATE desktop library probe in a private UnixWare 1.0
# (AT&T SVR4.2) guest.  The probe links the real upstream libmate-desktop
# 1.28.3 static archive built by tools/sysv/mate/build-mate.sh over the
# ReUnix 32-bit x86 sysroot and GTK 3 chain (issue #573).
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="$ROOT/build-x86/svr4"
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-mate}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-mate}"
PARTS="$WORK/parts"
RAM="${REUNIX_SVR4_RAM:-96}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4751}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26691}"
log="$WORK/mate.log"
RC=0

if [ ! -f "$OUT/mate-probe" ]; then
    echo "FAIL mate-probe: $OUT/mate-probe not built (run tools/sysv/mate/build-mate.sh all)" >&2
    exit 1
fi

mkdir -p "$WORK" "$TFTP"
rm -rf "$PARTS"
mkdir -p "$PARTS"
# UnixWare's root filesystem caps a file at 8 MiB; split the static probe and
# reassemble it inside the guest.
split -b 6000000 "$OUT/mate-probe" "$PARTS/mate-probe.part"
cat > "$PARTS/run-mate.sh" <<'RUNEOF'
cat /mate-probe.part* > /mate-probe
chmod +x /mate-probe
/mate-probe
echo W3_S4_RC=$?
RUNEOF

set -- --upload "$PARTS/run-mate.sh=run-mate.sh"
for part in "$PARTS"/mate-probe.part*; do
    set -- "$@" --upload "$part=$(basename "$part")"
done

export REUNIX_LOGIN_TIMEOUT="${REUNIX_LOGIN_TIMEOUT:-400}"
if python3 "$ROOT/tests/sysv/w3-s4-probe.py" --tftp "$TFTP" --work "$WORK/guest" \
        --mon-port "$MON_PORT" --telnet-port "$TELNET_PORT" --ram "$RAM" \
        "$@" --command "sh /run-mate.sh" --expect W3_S4_RC=0 > "$log" 2>&1; then
    :
else
    RC=1
fi

check_marker() {
    if grep -Eq "$1" "$log"; then
        echo "PASS $2"
    else
        echo "FAIL $2" >&2
        RC=1
    fi
}

check_marker 'REUNIX_MATE_DESKTOP_ITEM name=ReUnix Mate Probe exec=/bin/true type=2' REUNIX_MATE_DESKTOP_ITEM
check_marker 'REUNIX_MATE_DESKTOP_RC=0' REUNIX_MATE_DESKTOP_RC
check_marker 'REUNIX_MATE_DESKTOP_OK' REUNIX_MATE_DESKTOP_OK
check_marker 'W3_S4_RC=0' W3_S4_RC=0

if [ "$RC" != 0 ]; then
    tail -20 "$log" >&2
fi
exit "$RC"
