#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Build the symbolised minimal GDBus probe for AT&T SVR4.2 (UnixWare 1.0) and
# run it in a private UnixWare 1.0 guest.  g_bus_get_sync() previously
# segfaulted in g_get_worker_context after the S4 sigprocmask wrapper let the
# kernel copy a 16-byte sigset over the caller's saved registers.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="$ROOT/build-x86/svr4"
W3="$ROOT/build-x86/w3-s4"
WORK="${REUNIX_SVR4_WORK:-$OUT/guest-gdbus-probe}"
TFTP="${REUNIX_SVR4_TFTP:-$OUT/tftp-gdbus-probe}"
RAM="${REUNIX_SVR4_RAM:-320}"
MON_PORT="${REUNIX_SVR4_MON_PORT:-4711}"
TELNET_PORT="${REUNIX_SVR4_TELNET_PORT:-26721}"
PROBE="$OUT/gdbus-probe"
log="$WORK/gdbus-probe.log"
RC=0

if [ ! -f "$ROOT/build-x86/sysroot-s4/usr/lib/crt0.o" ] || \
        [ ! -f "$W3/upstream/glib-2.74.7/build-i386/gio/libgio-2.0.a" ]; then
    sh "$ROOT/tools/w3/build-svr4-chain.sh" all > "$OUT/gdbus-probe-build.log" 2>&1 || {
        cat "$OUT/gdbus-probe-build.log" >&2
        exit 1
    }
fi

G="$W3/upstream/glib-2.74.7"
B="$G/build-i386"
if [ ! -f "$B/gio/libgio-2.0.a" ]; then
    echo "FAIL gdbus-probe: $B/gio/libgio-2.0.a missing" >&2
    exit 1
fi

export REUNIX_SYSROOT="$ROOT/build-x86/sysroot-s4"
export REUNIX_W3_PREFIX="$W3"
mkdir -p "$OUT" "$WORK" "$TFTP"
"$ROOT/tools/w3/i386-reunix-cc" -g -fno-omit-frame-pointer \
    -o "$PROBE" "$ROOT/tests/sysv/gdbus-probe.c" \
    -I"$G" -I"$B" -I"$G/glib" -I"$B/glib" -I"$G/gobject" -I"$B/gobject" \
    -I"$G/gio" -I"$B/gio" -I"$G/gmodule" -I"$B/gmodule" \
    -I"$G/subprojects/proxy-libintl" \
    "$B/gio/libgio-2.0.a" "$B/gobject/libgobject-2.0.a" \
    "$B/gmodule/libgmodule-2.0.a" "$B/glib/libglib-2.0.a" \
    "$B/gio/xdgmime/libxdgmime.a" \
    "$B/subprojects/pcre2-10.40/libpcre2-8.a" \
    "$B/subprojects/proxy-libintl/libintl.a" \
    "$B/glib/libcharset/libcharset.a" "$B/glib/gnulib/libgnulib.a" \
    "$W3/usr/lib/libffi.a" "$W3/usr/lib/libz.a"

cp "$PROBE" "$TFTP/probe"
export REUNIX_PROBE_RAW=1
export REUNIX_LOGIN_TIMEOUT="${REUNIX_LOGIN_TIMEOUT:-400}"
if ! python3 "$ROOT/tests/sysv/w3-s4-probe.py" --tftp "$TFTP" --work "$WORK/guest" \
        --mon-port "$MON_PORT" --telnet-port "$TELNET_PORT" --ram "$RAM" \
        --upload "$PROBE=probe" --command "/probe; echo W3_S4_RC=\$?" \
        --expect "REUNIX_GDBUS_PROBE_DONE" > "$log" 2>&1; then
    RC=1
fi

check_marker() {
    if grep -Eq "(^|[^A-Za-z0-9_])$1([^A-Za-z0-9_]|$)" "$log"; then
        echo "PASS $2"
    else
        echo "FAIL $2" >&2
        RC=1
    fi
}

check_marker 'REUNIX_GDBUS_PROBE_START' REUNIX_GDBUS_PROBE_START
check_marker 'REUNIX_GDBUS_PROBE_DONE' REUNIX_GDBUS_PROBE_DONE
check_marker 'W3_S4_RC=0' W3_S4_RC=0
if grep -q 'REUNIX_GDBUS_SIGNAL' "$log"; then
    echo "FAIL gdbus-probe: guest crashed" >&2
    RC=1
fi
if [ "$RC" != 0 ]; then
    tail -40 "$log" >&2
fi
exit "$RC"
