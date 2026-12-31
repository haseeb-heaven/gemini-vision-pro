#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Cross-build the upstream W3 dependency chain for AT&T System V Release 4.2
# (UnixWare 1.0): S4 sysroot, zlib 1.3.1, libffi 3.4.6, GLib 2.74.7 + GObject +
# GIO, and the three guest probes under build-x86/svr4/.
#
# usage: tools/w3/build-svr4-chain.sh [zlib|libffi|glib|all]
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
MODE="${1:-all}"
export REUNIX_SYSROOT="$ROOT/build-x86/sysroot-s4"
export REUNIX_W3_PREFIX="$ROOT/build-x86/w3-s4"
export REUNIX_W3_WORK="$ROOT/build-x86/w3-s4/upstream"

sh "$ROOT/tools/w3/build-svr4-sysroot.sh" > /dev/null

case "$MODE" in
    zlib|libffi|glib|all) sh "$ROOT/tools/w3/build-deps.sh" "$MODE" ;;
    *) echo "usage: $0 [zlib|libffi|glib|all]" >&2; exit 2 ;;
esac

G="$REUNIX_W3_WORK/glib-2.74.7"
B="$G/build-i386"
if [ "$MODE" = all ] || [ "$MODE" = glib ]; then
    PYTHONPATH="$REUNIX_W3_WORK/pyshim" ninja -C "$B" \
        gio/libgio-2.0.a gmodule/libgmodule-2.0.a gio/xdgmime/libxdgmime.a \
        subprojects/pcre2-10.40/libpcre2-8.a subprojects/proxy-libintl/libintl.a \
        glib/libcharset/libcharset.a glib/gnulib/libgnulib.a > /dev/null
fi

OUT="$ROOT/build-x86/svr4"
CC="$ROOT/tools/w3/i386-reunix-cc"
mkdir -p "$OUT"
if [ -f "$REUNIX_W3_PREFIX/usr/lib/libz.a" ]; then
    "$CC" -o "$OUT/w3zlib" "$ROOT/os/user/cmd_w3_zlib_test.c" -lz
    llvm-strip "$OUT/w3zlib"
fi
if [ -f "$B/glib/libglib-2.0.a" ] && [ -f "$B/gobject/libgobject-2.0.a" ]; then
    "$CC" -o "$OUT/w3glib" "$ROOT/os/user/cmd_w3_glib_test.c" \
        -I"$G" -I"$B" -I"$G/glib" -I"$B/glib" -I"$G/gobject" -I"$B/gobject" \
        "$B/gobject/libgobject-2.0.a" "$B/glib/libglib-2.0.a" \
        "$B/subprojects/pcre2-10.40/libpcre2-8.a" "$B/subprojects/proxy-libintl/libintl.a" \
        "$B/glib/libcharset/libcharset.a" "$B/glib/gnulib/libgnulib.a" \
        "$REUNIX_W3_PREFIX/usr/lib/libffi.a"
    llvm-strip "$OUT/w3glib"
fi
if [ -f "$B/gio/libgio-2.0.a" ]; then
    "$CC" -o "$OUT/w3gio" "$ROOT/os/user/cmd_w3_gio_test.c" \
        -I"$G" -I"$B" -I"$G/glib" -I"$B/glib" -I"$G/gobject" -I"$B/gobject" \
        -I"$G/gio" -I"$B/gio" -I"$G/gmodule" -I"$B/gmodule" -I"$G/subprojects/proxy-libintl" \
        "$B/gio/libgio-2.0.a" "$B/gobject/libgobject-2.0.a" "$B/gmodule/libgmodule-2.0.a" \
        "$B/glib/libglib-2.0.a" "$B/gio/xdgmime/libxdgmime.a" \
        "$B/subprojects/pcre2-10.40/libpcre2-8.a" "$B/subprojects/proxy-libintl/libintl.a" \
        "$B/glib/libcharset/libcharset.a" "$B/glib/gnulib/libgnulib.a" \
        "$REUNIX_W3_PREFIX/usr/lib/libffi.a" "$REUNIX_W3_PREFIX/usr/lib/libz.a"
    llvm-strip "$OUT/w3gio"
    "$CC" -o "$OUT/w3glibthreads" "$ROOT/os/user/cmd_w3_s4_glib_threads_test.c" \
        -I"$G" -I"$B" -I"$G/glib" -I"$B/glib" -I"$G/gobject" -I"$B/gobject" \
        -I"$G/gio" -I"$B/gio" -I"$G/gmodule" -I"$B/gmodule" -I"$G/subprojects/proxy-libintl" \
        "$B/gio/libgio-2.0.a" "$B/gobject/libgobject-2.0.a" "$B/gmodule/libgmodule-2.0.a" \
        "$B/glib/libglib-2.0.a" "$B/gio/xdgmime/libxdgmime.a" \
        "$B/subprojects/pcre2-10.40/libpcre2-8.a" "$B/subprojects/proxy-libintl/libintl.a" \
        "$B/glib/libcharset/libcharset.a" "$B/glib/gnulib/libgnulib.a" \
        "$REUNIX_W3_PREFIX/usr/lib/libffi.a" "$REUNIX_W3_PREFIX/usr/lib/libz.a"
    llvm-strip "$OUT/w3glibthreads"
fi
"$CC" -o "$OUT/w3tlstest" "$ROOT/os/user/cmd_w3_s4_tls_test.c"
llvm-strip "$OUT/w3tlstest"
"$CC" -o "$OUT/w3threads" "$ROOT/os/user/cmd_w3_s4threads_test.c"
llvm-strip "$OUT/w3threads"
"$CC" -o "$OUT/w3threadstress" "$ROOT/os/user/cmd_w3_s4_thread_stress_test.c"
llvm-strip "$OUT/w3threadstress"
ls -la "$OUT"/w3zlib "$OUT"/w3glib "$OUT"/w3gio "$OUT"/w3glibthreads "$OUT"/w3tlstest "$OUT"/w3threads "$OUT"/w3threadstress 2>/dev/null
