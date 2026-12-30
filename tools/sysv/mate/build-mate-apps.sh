#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Cross-build the ReUnix MATE hybrid app wrappers (UNote, UDrive,
# UCalculator, UTerminal, UFiles, UEditor) for AT&T SVR4.2 / UnixWare 1.0.
#
# usage: sh tools/sysv/mate/build-mate-apps.sh
#
# Outputs:
#   $REUNIX_SVR4_OUT/<exact app name>            wrapper binaries
#   $REUNIX_SVR4_OUT/applications/*.desktop      HYBRID / ORIGINAL / MODERN entries
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd)
OUT="${REUNIX_SVR4_OUT:-$ROOT/build-x86/svr4}"
PREFIX="${REUNIX_W3_PREFIX:-$ROOT/build-x86/mate-s4}"
SYSROOT="${REUNIX_SYSROOT:-$ROOT/build-x86/sysroot-s4}"
CC="${REUNIX_MATE_APPS_CC:-$ROOT/tools/w3/i386-reunix-cc}"
PKGCONF="$ROOT/tools/w3/i386-reunix-pkg-config"
SRC="$ROOT/tools/sysv/mate/apps/mate-apps.c"
DESKTOP="$ROOT/tools/sysv/mate/apps/desktop"

[ -x "$CC" ] || {
    echo "FAIL: cross compiler not found: $CC" >&2
    exit 1
}
mkdir -p "$OUT" "$OUT/applications"

DEFS=""
GTK_LIBS=""
if [ -x "$PKGCONF" ] && \
   REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$SYSROOT" \
       "$PKGCONF" --exists gtk+-3.0 2>/dev/null; then
    GTK_CFLAGS=$(REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$SYSROOT" \
        "$PKGCONF" --cflags gtk+-3.0)
    GTK_LIBS=$(REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$SYSROOT" \
        "$PKGCONF" --libs gtk+-3.0)
    DEFS="-DREUNIX_HAVE_GTK -DGLIB_VERSION_2_84=0x028400 $GTK_CFLAGS"
else
    echo "WARN: gtk+-3.0 not staged; building CLI-only wrappers" >&2
fi

for spec in UNote:UNOTE UDrive:UDRIVE UCalculator:UCALCULATOR \
            UTerminal:UTERMINAL UFiles:UFILES UEditor:UEDITOR; do
    name=${spec%%:*}
    def=${spec##*:}
    # shellcheck disable=SC2086
    "$CC" -w -std=c11 -O2 $DEFS -DMATE_APP_$def "$SRC" \
        -o "$OUT/$name" $GTK_LIBS
    echo "built $OUT/$name"
done

mkdir -p "$OUT/applications"
for f in "$DESKTOP"/*.desktop; do
    cp "$f" "$OUT/applications/$(basename "$f")"
done
echo "staged $(ls "$OUT/applications"/*.desktop | wc -l | tr -d ' ') desktop entries"
