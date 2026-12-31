#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Build the MATE session autostart stack for AT&T SVR4.2 (UnixWare 1.0):
# mate-settings-daemon 1.28.0 (with libxklavier 5.4 and libmarco-private),
# the patched mate-session-manager 1.28.2 and the session components it
# autostarts (marco, mate-panel, caja) over the ReUnix GTK 3 sysroot.
#
# Upstream releases stay unmodified in the source tarballs; every ReUnix
# change is a documented patch under tools/sysv/mate/patches/<component>/.
#
# usage: tools/sysv/mate/build-mate-settings-daemon.sh [deps|session|settings-daemon|schemas|all]
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd)
MODE="${1:-all}"
WORK="${REUNIX_MATE_WORK:-$HOME/.capy/work/reunix-mate}"
SOURCES="${REUNIX_MATE_SOURCES:-$WORK/sources}"
DEPS_SOURCES="${REUNIX_MATE_DEPS_SOURCES:-$WORK/sources-deps}"
PREFIX="$ROOT/build-x86/mate-s4"
OUT="$ROOT/build-x86/svr4"
BUILD_MATE="$ROOT/tools/sysv/mate/build-mate.sh"
BUILD_DEPS="$ROOT/tools/sysv/mate/build-mate-deps.sh"
CROSS_CPPFLAGS="-I/opt/homebrew/opt/llvm/include"
SESSION_CPPFLAGS="$CROSS_CPPFLAGS -DREUNIX_MATE_NO_GDBUS -DREUNIX_MATE_NO_CHILD_WATCH -DREUNIX_MATE_PHASE_TIMEOUT=3"

mkdir -p "$WORK/work" "$OUT"

fetch_if_missing() {
    archive="$1"
    if [ ! -f "$DEPS_SOURCES/$archive" ] && [ ! -f "$SOURCES/$archive" ]; then
        sh "$ROOT/tools/sysv/mate/fetch-sources.sh"
    fi
}

ensure_svr4_sysroot() {
    # The SVR4 libc carries the fork() child-return fix that mate-session's
    # autostart spawn depends on; rebuild it when the shim changed.
    libc="$ROOT/build-x86/sysroot-s4/usr/lib/libc.a"
    if [ ! -f "$libc" ] || find "$ROOT/os/user/posix_shim.c" -newer "$libc" | grep -q .; then
        sh "$ROOT/tools/w3/build-svr4-sysroot.sh"
    fi
}

ensure_mate_menus() {
    # The shared build-mate.sh invokes mate-menus' configure without
    # --disable-introspection, which enables the typelib build when a host
    # g-ir-scanner exists. The ReUnix hook is a one-line addition of
    # --disable-introspection there; until it lands, force the extracted
    # configure to treat introspection as disabled.
    name=mate-menus-1.28.1
    dir="$WORK/work/$name"
    if [ ! -d "$dir" ]; then
        fetch_if_missing "$name.tar.xz"
        tar xJf "$SOURCES/$name.tar.xz" -C "$WORK/work"
    fi
    if [ -f "$dir/configure" ]; then
        sed -i.bak -e 's/^  found_introspection=yes$/  found_introspection=no/' "$dir/configure"
        rm -f "$dir/configure.bak"
    fi
}

ensure_deps() {
    # Stage the GTK 3 chain first on a clean tree: build-mate.sh's overlay
    # builds w3-s4 (GTK 3, expat, glib, ...) when missing and copies it into
    # the mate-s4 prefix so the dependency configure steps can find it.
    if [ ! -f "$ROOT/build-x86/w3-s4/usr/lib/libgtk-3.a" ] \
            || [ ! -f "$PREFIX/usr/lib/libgtk-3.a" ]; then
        sh "$BUILD_MATE" overlay
    fi
    # Same dependency gate as tools/sysv/mate/build-mate.sh: if any upstream
    # library is missing (e.g. a clean tree), build the whole dependency set
    # so libxml2, dbus-glib, libwnck, etc. are present before libxklavier.
    if [ ! -f "$PREFIX/usr/lib/libdbus-glib-1.a" ] || [ ! -f "$PREFIX/usr/lib/libwnck-3.a" ] \
            || [ ! -f "$PREFIX/usr/lib/libmateweather.a" ] || [ ! -f "$PREFIX/usr/lib/libxklavier.a" ] \
            || [ ! -f "$PREFIX/usr/lib/libmatekbd.a" ] \
            || [ ! -f "$PREFIX/usr/lib/libgtksourceview-4.a" ] \
            || [ ! -f "$PREFIX/usr/lib/libpeas-1.0.a" ]; then
        fetch_if_missing libxklavier-5.4.tar.bz2
        fetch_if_missing libmatekbd-1.28.0.tar.xz
        sh "$BUILD_DEPS" all
    fi
    if [ -f "$PREFIX/usr/bin/dbus-daemon" ]; then
        mkdir -p "$OUT"
        cp "$PREFIX/usr/bin/dbus-daemon" "$OUT/dbus-daemon"
        llvm-strip "$OUT/dbus-daemon" 2>/dev/null || true
    fi
}

install_marco_private() {
    archive="$WORK/work/marco-1.28.2-build/src/libmarco-private.a"
    if [ -f "$archive" ]; then
        cp "$archive" "$PREFIX/usr/lib/libmarco-private.a"
        mkdir -p "$PREFIX/usr/include/marco-1/marco-private"
        cp "$WORK/work/marco-1.28.2/src/core/"*.h "$PREFIX/usr/include/marco-1/marco-private/" 2>/dev/null || true
        cp "$WORK/work/marco-1.28.2/src/ui/"*.h "$PREFIX/usr/include/marco-1/marco-private/" 2>/dev/null || true
    fi
}

build_session() {
    ensure_svr4_sysroot
    ensure_deps
    ensure_mate_menus
    # Always build from a fresh extraction so a changed patch series applies.
    rm -rf "$WORK/work/mate-session-manager-1.28.2"
    CPPFLAGS="$SESSION_CPPFLAGS" sh "$BUILD_MATE" mate-session-manager
    install_marco_private
}

build_settings_daemon() {
    ensure_deps
    CPPFLAGS="$CROSS_CPPFLAGS" sh "$BUILD_MATE" mate-settings-daemon
}

build_schemas() {
    # Compile the GSettings schema bundle the MATE components read at startup:
    # mate-desktop, mate-session-manager, marco, mate-panel, caja and
    # mate-settings-daemon (GSETTINGS_BACKEND=memory, dconf absent).
    name="$WORK/work/schemas-all"
    mkdir -p "$name"
    rm -f "$name"/*.gschema.xml
    for a in marco-1.28.2 mate-panel-1.28.8 caja-1.28.1 mate-settings-daemon-1.28.0 mate-session-manager-1.28.2; do
        if [ ! -d "$WORK/work/$a" ]; then
            fetch_if_missing "$a.tar.xz"
            tar xJf "$SOURCES/$a.tar.xz" -C "$WORK/work"
        fi
    done
    cp "$WORK/work/mate-desktop-1.28.3/schemas/"*.gschema.xml "$name/" 2>/dev/null || true
    for f in "$WORK/work/mate-session-manager-1.28.2/data/org.mate.session.gschema.xml.in"              "$WORK/work/mate-settings-daemon-1.28.0/data/"*.gschema.xml.in; do
        cp "$f" "$name/$(basename "$f" .in)"
    done
    cp "$WORK/work/marco-1.28.2/src/"*.gschema.xml "$name/" 2>/dev/null || true
    for comp in mate-panel-1.28.8 caja-1.28.1; do
        find "$WORK/work/$comp" -name '*.gschema.xml' -o -name '*.gschema.xml.in' | while read -r f; do
            cp "$f" "$name/$(basename "$f" .in)"
        done
    done
    # mate-panel's object/toplevel schemas reference GSettings enum ids that
    # glib-mkenums generates from panel-enums-gsettings.h.
    for f in "$name"/*.gschema.xml; do
        sed 's/@GETTEXT_PACKAGE@/mate-panel/g' "$f" > "$f.tmp" && mv "$f.tmp" "$f"
    done
    glib-mkenums --comments '<!-- @comment@ -->' --fhead '<schemalist>' \
        --vhead "  <@type@ id='org.mate.panel.@EnumName@'>" \
        --vprod "    <value nick='@valuenick@' value='@valuenum@'/>" \
        --vtail '  </@type@>' --ftail '</schemalist>' \
        "$WORK/work/mate-panel-1.28.8/mate-panel/panel-enums-gsettings.h" \
        > "$name/org.mate.panel.enums.xml"
    glib-compile-schemas "$name"
    cp "$name/gschemas.compiled" "$OUT/gschemas.compiled"
    echo "built GSettings schema bundle ($OUT/gschemas.compiled)"
}

build_components() {
    ensure_svr4_sysroot
    ensure_deps
    ensure_mate_menus
    CPPFLAGS="$SESSION_CPPFLAGS" sh "$BUILD_MATE" marco
    install_marco_private
    CPPFLAGS="$SESSION_CPPFLAGS" sh "$BUILD_MATE" mate-session-manager
    CPPFLAGS="$SESSION_CPPFLAGS" sh "$BUILD_MATE" mate-panel
    CPPFLAGS="$CROSS_CPPFLAGS" sh "$BUILD_MATE" mate-settings-daemon
    CPPFLAGS="$CROSS_CPPFLAGS" sh "$BUILD_MATE" caja
    build_schemas
}

case "$MODE" in
    deps) ensure_deps ;;
    session) build_session ;;
    settings-daemon) build_settings_daemon ;;
    schemas) build_schemas ;;
    all) build_components ;;
    *) echo "unknown mode: $MODE" >&2; exit 2 ;;
esac
