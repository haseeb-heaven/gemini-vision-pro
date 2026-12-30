#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Build the upstream libraries the MATE session stack needs on AT&T SVR4.2
# (UnixWare 1.0) over the ReUnix GTK 3 sysroot (issue #573).
#
# Usage:
#   sh tools/sysv/mate/build-mate-deps.sh all
#   sh tools/sysv/mate/build-mate-deps.sh <name>
#
# Every upstream tarball is pinned in tools/sysv/mate/sources-deps.sha256.
# The script stages into build-x86/mate-s4/usr (the MATE overlay prefix).
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd)
MODE="${1:-all}"
WORK="${REUNIX_MATE_WORK:-$HOME/.capy/work/reunix-mate}"
SOURCES="${REUNIX_MATE_DEPS_SOURCES:-$WORK/sources-deps}"
DEPS_WORK="$WORK/dep-work"
PREFIX="$ROOT/build-x86/mate-s4"
SYSROOT="$ROOT/build-x86/sysroot-s4"
CC="$ROOT/tools/w3/i386-reunix-cc"
PKG_CONFIG="$ROOT/tools/w3/i386-reunix-pkg-config"
PATCHDIR="$ROOT/tools/sysv/mate/patches"

export LDFLAGS="-L/opt/homebrew/opt/llvm/lib"
export CPPFLAGS="-I/opt/homebrew/opt/llvm/include"
export CC AR=llvm-ar RANLIB=llvm-ranlib PKG_CONFIG
export PKG_CONFIG_PATH="$PREFIX/usr/lib/pkgconfig:$PREFIX/usr/share/pkgconfig:$SYSROOT/usr/lib/pkgconfig:$SYSROOT/usr/share/pkgconfig"
export REUNIX_W3_PREFIX="$PREFIX"
export REUNIX_SYSROOT="$SYSROOT"
export ITSTOOL=true XMLLINT=true

mkdir -p "$WORK" "$DEPS_WORK" "$PREFIX/usr/lib/pkgconfig" "$PREFIX/usr/include"
if [ ! -f "$SOURCES/dbus-1.14.10.tar.xz" ] && [ ! -f "$SOURCES/libxml2-2.12.5.tar.xz" ]; then
    sh "$ROOT/tools/sysv/mate/fetch-sources.sh"
fi

extract_dir() {
    name="$1"
    archive="$2"
    dest="$DEPS_WORK/$name"
    if [ ! -d "$dest" ]; then
        mkdir -p "$dest"
        case "$archive" in
            *.tar.xz) tar xJf "$SOURCES/$archive" -C "$DEPS_WORK" ;;
            *.tar.gz) tar xzf "$SOURCES/$archive" -C "$DEPS_WORK" ;;
            *.tar.bz2) tar xjf "$SOURCES/$archive" -C "$DEPS_WORK" ;;
            *.zip) unzip -q "$SOURCES/$archive" -d "$DEPS_WORK" ;;
            *) echo "unsupported archive $archive" >&2; exit 1 ;;
        esac
    fi
}

apply_patches() {
    comp="$1"
    dir="$2"
    [ -d "$PATCHDIR/$comp" ] || return 0
    for p in "$PATCHDIR/$comp"/*.patch; do
        [ -f "$p" ] || continue
        if patch -d "$dir" -p1 --forward --dry-run -s < "$p" > /dev/null 2>&1; then
            patch -d "$dir" -p1 --forward -s < "$p"
            echo "applied $(basename "$p")"
        elif patch -d "$dir" -p1 --reverse --dry-run -s < "$p" > /dev/null 2>&1; then
            echo "already applied $(basename "$p")"
        else
            echo "FAIL patch $(basename "$p") does not apply to $comp" >&2
            exit 1
        fi
    done
}

write_cross() {
    cat > "$DEPS_WORK/cross.txt" <<EOF
[binaries]
c = '${CC}'
cpp = '${ROOT}/tools/w3/i386-reunix-cxx'
ar = 'llvm-ar'
strip = 'llvm-strip'
pkg-config = '${PKG_CONFIG}'

[host_machine]
system = 'reunix'
cpu_family = 'x86'
cpu = 'i386'
endian = 'little'

[properties]
needs_exe_wrapper = true

[built-in options]
c_args = ['-Os', '-ffunction-sections', '-fdata-sections', '-fno-asynchronous-unwind-tables', '-fno-unwind-tables', '-DGLIB_VERSION_2_84=0x025400']
cpp_args = ['-Os', '-ffunction-sections', '-fdata-sections', '-DGLIB_VERSION_2_84=0x025400']
EOF
}

autotools_build() {
    dir="$1"
    shift
    (cd "$dir" && ./configure --host=i386-pc-sysv4 --prefix=/usr "$@" > configure.log 2>&1 \
        && make -j4 > build.log 2>&1 \
        && make install DESTDIR="$PREFIX" > install.log 2>&1)
}

build_xorgproto() {
    extract_dir xorgproto-2024.1 xorgproto-2024.1.tar.xz
    dir="$DEPS_WORK/xorgproto-2024.1"
    stage="$DEPS_WORK/xorgproto-stage"
    rm -rf "$stage"
    (cd "$dir" && ./configure --host=i386-pc-sysv4 --prefix=/usr > configure.log 2>&1 \
        && make -j4 > build.log 2>&1 \
        && make install DESTDIR="$stage" > install.log 2>&1)
    # Keep the proto headers out of the component prefix: ReUnix ships its own
    # X11 headers in the S4 sysroot and the upstream X.h/extension headers would
    # shadow them. Only the xorg-macros metadata is needed by the libraries.
    for pcdir in "$stage/usr/lib/pkgconfig" "$stage/usr/share/pkgconfig"; do
        [ -d "$pcdir" ] && cp "$pcdir/"*.pc "$PREFIX/usr/lib/pkgconfig/"
    done
    # ReUnix ships its own X11 headers in the S4 sysroot; install only the
    # handful of upstream proto headers the sysroot does not already provide,
    # so X.h and the patched extension headers are never shadowed.
    (cd "$stage/usr/include" && find . -type f) | while read -r rel; do
        rel=${rel#./}
        if [ ! -e "$SYSROOT/usr/include/$rel" ]; then
            mkdir -p "$PREFIX/usr/include/$(dirname "$rel")"
            cp "$stage/usr/include/$rel" "$PREFIX/usr/include/$rel"
        fi
    done
    if [ -f "$stage/usr/share/aclocal/xorg-macros.m4" ]; then
        mkdir -p "$PREFIX/usr/share/aclocal"
        cp "$stage/usr/share/aclocal/xorg-macros.m4" "$PREFIX/usr/share/aclocal/"
    fi
}

build_xtrans() {
    extract_dir xtrans-1.5.2 xtrans-1.5.2.tar.xz
    autotools_build "$DEPS_WORK/xtrans-1.5.2" --datadir=/usr/share
}

build_libXau() {
    extract_dir libXau-1.0.11 libXau-1.0.11.tar.xz
    autotools_build "$DEPS_WORK/libXau-1.0.11" --disable-shared --enable-static --disable-nls
}

build_libICE() {
    extract_dir libICE-1.1.1 libICE-1.1.1.tar.xz
    apply_patches libICE "$DEPS_WORK/libICE-1.1.1"
    autotools_build "$DEPS_WORK/libICE-1.1.1" --disable-shared --enable-static --disable-nls \
        --without-libbsd --disable-local-transport --disable-tcp-transport
}

build_libSM() {
    extract_dir libSM-1.2.4 libSM-1.2.4.tar.xz
    autotools_build "$DEPS_WORK/libSM-1.2.4" --disable-shared --enable-static --disable-nls
}

build_libxml2() {
    extract_dir libxml2-2.12.5 libxml2-2.12.5.tar.xz
    autotools_build "$DEPS_WORK/libxml2-2.12.5" --disable-shared --enable-static \
        --without-python --without-lzma --without-icu --without-readline --with-zlib
}

build_sqlite() {
    extract_dir sqlite-amalgamation-3450100 sqlite-amalgamation-3450100.zip
    src="$DEPS_WORK/sqlite-amalgamation-3450100"
    "$CC" -Os -DSQLITE_THREADSAFE=1 -DSQLITE_OMIT_LOAD_EXTENSION -c "$src/sqlite3.c" -o "$DEPS_WORK/sqlite3.o"
    llvm-ar rcs "$PREFIX/usr/lib/libsqlite3.a" "$DEPS_WORK/sqlite3.o"
    cp "$src/sqlite3.h" "$src/sqlite3ext.h" "$PREFIX/usr/include/"
    cat > "$PREFIX/usr/lib/pkgconfig/sqlite3.pc" <<'EOF'
prefix=/usr
libdir=${prefix}/lib
includedir=${prefix}/include
Name: SQLite
Description: SQL database engine
Version: 3.45.1
Libs: -L${libdir} -lsqlite3 -lpthread
Cflags: -I${includedir}
EOF
}

build_dbus() {
    extract_dir dbus-1.14.10 dbus-1.14.10.tar.xz
    dir="$DEPS_WORK/dbus-1.14.10"
    apply_patches dbus "$dir"
    (cd "$dir" && ./configure --host=i386-pc-sysv4 --prefix=/usr \
        --disable-shared --enable-static --disable-nls \
        --disable-doxygen-docs --disable-xml-docs --disable-tests \
        --disable-systemd --disable-selinux --disable-apparmor --disable-libaudit \
        --disable-console-owner-file --disable-launchd --disable-x11-autolaunch \
        --with-session-socket-dir=/tmp --with-system-pid-file=/var/run/dbus.pid \
        --with-system-socket=/var/run/dbus/system_bus_socket \
        > configure.log 2>&1 \
        && cp dbus/*.h "$SYSROOT/usr/include/dbus/" \
        && make -j4 > build.log 2>&1 \
        && make install DESTDIR="$PREFIX" > install.log 2>&1)
    mkdir -p "$ROOT/build-x86/svr4"
    for dbusbin in dbus-daemon dbus-send dbus-launch; do
        if [ -f "$PREFIX/usr/bin/$dbusbin" ]; then
            cp "$PREFIX/usr/bin/$dbusbin" "$ROOT/build-x86/svr4/$dbusbin"
            llvm-strip "$ROOT/build-x86/svr4/$dbusbin" 2>/dev/null || true
        fi
    done
}

build_dbus_glib() {
    extract_dir dbus-glib-0.112 dbus-glib-0.112.tar.gz
    dir="$DEPS_WORK/dbus-glib-0.112"
    (cd "$dir" && ./configure --host=i386-pc-sysv4 --prefix=/usr --disable-shared --enable-static \
        --disable-nls --disable-gtk-doc --disable-gtk-doc-html --with-xml=expat \
        GLIB_GENMARSHAL=/opt/homebrew/bin/glib-genmarshal > configure.log 2>&1 \
        && make -C dbus-gmain -j4 > gmain-build.log 2>&1 \
        && make -C dbus SUBDIRS=. -j4 > build.log 2>&1 \
        && make -C dbus SUBDIRS=. install DESTDIR="$PREFIX" > install.log 2>&1)
    header="$PREFIX/usr/include/dbus-1.0/dbus/dbus-glib-bindings.h"
    if [ ! -f "$header" ]; then
        hostdir="$WORK/dbus-glib-host"
        if [ ! -x "$hostdir/dbus/dbus-binding-tool" ]; then
            rm -rf "$hostdir"
            mkdir -p "$hostdir"
            tar xzf "$SOURCES/dbus-glib-0.112.tar.gz" -C "$hostdir" --strip-components=1
            (cd "$hostdir" && env -u LDFLAGS -u CPPFLAGS -u PKG_CONFIG_PATH \
                -u REUNIX_W3_PREFIX -u REUNIX_SYSROOT \
                CC=clang AR=ar RANLIB=ranlib PKG_CONFIG=/opt/homebrew/bin/pkg-config \
                ./configure --disable-gtk-doc --disable-gtk-doc-html --with-xml=expat > configure.log 2>&1 \
                && env -u LDFLAGS -u CPPFLAGS -u PKG_CONFIG_PATH \
                -u REUNIX_W3_PREFIX -u REUNIX_SYSROOT \
                CC=clang AR=ar RANLIB=ranlib PKG_CONFIG=/opt/homebrew/bin/pkg-config \
                make -C dbus-gmain -j4 > gmain-build.log 2>&1 \
                && env -u LDFLAGS -u CPPFLAGS -u PKG_CONFIG_PATH \
                -u REUNIX_W3_PREFIX -u REUNIX_SYSROOT \
                CC=clang AR=ar RANLIB=ranlib PKG_CONFIG=/opt/homebrew/bin/pkg-config \
                make -C dbus dbus-binding-tool -j4 > build.log 2>&1 \
                && env -u LDFLAGS -u CPPFLAGS -u PKG_CONFIG_PATH \
                -u REUNIX_W3_PREFIX -u REUNIX_SYSROOT \
                CC=clang AR=ar RANLIB=ranlib PKG_CONFIG=/opt/homebrew/bin/pkg-config \
                make -C tools dbus-glib-bindings.h > bindings.log 2>&1)
        fi
        cp "$hostdir/tools/dbus-glib-bindings.h" "$header"
    fi
    cp "$dir"/dbus-glib-1.pc "$PREFIX/usr/lib/pkgconfig/" 2>/dev/null || true
}

build_libsoup() {
    extract_dir libsoup-2.74.3 libsoup-2.74.3.tar.xz
    dir="$DEPS_WORK/libsoup-2.74.3"
    apply_patches libsoup "$dir"
    rm -rf "$dir/build-i386"
    meson setup "$dir/build-i386" "$dir" --cross-file "$DEPS_WORK/cross.txt" \
        -Ddefault_library=static --buildtype=debug -Dprefix=/usr -Dlibdir=lib \
        -Dintrospection=disabled -Dvapi=disabled -Dgtk_doc=false -Dtests=false \
        -Dtls_check=false -Dsysprof=disabled > "$dir/meson-setup.log" 2>&1
    (cd "$dir/build-i386" && ninja -j4 > meson-build.log 2>&1 \
        && DESTDIR="$PREFIX" meson install > meson-install.log 2>&1)
}

build_libwnck() {
    extract_dir libwnck-3.36.0 libwnck-3.36.0.tar.xz
    dir="$DEPS_WORK/libwnck-3.36.0"
    apply_patches libwnck "$dir"
    rm -rf "$dir/build-i386"
    meson setup "$dir/build-i386" "$dir" --cross-file "$DEPS_WORK/cross.txt" \
        -Ddefault_library=static --buildtype=debug -Dprefix=/usr -Dlibdir=lib \
        -Dintrospection=disabled -Dgtk_doc=false > "$dir/meson-setup.log" 2>&1
    (cd "$dir/build-i386" && ninja -j4 > meson-build.log 2>&1 \
        && DESTDIR="$PREFIX" meson install > meson-install.log 2>&1)
}

build_libmateweather() {
    extract_dir libmateweather-1.28.0 libmateweather-1.28.0.tar.xz
    autotools_build "$DEPS_WORK/libmateweather-1.28.0" --disable-shared --enable-static --disable-nls
}


build_libnotify() {
    extract_dir libnotify-0.8.3 libnotify-0.8.3.tar.xz
    dir="$DEPS_WORK/libnotify-0.8.3"
    apply_patches libnotify "$dir"
    rm -rf "$dir/build-i386"
    meson setup "$dir/build-i386" "$dir" --cross-file "$DEPS_WORK/cross.txt" \
        -Ddefault_library=static --buildtype=debug -Dprefix=/usr -Dlibdir=lib \
        -Dtests=false -Dintrospection=disabled -Dman=false -Dgtk_doc=false \
        -Ddocbook_docs=disabled > "$dir/meson-setup.log" 2>&1
    (cd "$dir/build-i386" && ninja -j4 > meson-build.log 2>&1 \
        && DESTDIR="$PREFIX" meson install > meson-install.log 2>&1)
    if [ -f "$PREFIX/usr/lib/pkgconfig/libnotify.pc" ]; then
        sed -i.bak -e 's/-DG_LOG_DOMAIN="libnotify"/-DG_LOG_DOMAIN=\\\"libnotify\\\"/' "$PREFIX/usr/lib/pkgconfig/libnotify.pc"
        rm -f "$PREFIX/usr/lib/pkgconfig/libnotify.pc.bak"
    fi
}

build_libxklavier() {
    extract_dir libxklavier-5.4 libxklavier-5.4.tar.bz2
    autotools_build "$DEPS_WORK/libxklavier-5.4" --disable-shared --enable-static --disable-nls --disable-gtk-doc
}

build_libmatekbd() {
    extract_dir libmatekbd-1.28.0 libmatekbd-1.28.0.tar.xz
    dir="$DEPS_WORK/libmatekbd-1.28.0"
    apply_patches libmatekbd "$dir"
    GLIB_GENMARSHAL="${GLIB_GENMARSHAL:-$(command -v glib-genmarshal || echo /opt/homebrew/bin/glib-genmarshal)}" \
    GLIB_MKENUMS="${GLIB_MKENUMS:-$(command -v glib-mkenums || echo /opt/homebrew/bin/glib-mkenums)}" \
    autotools_build "$dir" --disable-shared --enable-static --disable-nls --disable-schemas-compile --disable-gtk-doc --disable-introspection --disable-tests
}

build_gtksourceview() {
    extract_dir gtksourceview-4.8.4 gtksourceview-4.8.4.tar.xz
    dir="$DEPS_WORK/gtksourceview-4.8.4"
    rm -rf "$dir/build-i386"
    meson setup "$dir/build-i386" "$dir" --cross-file "$DEPS_WORK/cross.txt" \
        -Ddefault_library=static --buildtype=debug -Dprefix=/usr -Dlibdir=lib \
        -Dgir=false -Dvapi=false -Dgtk_doc=false -Dinstall_tests=false \
        > "$dir/meson-setup.log" 2>&1
    (cd "$dir/build-i386" && ninja -j4 > meson-build.log 2>&1 \
        && DESTDIR="$PREFIX" meson install > meson-install.log 2>&1)
}

build_libpeas() {
    extract_dir libpeas-1.36.0 libpeas-1.36.0.tar.xz
    dir="$DEPS_WORK/libpeas-1.36.0"
    rm -rf "$dir/build-i386"
    meson setup "$dir/build-i386" "$dir" --cross-file "$DEPS_WORK/cross.txt" \
        -Ddefault_library=static --buildtype=debug -Dprefix=/usr -Dlibdir=lib \
        -Dintrospection=false -Dvapi=false -Ddemos=false -Dglade_catalog=false \
        -Dgtk_doc=false > "$dir/meson-setup.log" 2>&1
    (cd "$dir/build-i386" && ninja -j4 > meson-build.log 2>&1 \
        && DESTDIR="$PREFIX" meson install > meson-install.log 2>&1)
}

build_girepository_stub() {
    if [ ! -f "$PREFIX/usr/include/gobject-introspection-1.0/girepository.h" ]; then
        return 0
    fi
    "$CC" -Os -c "$ROOT/tools/sysv/mate/girepository_stub.c" \
        -I"$PREFIX/usr/include" -I"$PREFIX/usr/include/glib-2.0" \
        -I"$PREFIX/usr/include/gobject-introspection-1.0" \
        -o "$DEPS_WORK/girepository_stub.o"
    llvm-ar rcs "$PREFIX/usr/lib/libgirepository-1.0.a" "$DEPS_WORK/girepository_stub.o"
}

write_cross
case "$MODE" in
    xorgproto) build_xorgproto ;;
    xtrans) build_xtrans ;;
    libXau) build_libXau ;;
    libICE) build_libICE ;;
    libSM) build_libSM ;;
    libxml2) build_libxml2 ;;
    sqlite) build_sqlite ;;
    dbus) build_dbus ;;
    dbus-glib) build_dbus_glib ;;
    libsoup) build_libsoup ;;
    libwnck) build_libwnck ;;
    libmateweather) build_libmateweather ;;
    libnotify) build_libnotify ;;
    libxklavier) build_libxklavier ;;
    libmatekbd) build_libmatekbd ;;
    gtksourceview) build_gtksourceview ;;
    libpeas) build_libpeas ;;
    girepository) build_girepository_stub ;;
    all)
        build_xorgproto
        build_xtrans
        build_libXau
        build_libICE
        build_libSM
        build_libxml2
        build_sqlite
        build_dbus
        build_dbus_glib
        build_libsoup
        build_libwnck
        build_libmateweather
        build_libnotify
        build_libxklavier
        build_libmatekbd
        build_gtksourceview
        build_girepository_stub
        ;;
    *) echo "unknown mode: $MODE" >&2; exit 2 ;;
esac
echo "MATE dependency build complete ($MODE)."
