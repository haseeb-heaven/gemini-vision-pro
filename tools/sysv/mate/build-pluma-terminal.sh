#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Cross-build upstream pluma 1.28.1 and mate-terminal 1.28.3 (with
# gtksourceview-4 4.8.4, libpeas 1.36.0 and vte 0.70.6) as static 32-bit
# AT&T SVR4.2 / UnixWare 1.0 binaries over the ReUnix GTK 3 chain.
#
# The editor and terminal are upstream MATE components kept unmodified; any
# source change is a documented patch under tools/sysv/mate/patches/.
# Shared build-mate.sh hook (not edited here): add a mode that calls
#   sh "$ROOT/tools/sysv/mate/build-pluma-terminal.sh" all
#
# usage: tools/sysv/mate/build-pluma-terminal.sh [all|gtksourceview|libpeas|pluma|vte|mate-terminal]
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd)
MODE="${1:-all}"
WORK="${REUNIX_PLUMA_TERM_WORK:-$HOME/.capy/work/pluma-terminal}"
MATE_WORK="${REUNIX_MATE_WORK:-$HOME/.capy/work/reunix-mate}"
SOURCES="${REUNIX_MATE_DEPS_SOURCES:-$HOME/.capy/work/reunix-mate/sources-deps}"
MATE_SOURCES="${REUNIX_MATE_SOURCES:-$HOME/.capy/work/reunix-mate/sources}"
DEPS_WORK="$WORK/deps"
BUILD_WORK="$WORK/build"
PREFIX="$ROOT/build-x86/mate-s4"
W3="$ROOT/build-x86/w3-s4"
SYSROOT="$ROOT/build-x86/sysroot-s4"
CC="$ROOT/tools/w3/i386-reunix-cc"
CXX="$ROOT/tools/w3/i386-reunix-cxx"
PKG_CONFIG="$ROOT/tools/w3/i386-reunix-pkg-config"
PATCHDIR="$ROOT/tools/sysv/mate/patches"
LOGS="$PREFIX/logs"
OUT="$ROOT/build-x86/svr4"

export LDFLAGS="${LDFLAGS:--L/opt/homebrew/opt/llvm/lib}"
export CPPFLAGS="${CPPFLAGS:--I/opt/homebrew/opt/llvm/include}"

mkdir -p "$WORK" "$DEPS_WORK" "$BUILD_WORK" "$PREFIX/usr/lib/pkgconfig" \
         "$PREFIX/usr/include" "$LOGS" "$OUT"

# Make sure the GTK 3 / MATE overlay prefix exists (shared script, unchanged).
# Run it without our cross pkg-config environment so its host tool checks use
# the host pkg-config.
if [ ! -f "$PREFIX/usr/lib/libgtk-3.a" ] || [ ! -f "$PREFIX/usr/lib/libmate-desktop-2.a" ]; then
    env -u PKG_CONFIG -u PKG_CONFIG_PATH -u REUNIX_W3_PREFIX -u REUNIX_SYSROOT \
        sh "$ROOT/tools/sysv/mate/build-mate.sh" session > "$LOGS/pluma-term-base.log" 2>&1
fi

export CC AR=llvm-ar RANLIB=llvm-ranlib PKG_CONFIG
export PKG_CONFIG_PATH="$PREFIX/usr/lib/pkgconfig:$PREFIX/usr/share/pkgconfig:$SYSROOT/usr/lib/pkgconfig:$SYSROOT/usr/share/pkgconfig"
export REUNIX_W3_PREFIX="$PREFIX"
export REUNIX_SYSROOT="$SYSROOT"
export ITSTOOL=true XMLLINT=true

ensure_epoxy_headers() {
    if [ -d "$PREFIX/usr/include/epoxy" ]; then
        return 0
    fi
    src=$(find "$W3/upstream" -maxdepth 3 -type d -path '*/subprojects/libepoxy/include/epoxy' 2>/dev/null | head -1)
    if [ -n "$src" ]; then
        cp -R "$src" "$PREFIX/usr/include/epoxy"
    else
        mkdir -p "$PREFIX/usr/include/epoxy"
    fi
}

ensure_girepository() {
    if [ -f "$PREFIX/usr/include/gobject-introspection-1.0/girepository.h" ] && \
            [ -f "$PREFIX/usr/lib/libgirepository-1.0.a" ]; then
        return 0
    fi
    gi_inc="${REUNIX_GI_INCLUDE:-/opt/homebrew/include/gobject-introspection-1.0}"
    if [ ! -f "$gi_inc/girepository.h" ]; then
        echo "BLOCKED libpeas: gobject-introspection headers not found in $gi_inc" >&2
        return 1
    fi
    mkdir -p "$PREFIX/usr/include"
    rm -rf "$PREFIX/usr/include/gobject-introspection-1.0"; cp -RL "$gi_inc" "$PREFIX/usr/include/gobject-introspection-1.0"
    cat > "$PREFIX/usr/lib/pkgconfig/gobject-introspection-1.0.pc" <<'EOF'
prefix=/usr
libdir=${prefix}/lib
includedir=${prefix}/include

Name: gobject-introspection
Description: GObject Introspection (ReUnix build stub)
Version: 1.80.0
Requires: glib-2.0 gobject-2.0
Libs: -L${libdir} -lgirepository-1.0
Cflags: -I${includedir}/gobject-introspection-1.0
EOF
    "$CC" -Os -c "$ROOT/tools/sysv/mate/girepository-stub.c" \
        -I"$PREFIX/usr/include" -I"$PREFIX/usr/include/glib-2.0" \
        -I"$PREFIX/usr/include/gobject-introspection-1.0" \
        -o "$WORK/girepository-stub.o"
    llvm-ar rcs "$PREFIX/usr/lib/libgirepository-1.0.a" "$WORK/girepository-stub.o"
}

ensure_pcre2_pc() {
    if [ -f "$PREFIX/usr/lib/pkgconfig/libpcre2-8.pc" ] && [ -f "$PREFIX/usr/include/pcre2.h" ]; then
        return 0
    fi
    hdr=$(find "$W3/upstream" -path '*pcre2*/pcre2.h' 2>/dev/null | head -1)
    if [ -n "$hdr" ]; then
        cp "$hdr" "$PREFIX/usr/include/pcre2.h"
    fi
    cat > "$PREFIX/usr/lib/pkgconfig/libpcre2-8.pc" <<'PCEOF'
prefix=/usr
libdir=${prefix}/lib
includedir=${prefix}/include

Name: libpcre2-8
Description: PCRE2 8-bit library (staged from the ReUnix GTK 3 chain)
Version: 10.40
Libs: -L${libdir} -lpcre2-8
Cflags: -I${includedir}
PCEOF
}

ensure_glib_tools() {
    pc="$PREFIX/usr/lib/pkgconfig/glib-2.0.pc"
    if [ -f "$pc" ] && ! grep -q '^glib_genmarshal=' "$pc"; then
        cat >> "$pc" <<EOF
glib_genmarshal=$(command -v glib-genmarshal || echo /opt/homebrew/bin/glib-genmarshal)
glib_mkenums=$(command -v glib-mkenums || echo /opt/homebrew/bin/glib-mkenums)
glib_compile_schemas=$(command -v glib-compile-schemas || echo /opt/homebrew/bin/glib-compile-schemas)
glib_compile_resources=$(command -v glib-compile-resources || echo /opt/homebrew/bin/glib-compile-resources)
EOF
    fi
}

extract_dep() {
    name="$1"
    archive="$2"
    dest="$DEPS_WORK/$name"
    if [ ! -d "$dest" ]; then
        case "$archive" in
            *.tar.xz) tar xJf "$SOURCES/$archive" -C "$DEPS_WORK" ;;
            *.tar.gz) tar xzf "$SOURCES/$archive" -C "$DEPS_WORK" ;;
            *) echo "unsupported archive $archive" >&2; exit 1 ;;
        esac
    fi
}

extract_mate() {
    name="$1"
    dest="$BUILD_WORK/$name-src"
    if [ ! -d "$dest" ]; then
        tar xJf "$MATE_SOURCES/$name.tar.xz" -C "$BUILD_WORK"
        mv "$BUILD_WORK/$name" "$dest"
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

stage_app_data() {
    ensure_glib_tools
    sdir="$WORK/schema-src"
    rm -rf "$sdir"
    mkdir -p "$sdir"
    for xml in \
        "$ROOT"/tools/sysv/mate/gschemas/*.gschema.xml \
        "$PREFIX"/usr/share/glib-2.0/schemas/*.gschema.xml \
        "$WORK"/mate-desktop-1.28.3/schemas/*.gschema.xml \
        "$MATE_WORK"/work/mate-desktop-1.28.3/schemas/*.gschema.xml \
        "$MATE_WORK"/work/marco-1.28.2/src/*.gschema.xml \
        "$MATE_WORK"/work/mp-build/applets/*/*.gschema.xml \
        "$MATE_WORK"/work/mp-build/data/*.gschema.xml \
        "$MATE_WORK"/work/msm-build/data/*.gschema.xml; do
        [ -f "$xml" ] || continue
        cp "$xml" "$sdir/$(basename "$xml")"
    done
    for xml in "$MATE_WORK"/work/mate-settings-daemon-1.28.0/data/*.gschema.xml.in; do
        [ -f "$xml" ] || continue
        cp "$xml" "$sdir/$(basename "$xml" .in)"
    done
    glib-compile-schemas "$sdir" --targetdir "$WORK"
    cp "$WORK/gschemas.compiled" "$OUT/pluma-terminal-gschemas.compiled"
    if [ -d "$ROOT/tools/sysv/mate/icons" ]; then
        cp -R "$ROOT/tools/sysv/mate/icons/." "$PREFIX/usr/share/icons/hicolor/"
    fi
    data_dirs=""
    for d in gtksourceview-4 pluma applications; do
        if [ -d "$PREFIX/usr/share/$d" ]; then
            data_dirs="$data_dirs $d"
        fi
    done
    if [ -d "$PREFIX/usr/share/icons/hicolor" ]; then
        data_dirs="$data_dirs icons/hicolor"
    fi
    rm -f "$OUT/pluma-terminal-data.tar"
    if [ -n "$data_dirs" ]; then
        COPYFILE_DISABLE=1 tar --format=ustar -cf "$OUT/pluma-terminal-data.tar" -C "$PREFIX/usr/share" $data_dirs
    fi
    echo "staged editor/terminal GSettings schemas and GtkSourceView data"
}

write_cross() {
    cat > "$WORK/cross.txt" <<EOF
[binaries]
c = '${CC}'
cpp = '${CXX}'
objc = '${CC}'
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
c_args = ['-Os', '-ffunction-sections', '-fdata-sections', '-fno-asynchronous-unwind-tables', '-fno-unwind-tables', '-DGLIB_VERSION_2_84=0x025400', '-DCAIRO_HAS_PNG_FUNCTIONS=1']
cpp_args = ['-Os', '-ffunction-sections', '-fdata-sections', '-DGLIB_VERSION_2_84=0x025400', '-DCAIRO_HAS_PNG_FUNCTIONS=1']
EOF
}

build_pixbuf_png() {
    pc="$PREFIX/usr/lib/pkgconfig/gdk-pixbuf-2.0.pc"
    if [ -f "$PREFIX/usr/lib/libpng16.a" ] && \
            [ -f "$PREFIX/usr/include/png.h" ] && \
            llvm-nm "$PREFIX/usr/lib/libgdk_pixbuf-2.0.a" 2>/dev/null | grep -q 'gdk_pixbuf__png' && \
            grep -q -- '-lpng16' "$pc"; then
        echo "gdk-pixbuf PNG loader already built"
        return 0
    fi
    w3_sources="${REUNIX_W3_SOURCES:-$HOME/.capy/work/reunix-w3/sources}"
    pdir="$WORK/pixbuf-png"
    mkdir -p "$pdir"
    if [ ! -f "$PREFIX/usr/lib/libpng16.a" ]; then
        rm -rf "$pdir/libpng-1.6.43"
        tar xzf "$w3_sources/libpng-1.6.43.tar.gz" -C "$pdir"
        (
            cd "$pdir/libpng-1.6.43"
            CC="$CC" REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$SYSROOT" \
            CPPFLAGS="$CPPFLAGS -I$PREFIX/usr/include" LDFLAGS="$LDFLAGS -L$PREFIX/usr/lib" \
            ./configure --host=i386-pc-sysv4 --build=arm-apple-darwin --prefix=/usr \
                --disable-shared --enable-static --disable-tests --disable-tools \
                > "$LOGS/libpng-configure.log" 2>&1 && \
            make -j4 > "$LOGS/libpng-build.log" 2>&1
        ) || { echo "BLOCKED gdk-pixbuf PNG: libpng build failed" >&2; return 1; }
        (cd "$pdir/libpng-1.6.43" && \
            llvm-ar rcs "$PREFIX/usr/lib/libpng16.a" png.o pngerror.o pngget.o pngmem.o \
                pngpread.o pngread.o pngrio.o pngrtran.o pngrutil.o pngset.o pngtrans.o \
                pngwio.o pngwrite.o pngwtran.o pngwutil.o mips/mips_init.o \
                mips/filter_msa_intrinsics.o mips/filter_mmi_inline_assembly.o \
                intel/intel_init.o intel/filter_sse2_intrinsics.o \
                powerpc/powerpc_init.o powerpc/filter_vsx_intrinsics.o)
        cp "$PREFIX/usr/lib/libpng16.a" "$PREFIX/usr/lib/libpng.a"
        cp "$pdir/libpng-1.6.43/png.h" "$pdir/libpng-1.6.43/pngconf.h" \
            "$pdir/libpng-1.6.43/pnglibconf.h" "$PREFIX/usr/include/"
        cp "$pdir/libpng-1.6.43/libpng16.pc" "$PREFIX/usr/lib/pkgconfig/libpng16.pc"
        cp "$PREFIX/usr/lib/pkgconfig/libpng16.pc" "$PREFIX/usr/lib/pkgconfig/libpng.pc"
    fi
    cpsrc="$pdir/gdk-pixbuf-2.42.10"
    if [ ! -d "$cpsrc" ]; then
        if [ -d "$W3/upstream/gdk-pixbuf-2.42.10" ]; then
            cp -R "$W3/upstream/gdk-pixbuf-2.42.10" "$cpsrc"
        else
            tar xJf "$w3_sources/gdk-pixbuf-2.42.10.tar.xz" -C "$pdir"
        fi
    fi
    cp "$WORK/cross.txt" "$pdir/cross.txt"
    rm -rf "$pdir/build-i386"
    if ! (cd "$pdir" && \
        CC="$CC" CXX="$CXX" PKG_CONFIG="$PKG_CONFIG" \
        PKG_CONFIG_PATH="$PREFIX/usr/lib/pkgconfig:$PREFIX/usr/share/pkgconfig:$SYSROOT/usr/lib/pkgconfig:$SYSROOT/usr/share/pkgconfig" \
        meson setup build-i386 gdk-pixbuf-2.42.10 --cross-file cross.txt --prefix=/usr \
            -Doptimization=s -Ddebug=false -Ddefault_library=static -Dtests=false \
            -Ddocs=false -Dintrospection=disabled -Dpng=enabled -Djpeg=disabled \
            -Dtiff=disabled -Dbuiltin_loaders=png -Drelocatable=false \
            -Dgio_sniffing=false > "$LOGS/gdk-pixbuf-png-setup.log" 2>&1 && \
        ninja -C build-i386 gdk-pixbuf/libgdk_pixbuf-2.0.a \
            > "$LOGS/gdk-pixbuf-png-build.log" 2>&1); then
        echo "BLOCKED gdk-pixbuf PNG: build failed" >&2
        return 1
    fi
    cp "$pdir/build-i386/gdk-pixbuf/libgdk_pixbuf-2.0.a" "$PREFIX/usr/lib/"
    if ! grep -q -- '-lpng16' "$pc"; then
        sed 's|^Libs: .*|Libs: -L${libdir} -lgdk_pixbuf-2.0 -lpng16 -lz|' "$pc" > "$pc.tmp"
        mv "$pc.tmp" "$pc"
    fi
    echo "built libpng 1.6.43 and PNG-enabled gdk-pixbuf 2.42.10"
}

build_gtksourceview() {
    ensure_epoxy_headers
    if [ -f "$PREFIX/usr/lib/libgtksourceview-4.a" ]; then
        echo "gtksourceview 4.8.4 already built"
        return 0
    fi
    extract_dep gtksourceview-4.8.4 gtksourceview-4.8.4.tar.xz
    dir="$DEPS_WORK/gtksourceview-4.8.4"
    apply_patches gtksourceview "$dir"
    rm -rf "$dir/build-i386"
    if ! REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$SYSROOT" \
            meson setup "$dir/build-i386" "$dir" --cross-file "$WORK/cross.txt" \
            -Ddefault_library=static --buildtype=plain -Dprefix=/usr -Dlibdir=lib \
            -Dgir=false -Dvapi=false -Dgtk_doc=false -Dinstall_tests=false \
            > "$LOGS/gtksourceview-setup.log" 2>&1; then
        echo "BLOCKED gtksourceview: meson setup failed, see $LOGS/gtksourceview-setup.log" >&2
        return 1
    fi
    (cd "$dir/build-i386" && REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$SYSROOT" \
        ninja -j4 > "$LOGS/gtksourceview-build.log" 2>&1 \
        && DESTDIR="$PREFIX" meson install > "$LOGS/gtksourceview-install.log" 2>&1) || {
        echo "BLOCKED gtksourceview: build failed, see $LOGS/gtksourceview-build.log" >&2
        return 1
    }
    rm -f "$PREFIX/usr/lib/libgtksourceview-4.so" "$PREFIX/usr/lib/libgtksourceview-4.so."*
    echo "built gtksourceview 4.8.4"
}

build_libpeas() {
    if [ -f "$PREFIX/usr/lib/libpeas-1.0.a" ]; then
        echo "libpeas 1.36.0 already built"
        return 0
    fi
    ensure_girepository || return 1
    extract_dep libpeas-1.36.0 libpeas-1.36.0.tar.xz
    dir="$DEPS_WORK/libpeas-1.36.0"
    apply_patches libpeas "$dir"
    rm -rf "$dir/build-i386"
    if ! REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$SYSROOT" \
            meson setup "$dir/build-i386" "$dir" --cross-file "$WORK/cross.txt" \
            -Ddefault_library=static --buildtype=plain -Dprefix=/usr -Dlibdir=lib \
            -Dintrospection=false -Dvapi=false -Ddemos=false -Dglade_catalog=false \
            -Dlua51=false -Dpython2=false -Dpython3=false \
            -Dgtk_doc=false > "$LOGS/libpeas-setup.log" 2>&1; then
        echo "BLOCKED libpeas: meson setup failed, see $LOGS/libpeas-setup.log" >&2
        return 1
    fi
    (cd "$dir/build-i386" && REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$SYSROOT" \
        ninja -j4 > "$LOGS/libpeas-build.log" 2>&1 \
        && DESTDIR="$PREFIX" meson install > "$LOGS/libpeas-install.log" 2>&1) || {
        echo "BLOCKED libpeas: build failed, see $LOGS/libpeas-build.log" >&2
        return 1
    }
    echo "built libpeas 1.36.0"
}

build_pluma() {
    ensure_glib_tools
    extract_mate pluma-1.28.1
    src="$BUILD_WORK/pluma-1.28.1-src"
    apply_patches pluma "$src"
    rm -rf "$BUILD_WORK/pluma-1.28.1-build"
    mkdir -p "$BUILD_WORK/pluma-1.28.1-build"
    if ! (cd "$BUILD_WORK/pluma-1.28.1-build" && \
            REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$SYSROOT" \
            CC="$CC" AR=llvm-ar RANLIB=llvm-ranlib PKG_CONFIG="$PKG_CONFIG" \
            LDFLAGS="$LDFLAGS" CPPFLAGS="$CPPFLAGS" \
            "$src/configure" --host=i386-pc-sysv4 --build=arm-apple-darwin \
            --prefix=/usr --libdir=/usr/lib --disable-shared --enable-static \
            --disable-nls --disable-gtk-doc --disable-schemas-compile \
            --disable-introspection --disable-spell --disable-tests \
            > "$LOGS/pluma-configure.log" 2>&1 && \
            REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$SYSROOT" \
            make -j4 > "$LOGS/pluma-build.log" 2>&1 && \
            make install DESTDIR="$PREFIX" > "$LOGS/pluma-install.log" 2>&1); then
        echo "BLOCKED pluma: build failed, see $LOGS/pluma-build.log" >&2
        return 1
    fi
    cp "$PREFIX/usr/bin/pluma" "$OUT/pluma"
    llvm-strip "$OUT/pluma" 2>/dev/null || true
    cp "$src/COPYING" "$PREFIX/usr/lib/pluma-COPYING" 2>/dev/null || true
    echo "built pluma 1.28.1"
}

# --- libc++ header staging for upstream C++ vte -----------------------------
# vte-2.91 is upstream C++ (third-party userland used as-is). The ReUnix S4
# toolchain has only a tiny C++ subset; stage the host LLVM libc++ headers
# into the work dir with the platform hooks adjusted for a freestanding i386
# target. Nothing from LLVM is copied into the repository.
prep_libcxx() {
    lcxx="$WORK/cxx-libcxx"
    if [ -d "$lcxx" ] && [ -f "$lcxx/.reunix-staged" ]; then
        return 0
    fi
    hostcxx="${REUNIX_LLVM_CXX_INCLUDE:-$(dirname "$(command -v clang++)")/../include/c++/v1}"
    if [ ! -f "$hostcxx/string" ]; then
        echo "BLOCKED vte: host LLVM libc++ headers not found in $hostcxx" >&2
        return 1
    fi
    rm -rf "$lcxx"
    cp -R "$hostcxx" "$lcxx"
    perl -pi -e '
        s/^#define _LIBCPP_HAS_THREADS 1/#define _LIBCPP_HAS_THREADS 0/;
        s/^#define _LIBCPP_HAS_VENDOR_AVAILABILITY_ANNOTATIONS 1/#define _LIBCPP_HAS_VENDOR_AVAILABILITY_ANNOTATIONS 0/;
        s/^#define _LIBCPP_HAS_FILESYSTEM 1/#define _LIBCPP_HAS_FILESYSTEM 0/;
        s/^#define _LIBCPP_HAS_LOCALIZATION 1/#define _LIBCPP_HAS_LOCALIZATION 0/;
        s/^#define _LIBCPP_HAS_UNICODE 1/#define _LIBCPP_HAS_UNICODE 0/;
        s/^#define _LIBCPP_HAS_MONOTONIC_CLOCK 1/#define _LIBCPP_HAS_MONOTONIC_CLOCK 0/;
    ' "$lcxx/__config_site"
    perl -pi -e 's/^using ::FILE _LIBCPP_USING_IF_EXISTS;/\/\/ FILE is declared by <cstdio>/;' "$lcxx/cwchar"
    cp "$ROOT/tools/sysv/mate/cxx-shim/string" "$lcxx/string"
    cp "$ROOT/tools/sysv/mate/cxx-shim/string_view" "$lcxx/string_view"
    cp "$ROOT/tools/sysv/mate/cxx-shim/stdexcept" "$lcxx/stdexcept"
    : > "$lcxx/.reunix-staged"
}

write_vte_cross() {
    cat > "$WORK/cross-vte.txt" <<EOF
[binaries]
c = '${CC}'
cpp = '${CXX}'
objc = '${CC}'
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
c_args = ['-Os', '-ffunction-sections', '-fdata-sections', '-fno-asynchronous-unwind-tables', '-fno-unwind-tables', '-DGLIB_VERSION_2_84=0x025400', '-DCAIRO_HAS_PNG_FUNCTIONS=1']
cpp_args = ['-Os', '-ffunction-sections', '-fdata-sections', '-DGLIB_VERSION_2_84=0x025400', '-DCAIRO_HAS_PNG_FUNCTIONS=1', '-include', '$ROOT/tools/sysv/mate/libcxx-compat.h', '-D_LIBCPP_WCHAR_H_HAS_CONST_OVERLOADS=1', '-D_LIBCPP_HAS_NO_WIDE_CHARACTERS=1', '-Wno-error']
EOF
}

build_vte() {
    if [ -f "$PREFIX/usr/lib/libvte-2.91.a" ] && [ -f "$PREFIX/usr/lib/pkgconfig/vte-2.91.pc" ]; then
        echo "vte 0.70.6 already built"
        return 0
    fi
    prep_libcxx
    ensure_pcre2_pc
    extract_dep vte-0.70.6 vte-0.70.6.tar.xz
    dir="$DEPS_WORK/vte-0.70.6"
    apply_patches vte "$dir"
    rm -rf "$dir/build-i386"
    write_vte_cross
    if ! REUNIX_CXXINC="$WORK/cxx-libcxx" REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$SYSROOT" \
            meson setup "$dir/build-i386" "$dir" --cross-file "$WORK/cross-vte.txt" \
            -Ddefault_library=static --buildtype=release -Doptimization=s \
            -Dprefix=/usr -Dlibdir=lib -Ddocs=false -Dgir=false -Dglade=false \
            -Dgtk4=false -Dvapi=false -Da11y=false -Dgnutls=false -Dicu=false \
            -D_b_symbolic_functions=false > "$LOGS/vte-setup.log" 2>&1; then
        echo "BLOCKED vte: meson setup failed, see $LOGS/vte-setup.log" >&2
        return 1
    fi
    (cd "$dir/build-i386" && REUNIX_CXXINC="$WORK/cxx-libcxx" \
        REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$SYSROOT" \
        ninja -j4 src/libvte-2.91.a > "$LOGS/vte-build.log" 2>&1) || {
        echo "BLOCKED vte: build failed, see $LOGS/vte-build.log" >&2
        grep -oE "error: [^\\n]+" "$LOGS/vte-build.log" | head -20 >&2
        return 1
    }
    "$CC" -Os -c "$ROOT/tools/sysv/mate/vte-cxx-runtime.c" -o "$WORK/vte-cxx-runtime.o"
    REUNIX_CXXINC="$WORK/cxx-libcxx" REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$SYSROOT" \
        "$CXX" -Os -include "$ROOT/tools/sysv/mate/libcxx-compat.h" \
        -D_LIBCPP_WCHAR_H_HAS_CONST_OVERLOADS=1 -D_LIBCPP_HAS_NO_WIDE_CHARACTERS=1 -Wno-error \
        -c "$ROOT/tools/sysv/mate/vte-cxx-support.cc" -o "$WORK/vte-cxx-support.o"
    cp "$dir/build-i386/src/libvte-2.91.a" "$PREFIX/usr/lib/"
    llvm-ar rcs "$PREFIX/usr/lib/libvte-2.91.a" "$WORK/vte-cxx-runtime.o" "$WORK/vte-cxx-support.o"
    mkdir -p "$PREFIX/usr/include/vte-2.91/vte"
    cp "$dir"/src/vte/*.h "$PREFIX/usr/include/vte-2.91/vte/"
    cp "$dir/build-i386/src/vte/vteversion.h" "$PREFIX/usr/include/vte-2.91/vte/" 2>/dev/null || true
    cp "$dir/build-i386/src/vte/vtetypebuiltins.h" "$PREFIX/usr/include/vte-2.91/vte/" 2>/dev/null || true
    cp "$dir/build-i386/src/vte/vtetypebuiltins-gtk3.h" "$PREFIX/usr/include/vte-2.91/vte/" 2>/dev/null || true
    cat > "$PREFIX/usr/lib/pkgconfig/vte-2.91.pc" <<'EOF'
prefix=/usr
libdir=${prefix}/lib
includedir=${prefix}/include

Name: VTE
Description: Terminal widget library (ReUnix static SVR4 build)
Version: 0.70.6
Requires: gtk+-3.0 >= 3.22.0 glib-2.0 >= 2.50.0 gobject-2.0 gio-2.0 pango cairo
Libs: -L${libdir} -lvte-2.91
Cflags: -I${includedir}/vte-2.91
EOF
    echo "built vte 0.70.6 (libvte-2.91.a)"
}

build_mate_terminal() {
    ensure_glib_tools
    extract_mate mate-terminal-1.28.3
    src="$BUILD_WORK/mate-terminal-1.28.3-src"
    apply_patches mate-terminal "$src"
    rm -rf "$BUILD_WORK/mate-terminal-1.28.3-build"
    mkdir -p "$BUILD_WORK/mate-terminal-1.28.3-build"
    if ! (cd "$BUILD_WORK/mate-terminal-1.28.3-build" && \
            REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$SYSROOT" \
            CC="$CC" AR=llvm-ar RANLIB=llvm-ranlib PKG_CONFIG="$PKG_CONFIG" \
            LDFLAGS="$LDFLAGS" CPPFLAGS="$CPPFLAGS -include $ROOT/tools/sysv/mate/s4-compat.h" \
            "$src/configure" --host=i386-pc-sysv4 --build=arm-apple-darwin \
            --prefix=/usr --libdir=/usr/lib --disable-shared --enable-static \
            --disable-nls --disable-gtk-doc --disable-schemas-compile \
            --disable-smclient --disable-search-provider \
            > "$LOGS/mate-terminal-configure.log" 2>&1 && \
            REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$SYSROOT" \
            make -j4 > "$LOGS/mate-terminal-build.log" 2>&1 && \
            make install DESTDIR="$PREFIX" > "$LOGS/mate-terminal-install.log" 2>&1); then
        echo "BLOCKED mate-terminal: build failed, see $LOGS/mate-terminal-build.log" >&2
        return 1
    fi
    cp "$PREFIX/usr/bin/mate-terminal" "$OUT/mate-terminal"
    llvm-strip "$OUT/mate-terminal" 2>/dev/null || true
    cp "$src/COPYING" "$PREFIX/usr/lib/mate-terminal-COPYING" 2>/dev/null || true
    echo "built mate-terminal 1.28.3"
}

write_cross
case "$MODE" in
    pluma|mate-terminal|all) build_pixbuf_png ;;
esac
case "$MODE" in
    gtksourceview) build_gtksourceview ;;
    libpeas) build_libpeas ;;
    pluma) build_gtksourceview; build_libpeas; build_pluma ;;
    vte) build_vte ;;
    mate-terminal) build_vte; build_mate_terminal ;;
    all)
        build_gtksourceview
        build_libpeas
        build_pluma
        build_vte
        build_mate_terminal
        stage_app_data
        ;;
    *) echo "unknown mode: $MODE" >&2; exit 2 ;;
esac
echo "pluma/mate-terminal build complete ($MODE)."
