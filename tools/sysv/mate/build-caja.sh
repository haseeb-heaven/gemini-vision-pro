#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Cross-build upstream caja 1.28.1 (MATE file manager and desktop icon view)
# for AT&T SVR4.2 / UnixWare 1.0 over the ReUnix sysroot and GTK 3 chain.
#
# Caja's configure requires the historical gail-3.0 accessibility module.  GTK
# 3.24.38 still ships its libgail-util helper library, but the ReUnix GTK
# chain does not install it; this script builds libgail-util from the GTK
# source and stages a gail-3.0.pc compatibility module for it.
#
# usage: sh tools/sysv/mate/build-caja.sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd)
WORK="${REUNIX_MATE_WORK:-$HOME/.capy/work/reunix-mate}"
CAJA_WORK="${REUNIX_MATE_CAJA_WORK:-$WORK/caja-work}"
SOURCES="${REUNIX_MATE_SOURCES:-$WORK/sources}"
DEPS_SOURCES="${REUNIX_MATE_DEPS_SOURCES:-$WORK/sources-deps}"
PREFIX="$ROOT/build-x86/mate-s4"
W3="$ROOT/build-x86/w3-s4"
SYSROOT="$ROOT/build-x86/sysroot-s4"
OUT="$ROOT/build-x86/svr4"
CC="$ROOT/tools/w3/i386-reunix-cc"
PKG_CONFIG="$ROOT/tools/w3/i386-reunix-pkg-config"
PATCHDIR="$ROOT/tools/sysv/mate/patches"
LOGS="$PREFIX/logs"
LDFLAGS="${LDFLAGS:--L/opt/homebrew/opt/llvm/lib}"
CPPFLAGS="${CPPFLAGS:--I/opt/homebrew/opt/llvm/include}"
# Host gdbus-codegen guards g_variant_builder_init_static() with
# "#if GLIB_VERSION_MAX_ALLOWED >= GLIB_VERSION_2_84"; the GLib 2.74 headers
# do not define GLIB_VERSION_2_84, so both sides of the #if are 0 and the
# 2.84-only branch is taken.  Define it above GLIB_VERSION_MAX_ALLOWED so the
# generated code selects the GLib 2.74 g_variant_builder_init() branch.
CPPFLAGS="$CPPFLAGS -DGLIB_VERSION_2_84=0x7E7E00 -Wno-error=implicit-function-declaration"
export REUNIX_W3_PREFIX="$PREFIX"
export REUNIX_SYSROOT="$SYSROOT"
# Embedded GResource data must be produced by the same GLib series that
# parses it in the guest; /usr/local carries GLib 2.74, while the default
# Homebrew glib-compile-resources is newer and emits unreadable resources.
if [ -x /usr/local/bin/glib-compile-resources ]; then
    export GLIB_COMPILE_RESOURCES=/usr/local/bin/glib-compile-resources
fi
if [ -x /usr/local/bin/glib-compile-schemas ]; then
    export GLIB_COMPILE_SCHEMAS=/usr/local/bin/glib-compile-schemas
fi

mkdir -p "$CAJA_WORK" "$PREFIX/usr/lib/pkgconfig" "$PREFIX/usr/include" "$OUT" "$LOGS"

if [ ! -f "$SOURCES/caja-1.28.1.tar.xz" ]; then
    sh "$ROOT/tools/sysv/mate/fetch-sources.sh"
fi

# The MATE desktop stack (GTK 3 overlay + mate-desktop) is the base for caja.
if [ ! -f "$PREFIX/usr/lib/libgtk-3.a" ]; then
    sh "$ROOT/tools/sysv/mate/build-mate.sh" overlay
fi
if [ ! -f "$PREFIX/usr/lib/libmate-desktop-2.a" ]; then
    sh "$ROOT/tools/sysv/mate/build-mate.sh" mate-desktop
fi

write_cross() {
    cat > "$CAJA_WORK/cross.txt" <<EOF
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

build_libnotify() {
    if [ ! -f "$PREFIX/usr/lib/libnotify.a" ] || [ ! -f "$PREFIX/usr/lib/pkgconfig/libnotify.pc" ]; then
        if [ ! -f "$DEPS_SOURCES/libnotify-0.8.3.tar.xz" ]; then
            sh "$ROOT/tools/sysv/mate/fetch-sources.sh"
        fi
        dir="$CAJA_WORK/libnotify-0.8.3"
        if [ ! -d "$dir" ]; then
            mkdir -p "$CAJA_WORK/libnotify-src"
            tar xJf "$DEPS_SOURCES/libnotify-0.8.3.tar.xz" -C "$CAJA_WORK/libnotify-src"
        fi
        rm -rf "$dir"
        dir="$CAJA_WORK/libnotify-src/libnotify-0.8.3"
        rm -rf "$dir/build-i386"
        write_cross
        meson setup "$dir/build-i386" "$dir" --cross-file "$CAJA_WORK/cross.txt" \
            -Ddefault_library=static --buildtype=debug -Dprefix=/usr -Dlibdir=lib \
            -Dtests=false -Dintrospection=disabled -Dman=false -Dgtk_doc=false \
            -Ddocbook_docs=disabled > "$LOGS/libnotify-setup.log" 2>&1
        (cd "$dir/build-i386" && ninja -j4 > "$LOGS/libnotify-build.log" 2>&1 \
            && DESTDIR="$PREFIX" meson install > "$LOGS/libnotify-install.log" 2>&1)
    fi
    # libnotify's meson install embeds the build-tree path in a link script;
    # drop it so the staged .pc links from any checkout.
    pc="$PREFIX/usr/lib/pkgconfig/libnotify.pc"
    if [ -f "$pc" ] && grep -q -- '-Wl,--version-script' "$pc"; then
        sed -i.bak -e 's|-Wl,--version-script,[^ ]*||' "$pc" && rm -f "$pc.bak"
    fi
}

build_gail() {
    # Build upstream libgail-util from the GTK 3.24.38 source tree, then stage
    # the gail-3.0 compatibility pkg-config module (GTK 3 merged gail itself;
    # caja still includes libgail-util headers for its accessible labels).
    gail_src="$W3/upstream/gtk-3.24.38/libgail-util"
    if [ ! -f "$gail_src/gailmisc.c" ]; then
        gtk_tar=""
        for t in "$HOME/.capy/work/reunix-w3/sources/gtk-3.24.38.tar.gz" \
                 "$W3/upstream/gtk-3.24.38.tar.gz"; do
            [ -f "$t" ] && gtk_tar="$t" && break
        done
        if [ -z "$gtk_tar" ]; then
            echo "FAIL gail: upstream GTK 3.24.38 source tree not found in $W3/upstream" >&2
            exit 1
        fi
        mkdir -p "$CAJA_WORK/gtk-gail"
        tar xzf "$gtk_tar" -C "$CAJA_WORK/gtk-gail" gtk-3.24.38/libgail-util
        gail_src="$CAJA_WORK/gtk-gail/gtk-3.24.38/libgail-util"
    fi
    inc="$PREFIX/usr/include"
    gtk_build="$W3/upstream/gtk-3.24.38/build-i386"
    mkdir -p "$CAJA_WORK/gail-obj" "$PREFIX/usr/include/libgail-util" "$PREFIX/usr/lib"
    for unit in gailmisc gailtextutil; do
        "$CC" -Os -ffunction-sections -fdata-sections -DGLIB_VERSION_2_84=0x025400 \
            -I"$gtk_build" -I"$inc" -I"$inc/gtk-3.0" -I"$inc/glib-2.0" -I"$inc/glib-2.0/glib" \
            -I"$inc/atk-1.0" -I"$inc/cairo" -I"$inc/pango-1.0" -I"$inc/gdk-pixbuf-2.0" \
            -I"$inc/pixman-1" -I"$inc/epoxy" -I"$inc/harfbuzz" -I"$inc/fribidi" -I"$inc/freetype2" \
            -c "$gail_src/$unit.c" -o "$CAJA_WORK/gail-obj/$unit.o"
    done
    rm -f "$PREFIX/usr/lib/libgail-util.a"
    llvm-ar rcs "$PREFIX/usr/lib/libgail-util.a" \
        "$CAJA_WORK/gail-obj/gailmisc.o" "$CAJA_WORK/gail-obj/gailtextutil.o"
    cp "$gail_src/gailmisc.h" "$gail_src/gailtextutil.h" "$gail_src/gail-util.h" \
        "$PREFIX/usr/include/libgail-util/"
    cp "$ROOT/tools/sysv/mate/pkgconfig/gail-3.0.pc" "$PREFIX/usr/lib/pkgconfig/gail-3.0.pc"
    echo "built libgail-util (GTK 3.24.38) + gail-3.0.pc"
}

build_caja() {
    name=caja-1.28.1
    src="$CAJA_WORK/src/$name"
    if [ ! -f "$src/configure" ]; then
        mkdir -p "$CAJA_WORK/src"
        tar xJf "$SOURCES/$name.tar.xz" -C "$CAJA_WORK/src"
    fi
    apply_patches caja "$src"
    build="$CAJA_WORK/build"
    rm -rf "$build"
    mkdir -p "$build"
    if ! (cd "$build" && \
            REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$SYSROOT" \
            CC="$CC" AR=llvm-ar RANLIB=llvm-ranlib PKG_CONFIG="$PKG_CONFIG" \
            LDFLAGS="$LDFLAGS" CPPFLAGS="$CPPFLAGS" \
            "$src/configure" --host=i386-pc-sysv4 --prefix=/usr --libdir=/usr/lib \
            --disable-shared --enable-static --disable-nls --disable-gtk-doc \
            --disable-schemas-compile --disable-introspection \
            --disable-update-mimedb --disable-icon-update \
            > "$LOGS/caja-configure.log" 2>&1 && \
            make -j4 > "$LOGS/caja-build.log" 2>&1); then
        echo "BLOCKED caja: build failed, see $LOGS/caja-configure.log and $LOGS/caja-build.log" >&2
        return 1
    fi
    if ! (cd "$build" && make install DESTDIR="$PREFIX" > "$LOGS/caja-install.log" 2>&1); then
        echo "BLOCKED caja: install failed, see $LOGS/caja-install.log" >&2
        return 1
    fi
    cp "$build/src/caja" "$OUT/caja"
    llvm-strip "$OUT/caja" 2>/dev/null || true
    echo "built caja 1.28.1 ($OUT/caja)"
}

build_caja_schemas() {
    schemas="$CAJA_WORK/schemas"
    rm -rf "$schemas"
    mkdir -p "$schemas"
    for xml in "$PREFIX"/usr/share/glib-2.0/schemas/*.gschema.xml; do
        [ -f "$xml" ] && cp "$xml" "$schemas/"
    done
    for d in \
        "$WORK"/work/mp-build/applets/* \
        "$WORK/work/mp-build/data" \
        "$WORK/work/msm-build/data" \
        "$WORK/work/mate-desktop-1.28.3-build/schemas" \
        "$WORK/work/mate-desktop-1.28.3/schemas" \
        "$WORK/work/marco-1.28.2/src" \
        "$WORK/work/marco-1.28.2/schemas" \
        "$ROOT/tools/sysv/mate/gschemas"; do
        for xml in "$d"/*.gschema.xml; do
            [ -f "$xml" ] && cp "$xml" "$schemas/$(basename "$xml")"
        done
    done
    glib-compile-schemas "$schemas" --targetdir="$OUT"
    echo "compiled GSettings schemas incl. caja ($OUT/gschemas.compiled)"
}

build_libnotify
build_gail
build_caja
build_caja_schemas
