#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Cross-build the upstream GTK-3 graphics chain for AT&T SVR4.2 (UnixWare 1.0)
# into build-x86/w3-s4: FreeType 2.13.2, Expat 2.6.0, Fontconfig 2.14.2,
# pixman 0.42.2, Cairo 1.18.0 (+ cairo-gobject and Xlib/XRender backend),
# fribidi 1.0.13, libpng 1.6.43, gdk-pixbuf 2.42.10 (built-in PNG loader),
# ATK 2.38.0, HarfBuzz 8.3.0 and Pango 1.42.4.  GTK 3.24.38 configures
# against this chain (see docs/SVR4_GTK3_CHAIN.md).
#
# usage: tools/w3/build-svr4-gtk.sh [all|freetype|expat|fontconfig|pixman|cairo|glib|fribidi|libpng|gdk-pixbuf|atk|harfbuzz|pango|gtk|gtk-demo]
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
MODE="${1:-all}"
export REUNIX_SYSROOT="$ROOT/build-x86/sysroot-s4"
export REUNIX_W3_PREFIX="$ROOT/build-x86/w3-s4"
OVERLAY="$REUNIX_W3_PREFIX"
WORK="$OVERLAY/upstream"
SOURCES="${REUNIX_W3_SOURCES:-$HOME/.capy/work/reunix-w3/sources}"
CC="$ROOT/tools/w3/i386-reunix-cc"
CXX="$ROOT/tools/w3/i386-reunix-cxx"
PKG_CONFIG="$ROOT/tools/w3/i386-reunix-pkg-config"
LOGS="$OVERLAY/logs"
LOCK="$OVERLAY/.gtk-chain.lock"

mkdir -p "$WORK" "$LOGS" "$OVERLAY/usr/lib" "$OVERLAY/usr/lib/pkgconfig" "$OVERLAY/usr/include"
[ -f "$SOURCES/zlib-1.3.1.tar.gz" ] || sh "$ROOT/tools/w3/fetch-sources.sh"
sh "$ROOT/tools/w3/build-svr4-sysroot.sh" > "$LOGS/sysroot-gtk.log" 2>&1

CROSS="$WORK/cross-i386-reunix.txt"
write_cross() {
cat > "$CROSS" <<CROSSEOF
[binaries]
c = '${CC}'
cpp = '${CXX}'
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
ipc_rmid_deferred_release = false

[built-in options]
c_args = ['-Os', '-ffunction-sections', '-fdata-sections', '-DGLIB_VERSION_2_84=0x025400']
cpp_args = ['-Os', '-ffunction-sections', '-fdata-sections', '-DGLIB_VERSION_2_84=0x025400']
CROSSEOF
}
write_cross

write_pc_files() {
    cat > "$OVERLAY/usr/lib/pkgconfig/zlib.pc" <<'PCEOF'
prefix=/usr
libdir=${prefix}/lib
includedir=${prefix}/include

Name: zlib
Description: zlib compression library
Version: 1.3.1
Libs: -L${libdir} -lz
Cflags: -I${includedir}
PCEOF
    cat > "$OVERLAY/usr/lib/pkgconfig/expat.pc" <<'PCEOF'
prefix=/usr
libdir=${prefix}/lib
includedir=${prefix}/include

Name: expat
Description: XML parser library
Version: 2.6.0
Libs: -L${libdir} -lexpat
Cflags: -I${includedir}
PCEOF
    cat > "$OVERLAY/usr/lib/pkgconfig/cairo.pc" <<'PCEOF'
prefix=/usr
libdir=${prefix}/lib
includedir=${prefix}/include

Name: cairo
Description: 2D graphics library
Version: 1.18.0
Requires: pixman-1 freetype2 fontconfig
Libs: -L${libdir} -lcairo
Cflags: -I${includedir}/cairo
PCEOF
    for sub in ft fc; do
        case "$sub" in
            ft) desc="Cairo FreeType font backend" ;;
            fc) desc="Cairo Fontconfig backend" ;;
            *) echo "unknown cairo pkgconfig sub-target: $sub" >&2 ; exit 2 ;;
        esac
        cat > "$OVERLAY/usr/lib/pkgconfig/cairo-$sub.pc" <<PCEOF
prefix=/usr
libdir=\${prefix}/lib
includedir=\${prefix}/include

Name: cairo-$sub
Description: $desc
Version: 1.18.0
Requires: cairo freetype2 fontconfig
Libs: -L\${libdir} -lcairo
Cflags: -I\${includedir}/cairo
PCEOF
    done
    cat > "$OVERLAY/usr/lib/pkgconfig/cairo-gobject.pc" <<'PCEOF'
prefix=/usr
libdir=${prefix}/lib
includedir=${prefix}/include

Name: cairo-gobject
Description: cairo-gobject library
Version: 1.18.0
Requires: cairo gobject-2.0 glib-2.0
Libs: -L${libdir} -lcairo-gobject
Cflags: -I${includedir}/cairo
PCEOF
    cat > "$OVERLAY/usr/lib/pkgconfig/gdk-pixbuf-2.0.pc" <<'PCEOF'
prefix=/usr
libdir=${prefix}/lib
includedir=${prefix}/include

Name: GdkPixbuf
Description: Image loading and scaling
Version: 2.42.10
Requires: glib-2.0 gobject-2.0 gmodule-no-export-2.0 gio-2.0
Libs: -L${libdir} -lgdk_pixbuf-2.0 -lpng16 -lz
Cflags: -I${includedir}/gdk-pixbuf-2.0
PCEOF
    cat > "$OVERLAY/usr/lib/pkgconfig/libpng.pc" <<'PCEOF'
prefix=/usr
libdir=${prefix}/lib
includedir=${prefix}/include

Name: libpng
Description: Loadable PNG files
Version: 1.6.43
Requires.private: zlib
Libs: -L${libdir} -lpng16
Libs.private: -lz
Cflags: -I${includedir}
PCEOF
    cp "$OVERLAY/usr/lib/pkgconfig/libpng.pc" "$OVERLAY/usr/lib/pkgconfig/libpng16.pc"
    cat > "$OVERLAY/usr/lib/pkgconfig/gtk+-3.0.pc" <<'PCEOF'
prefix=/usr
libdir=${prefix}/lib
includedir=${prefix}/include

Name: GTK+
Description: True Unix GTK+ 3 toolkit over X11/Cairo/Pango/GLib
Version: 3.24.0-reunix
Requires: atk gdk-3.0 gio-2.0 pangocairo cairo pango glib-2.0 x11 gdk-pixbuf-2.0 libepoxy
Libs: -L${libdir} -lgtk-3 -lgdk-3 -latk-1.0 -latk-bridge-2.0 -lcairo-gobject -lpangocairo-1.0 -lpangoft2-1.0 -lpango-1.0 -lcairo -lgdk_pixbuf-2.0 -lpng16 -lgio-2.0 -lgmodule-2.0 -lgobject-2.0 -lglib-2.0 -lepoxy -lharfbuzz -lfribidi -lpixman-1 -lfreetype -lfontconfig -lexpat -lpcre2-8 -lffi -lintl -lcharset -lgnulib -lz
Cflags: -I${includedir}/gtk-3.0
PCEOF
    cat > "$OVERLAY/usr/lib/pkgconfig/libepoxy.pc" <<'PCEOF'
prefix=/usr
libdir=${prefix}/lib
includedir=${prefix}/include/epoxy

Name: epoxy
Description: epoxy GL dispatch
Version: 1.5.10
Requires: glib-2.0
Libs: -L${libdir} -lepoxy
Cflags: -I${includedir}
PCEOF
    cat > "$OVERLAY/usr/lib/pkgconfig/atk.pc" <<'PCEOF'
prefix=/usr
libdir=${prefix}/lib
includedir=${prefix}/include

Name: Atk
Description: Accessibility Toolkit
Version: 2.38.0
Requires: glib-2.0 gobject-2.0
Libs: -L${libdir} -latk-1.0
Cflags: -I${includedir}/atk-1.0
PCEOF
    for spec in \
        "xext:Xext:1.3.0" "xrender:Xrender:0.9.10" "xrandr:Xrandr:1.4.0" \
        "xi:Xi:1.8.0"; do
        name=${spec%%:*}
        rest=${spec#*:}
        pname=${rest%%:*}
        ver=${rest#*:}
        cat > "$OVERLAY/usr/lib/pkgconfig/$name.pc" <<PCEOF
prefix=/usr
libdir=\${prefix}/lib
includedir=\${prefix}/include

Name: $pname
Description: X $pname extension client library
Version: $ver
Requires: x11
Libs: -L\${libdir} -lX11
Cflags: -I\${includedir}
PCEOF
    done
    if [ ! -f "$REUNIX_SYSROOT/usr/lib/libXext.a" ]; then
        printf 'void __reunix_xext_stub(void) {}\n' > "$WORK/xext-stub.c"
        ${CC} -target i386-unknown-none-elf -m32 -c "$WORK/xext-stub.c" -o "$WORK/xext-stub.o"
        llvm-ar rcs "$REUNIX_SYSROOT/usr/lib/libXext.a" "$WORK/xext-stub.o"
        cp "$REUNIX_SYSROOT/usr/lib/libXext.a" "$REUNIX_SYSROOT/usr/lib/libXrender.a"
    fi
    cat > "$OVERLAY/usr/lib/pkgconfig/atk-bridge-2.0.pc" <<'PCEOF'
prefix=/usr
libdir=${prefix}/lib
includedir=${prefix}/include

Name: atk-bridge
Description: ATK to AT-SPI2 bridge (ReUnix stub)
Version: 2.38.0
Requires: atk glib-2.0 gobject-2.0
Libs: -L${libdir} -latk-bridge-2.0
Cflags: -I${includedir}
PCEOF
    if [ ! -f "$OVERLAY/usr/lib/libatk-bridge-2.0.a" ]; then
        printf '#include <stddef.h>\nint atk_bridge_adaptor_init(void *cb, void *data) { (void)cb; (void)data; return 0; }\n' > "$WORK/atkbridge-stub.c"
        cat > "$OVERLAY/usr/include/atk-bridge.h" <<'HEOF'
/* ReUnix project code; not part of original Research Unix V7. */
#ifndef REUNIX_ATK_BRIDGE_H
#define REUNIX_ATK_BRIDGE_H
typedef void (*AtkBridgeAdaptorCallback)(void *data);
int atk_bridge_adaptor_init(AtkBridgeAdaptorCallback callback, void *data);
#endif
HEOF
        ${CC} -target i386-unknown-none-elf -m32 -I"$OVERLAY/usr/include" -c "$WORK/atkbridge-stub.c" -o "$WORK/atkbridge-stub.o"
        llvm-ar rcs "$OVERLAY/usr/lib/libatk-bridge-2.0.a" "$WORK/atkbridge-stub.o"
    fi
}

glib_install() {
    G="$WORK/glib-2.74.7"
    B="$G/build-i386"
    I="$OVERLAY/usr/include/glib-2.0"
    mkdir -p "$I/glib" "$I/gobject" "$I/gio" "$I/gmodule"
    cp -R "$G/glib/." "$I/glib/"
    cp -R "$G/gobject/." "$I/gobject/"
    cp -R "$G/gio/." "$I/gio/"
    cp -R "$G/gmodule/." "$I/gmodule/"
    cp "$G/glib/"*.h "$G/gio/"*.h "$G/gobject/"*.h "$G/gmodule/"*.h "$I/"
    cp "$B/glib/glibconfig.h" "$I/glibconfig.h"
    cp "$B/glib/glibconfig.h" "$I/glib/glibconfig.h"
    cp "$B/gobject/"*.h "$I/gobject/" 2>/dev/null || true
    cp "$B/gio/"*.h "$I/gio/" 2>/dev/null || true
    # Meson emits thin archives; rebuild them fat so they can be linked from
    # the overlay after the build tree moves or is cleaned.
    for spec in "glib/libglib-2.0.a" "gobject/libgobject-2.0.a" \
                "gio/libgio-2.0.a" "gmodule/libgmodule-2.0.a" \
                "subprojects/pcre2-10.40/libpcre2-8.a" \
                "subprojects/proxy-libintl/libintl.a" \
                "glib/libcharset/libcharset.a" "glib/gnulib/libgnulib.a" \
                "gio/xdgmime/libxdgmime.a"; do
        [ -f "$B/$spec" ] || continue
        (
            cd "$B"
            objs=""
            for m in $(llvm-ar t "$spec"); do
                if [ -f "$m" ]; then
                    objs="$objs $m"
                else
                    objs="$objs $(find . -path '*.a.p/*' -name "$(basename "$m")" | head -1)"
                fi
            done
            rm -f "$OVERLAY/usr/lib/$(basename "$spec")"
            llvm-ar rcs "$OVERLAY/usr/lib/$(basename "$spec")" $objs
        )
    done
    cat > "$OVERLAY/usr/lib/pkgconfig/glib-2.0.pc" <<'PCEOF'
prefix=/usr
libdir=${prefix}/lib
includedir=${prefix}/include
Name: GLib
Description: C utility library
Version: 2.74.7
Libs: -L${libdir} -lglib-2.0 -lpcre2-8 -lintl -lcharset -lgnulib
Libs.private: -L${libdir} -lpcre2-8 -lintl -lcharset -lgnulib
Cflags: -I${includedir}/glib-2.0 -I${includedir}/glib-2.0/glib
PCEOF
    cat > "$OVERLAY/usr/lib/pkgconfig/gobject-2.0.pc" <<'PCEOF'
prefix=/usr
libdir=${prefix}/lib
includedir=${prefix}/include
Name: GObject
Description: GLib Type, Object, Parameter and Signal Library
Version: 2.74.7
Requires: glib-2.0
Libs: -L${libdir} -lgobject-2.0 -lffi
Cflags: -I${includedir}/glib-2.0
PCEOF
    cat > "$OVERLAY/usr/lib/pkgconfig/gio-2.0.pc" <<'PCEOF'
prefix=/usr
libdir=${prefix}/lib
includedir=${prefix}/include
Name: GIO
Description: glib I/O library
Version: 2.74.7
Requires: glib-2.0 gobject-2.0
Libs: -L${libdir} -lgio-2.0 -lz
Cflags: -I${includedir}/glib-2.0
PCEOF
    cp "$OVERLAY/usr/lib/pkgconfig/gio-2.0.pc" "$OVERLAY/usr/lib/pkgconfig/gio-unix-2.0.pc"
    cat > "$OVERLAY/usr/lib/pkgconfig/gmodule-2.0.pc" <<'PCEOF'
prefix=/usr
libdir=${prefix}/lib
includedir=${prefix}/include
Name: GModule
Description: Dynamic module loader for GLib
Version: 2.74.7
Requires: glib-2.0
Libs: -L${libdir} -lgmodule-2.0
Cflags: -I${includedir}/glib-2.0
gmodule_supported=true
PCEOF
    cp "$OVERLAY/usr/lib/pkgconfig/gmodule-2.0.pc" "$OVERLAY/usr/lib/pkgconfig/gmodule-no-export-2.0.pc"
}

build_freetype() {
    cd "$WORK"
    rm -rf freetype-2.13.2
    tar xzf "$SOURCES/freetype-2.13.2.tar.gz"
    cd freetype-2.13.2
    PATH="/usr/local/bin:$PATH" meson setup build-i386 --cross-file "$CROSS" --prefix="$OVERLAY/usr" -Doptimization=s -Ddebug=false \
        -Ddefault_library=static -Dtests=disabled -Dharfbuzz=disabled \
        -Dbrotli=disabled -Dbzip2=disabled -Dpng=disabled -Dzlib=system \
        > "$LOGS/freetype-setup.log" 2>&1
    ninja -C build-i386 > "$LOGS/freetype-build.log" 2>&1
    meson install -C build-i386 > "$LOGS/freetype-install.log" 2>&1
    echo "freetype 2.13.2: installed $OVERLAY/usr/lib/libfreetype.a"
}

build_expat() {
    cd "$WORK"
    rm -rf expat-2.6.0
    tar xJf "$SOURCES/expat-2.6.0.tar.xz"
    cd expat-2.6.0
    CC="$CC" AR=llvm-ar RANLIB=llvm-ranlib CFLAGS="-fPIC -O2" \
        ./configure --host=i386-unknown-elf --prefix="$OVERLAY/usr" \
        --disable-shared --without-xmlwf --without-docbook \
        > "$LOGS/expat-config.log" 2>&1
    make -C lib -j4 > "$LOGS/expat-build.log" 2>&1
    cp lib/.libs/libexpat.a "$OVERLAY/usr/lib/"
    cp lib/expat.h lib/expat_external.h expat_config.h "$OVERLAY/usr/include/"
    echo "expat 2.6.0: installed $OVERLAY/usr/lib/libexpat.a"
}

build_fontconfig() {
    cd "$WORK"
    rm -rf fontconfig-2.14.2
    tar xzf "$SOURCES/fontconfig-2.14.2.tar.gz"
    cd fontconfig-2.14.2
    meson setup build-i386 --cross-file "$CROSS" --prefix=/usr --sysconfdir=/etc \
        -Doptimization=s -Ddebug=false \
        -Ddefault_library=static -Dtools=disabled -Dtests=disabled \
        -Ddoc-man=disabled -Ddoc-pdf=disabled -Ddoc-html=disabled -Dnls=disabled \
        > "$LOGS/fontconfig-setup.log" 2>&1
    ninja -C build-i386 > "$LOGS/fontconfig-build.log" 2>&1
    DESTDIR="$OVERLAY" meson install -C build-i386 > "$LOGS/fontconfig-install.log" 2>&1
    echo "fontconfig 2.14.2: installed $OVERLAY/usr/lib/libfontconfig.a"
}

build_pixman() {
    cd "$WORK"
    rm -rf pixman-0.42.2
    tar xzf "$SOURCES/pixman-0.42.2.tar.gz"
    cd pixman-0.42.2
    meson setup build-i386 --cross-file "$CROSS" --prefix="$OVERLAY/usr" -Doptimization=s -Ddebug=false \
        -Ddefault_library=static -Dtests=disabled -Dgtk=disabled \
        -Dlibpng=disabled -Dopenmp=disabled -Dtls=disabled > "$LOGS/pixman-setup.log" 2>&1
    ninja -C build-i386 > "$LOGS/pixman-build.log" 2>&1
    meson install -C build-i386 > "$LOGS/pixman-install.log" 2>&1
    echo "pixman 0.42.2: installed $OVERLAY/usr/lib/libpixman-1.a"
}

build_cairo() {
    cd "$WORK"
    rm -rf cairo-1.18.0
    tar xJf "$SOURCES/cairo-1.18.0.tar.xz"
    cd cairo-1.18.0
    python3 - <<'PYEOF'
p = 'src/cairo-ft-private.h'
s = open(p).read()
if 'typedef struct FT_Color_ FT_Color;' not in s.split('#if HAVE_FT_SVG_DOCUMENT')[0]:
    s = s.replace('#if HAVE_FT_SVG_DOCUMENT\n\ntypedef struct FT_Color_ FT_Color;\n',
                  'typedef struct FT_Color_ FT_Color;\n\n#if HAVE_FT_SVG_DOCUMENT\n')
    open(p, 'w').write(s)
PYEOF
    meson setup build-i386 --cross-file "$CROSS" --prefix="$OVERLAY/usr" -Doptimization=s -Ddebug=false \
        -Ddefault_library=static -Dtests=disabled -Dpng=disabled -Dzlib=enabled \
        -Dfreetype=enabled -Dfontconfig=enabled -Dxlib=enabled -Dxcb=disabled \
        -Dgtk_doc=false -Dglib=enabled > "$LOGS/cairo-setup.log" 2>&1
    ninja -C build-i386 src/libcairo.a util/cairo-gobject/libcairo-gobject.a \
        > "$LOGS/cairo-build.log" 2>&1
    mkdir -p "$OVERLAY/usr/include/cairo"
    cp src/cairo*.h build-i386/src/cairo-features.h build-i386/src/cairo-version.h \
        "$OVERLAY/usr/include/cairo/" 2>/dev/null || true
    printf '#define CAIRO_HAS_PNG_FUNCTIONS 0\n' >> "$OVERLAY/usr/include/cairo/cairo-features.h"
    cp util/cairo-gobject/cairo-gobject.h "$OVERLAY/usr/include/cairo/"
    cp build-i386/util/cairo-gobject/*.h "$OVERLAY/usr/include/cairo/" 2>/dev/null || true
    cp build-i386/src/libcairo.a build-i386/util/cairo-gobject/libcairo-gobject.a "$OVERLAY/usr/lib/"
    cat > "$OVERLAY/usr/lib/pkgconfig/cairo-xlib.pc" <<'PCEOF'
prefix=/usr
exec_prefix=${prefix}
libdir=${exec_prefix}/lib
includedir=${prefix}/include

Name: cairo-xlib
Description: Xlib surface backend for cairo graphics library
Version: 1.18.0
Requires: cairo x11 xext
Libs: -L${libdir} -lcairo
Cflags: -I${includedir}/cairo
PCEOF
    cat > "$OVERLAY/usr/lib/pkgconfig/cairo-xlib-xrender.pc" <<'PCEOF'
prefix=/usr
exec_prefix=${prefix}
libdir=${exec_prefix}/lib
includedir=${prefix}/include

Name: cairo-xlib-xrender
Description: Xlib Xrender surface backend for cairo graphics library
Version: 1.18.0
Requires: cairo-xlib xrender
Libs: -L${libdir} -lcairo
Cflags: -I${includedir}/cairo
PCEOF
    echo "cairo 1.18.0: installed libcairo.a + libcairo-gobject.a (xlib/xrender enabled)"
}

build_fribidi() {
    cd "$WORK"
    rm -rf fribidi-1.0.13
    tar xJf "$SOURCES/fribidi-1.0.13.tar.xz"
    cd fribidi-1.0.13
    meson setup build-i386 --cross-file "$CROSS" --prefix="$OVERLAY/usr" -Doptimization=s -Ddebug=false \
        -Ddefault_library=static -Dtests=false -Ddocs=false -Dbin=false \
        > "$LOGS/fribidi-setup.log" 2>&1
    ninja -C build-i386 > "$LOGS/fribidi-build.log" 2>&1
    meson install -C build-i386 > "$LOGS/fribidi-install.log" 2>&1
    echo "fribidi 1.0.13: installed $OVERLAY/usr/lib/libfribidi.a"
}

build_libpng() {
    cd "$WORK"
    rm -rf libpng-1.6.43
    tar xzf "$SOURCES/libpng-1.6.43.tar.gz"
    cd libpng-1.6.43
    CC="$CC" AR=llvm-ar RANLIB=llvm-ranlib CFLAGS="-fPIC -O2" \
        CPPFLAGS="-I$OVERLAY/usr/include" LDFLAGS="-L$OVERLAY/usr/lib" \
        ./configure --host=i386-unknown-elf --prefix=/usr \
        --disable-shared --enable-static --disable-tools --disable-tests \
        > "$LOGS/libpng-config.log" 2>&1
    make -j4 libpng16.la > "$LOGS/libpng-build.log" 2>&1
    cp .libs/libpng16.a "$OVERLAY/usr/lib/"
    cp png.h pngconf.h pnglibconf.h "$OVERLAY/usr/include/"
    echo "libpng 1.6.43: installed $OVERLAY/usr/lib/libpng16.a"
}

build_gdk_pixbuf() {
    cd "$WORK"
    rm -rf gdk-pixbuf-2.42.10
    tar xJf "$SOURCES/gdk-pixbuf-2.42.10.tar.xz"
    cd gdk-pixbuf-2.42.10
    meson setup build-i386 --cross-file "$CROSS" --prefix="$OVERLAY/usr" -Doptimization=s -Ddebug=false \
        -Ddefault_library=static -Dtests=false -Ddocs=false \
        -Dintrospection=disabled -Dpng=enabled -Djpeg=disabled -Dtiff=disabled \
        -Dbuiltin_loaders=png -Drelocatable=false -Dgio_sniffing=false \
        > "$LOGS/gdk-pixbuf-setup.log" 2>&1
    ninja -C build-i386 gdk-pixbuf/libgdk_pixbuf-2.0.a \
        > "$LOGS/gdk-pixbuf-build.log" 2>&1
    I="$OVERLAY/usr/include/gdk-pixbuf-2.0"
    mkdir -p "$I/gdk-pixbuf"
    cp gdk-pixbuf/*.h "$I/gdk-pixbuf/"
    cp build-i386/gdk-pixbuf/*.h "$I/gdk-pixbuf/" 2>/dev/null || true
    cp build-i386/gdk-pixbuf/libgdk_pixbuf-2.0.a "$OVERLAY/usr/lib/"
    echo "gdk-pixbuf 2.42.10: installed libgdk_pixbuf-2.0.a (built-in png loader)"
}

build_atk() {
    cd "$WORK"
    rm -rf atk-2.38.0
    tar xJf "$SOURCES/atk-2.38.0.tar.xz"
    cd atk-2.38.0
    meson setup build-i386 --cross-file "$CROSS" --prefix="$OVERLAY/usr" -Doptimization=s -Ddebug=false \
        -Ddefault_library=static -Dintrospection=false -Ddocs=false \
        > "$LOGS/atk-setup.log" 2>&1
    ninja -C build-i386 atk/libatk-1.0.a > "$LOGS/atk-build.log" 2>&1
    I="$OVERLAY/usr/include/atk-1.0"
    mkdir -p "$I/atk"
    cp atk/*.h "$I/atk/"
    cp build-i386/atk/*.h "$I/atk/" 2>/dev/null || true
    cp build-i386/atk/libatk-1.0.a "$OVERLAY/usr/lib/"
    echo "atk 2.38.0: installed libatk-1.0.a"
}

build_harfbuzz() {
    cd "$WORK"
    rm -rf harfbuzz-8.3.0
    tar xJf "$SOURCES/harfbuzz-8.3.0.tar.xz"
    cd harfbuzz-8.3.0
    meson setup build-i386 --cross-file "$CROSS" --prefix="$OVERLAY/usr" -Doptimization=s -Ddebug=false \
        -Ddefault_library=static -Dtests=disabled -Dutilities=disabled \
        -Dfreetype=enabled -Dglib=enabled -Dcairo=disabled \
        > "$LOGS/harfbuzz-setup.log" 2>&1
    ninja -C build-i386 src/libharfbuzz.a > "$LOGS/harfbuzz-build.log" 2>&1
    I="$OVERLAY/usr/include/harfbuzz"
    mkdir -p "$I"
    cp src/hb*.h "$I/"
    cp build-i386/src/hb-version.h "$I/" 2>/dev/null || true
    cp build-i386/src/libharfbuzz.a "$OVERLAY/usr/lib/"
    cat > "$OVERLAY/usr/lib/pkgconfig/harfbuzz.pc" <<'PCEOF'
prefix=/usr
libdir=${prefix}/lib
includedir=${prefix}/include

Name: harfbuzz
Description: HarfBuzz text shaping library
Version: 8.3.0
Requires.private: freetype2
Libs: -L${libdir} -lharfbuzz
Cflags: -I${includedir}/harfbuzz
PCEOF
    echo "harfbuzz 8.3.0: installed libharfbuzz.a"
}

build_pango() {
    cd "$WORK"
    rm -rf pango-1.42.4
    tar xJf "$SOURCES/pango-1.42.4.tar.xz"
    cd pango-1.42.4
    meson setup build-i386 --cross-file "$CROSS" --prefix="$OVERLAY/usr" -Doptimization=s -Ddebug=false \
        -Ddefault_library=static -Denable_docs=false -Dgir=false \
        > "$LOGS/pango-setup.log" 2>&1
    ninja -C build-i386 pango/libpango-1.0.a pango/libpangoft2-1.0.a \
        pango/libpangocairo-1.0.a > "$LOGS/pango-build.log" 2>&1
    I="$OVERLAY/usr/include/pango-1.0"
    mkdir -p "$I/pango"
    cp pango/*.h "$I/pango/"
    cp build-i386/pango/*.h "$I/pango/" 2>/dev/null || true
    cp build-i386/pango/libpango-1.0.a build-i386/pango/libpangoft2-1.0.a \
        build-i386/pango/libpangocairo-1.0.a "$OVERLAY/usr/lib/"
    cat > "$OVERLAY/usr/lib/pkgconfig/pango.pc" <<'PCEOF'
prefix=/usr
libdir=${prefix}/lib
includedir=${prefix}/include

Name: Pango
Description: Internationalized text handling
Version: 1.42.4
Requires: glib-2.0 gobject-2.0
Requires.private: freetype2 fontconfig fribidi harfbuzz
Libs: -L${libdir} -lpango-1.0
Cflags: -I${includedir}/pango-1.0
PCEOF
    cat > "$OVERLAY/usr/lib/pkgconfig/pangoft2.pc" <<'PCEOF'
prefix=/usr
libdir=${prefix}/lib
includedir=${prefix}/include

Name: Pango FT2 and Pango Fc
Description: Freetype 2.0 and fontconfig font support for Pango
Version: 1.42.4
Requires: pango freetype2 fontconfig
Libs: -L${libdir} -lpangoft2-1.0
Cflags: -I${includedir}/pango-1.0
PCEOF
    cat > "$OVERLAY/usr/lib/pkgconfig/pangocairo.pc" <<'PCEOF'
prefix=/usr
libdir=${prefix}/lib
includedir=${prefix}/include

Name: Pango Cairo
Description: Cairo rendering support for Pango
Version: 1.42.4
Requires: pango cairo
Libs: -L${libdir} -lpangocairo-1.0
Cflags: -I${includedir}/pango-1.0
PCEOF
    echo "pango 1.42.4: installed libpango-1.0.a, libpangoft2-1.0.a, libpangocairo-1.0.a"
}

build_gtk() {
    cd "$WORK"
    rm -rf gtk-3.24.38
    tar xzf "$SOURCES/gtk-3.24.38.tar.gz"
    cd gtk-3.24.38
    python3 - <<'PYEOF'
p = 'gtk/gtkdnd.c'
s = open(p).read()
old = """  else if (ev->type == GenericEvent)
    {
      XGenericEventCookie *cookie;
      XIDeviceEvent *dev;

      cookie = &ev->xcookie;
      dev = (XIDeviceEvent *) cookie->data;

      if (dev->evtype == XI_KeyPress ||
          dev->evtype == XI_KeyRelease)
        dev->event = (Window)data;
    }
"""
new = """#ifdef XINPUT_2
  else if (ev->type == GenericEvent)
    {
      XGenericEventCookie *cookie;
      XIDeviceEvent *dev;

      cookie = &ev->xcookie;
      dev = (XIDeviceEvent *) cookie->data;

      if (dev->evtype == XI_KeyPress ||
          dev->evtype == XI_KeyRelease)
        dev->event = (Window)data;
    }
#endif
"""
if old in s:
    s = s.replace(old, new, 1)
    open(p, 'w').write(s)
PYEOF
    python3 - <<'PYEOF'
p = 'gtk/gen-gtk-gresources-xml.py'
s = """#!/usr/bin/env python3
import os, sys
srcdir = sys.argv[1]
entries = []
def add(path, attrs=''):
    if os.path.exists(os.path.join(srcdir, path)):
        entries.append("    <file%s>%s</file>\\n" % (attrs, path))
add('theme/Adwaita/gtk.css', " compressed='true'")
add('theme/Adwaita/gtk-contained.css', " compressed='true'")
uipath = os.path.join(srcdir, 'ui')
if os.path.isdir(uipath):
    for f in sorted(os.listdir(uipath)):
        if f.endswith('.ui'):
            add('ui/' + f, " compressed='true'")
for size in ['16x16', '22x22', '24x24', '32x32', '48x48']:
    for cat in ['actions', 'status', 'categories']:
        d = os.path.join(srcdir, 'icons', size, cat)
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if f.endswith('.png'):
                    add('icons/%s/%s/%s' % (size, cat, f), " compressed='true'")
gesture = os.path.join(srcdir, 'gesture')
if os.path.isdir(gesture):
    for f in sorted(os.listdir(gesture)):
        if f.endswith('.symbolic.png'):
            entries.append("    <file alias='icons/64x64/actions/%s'>gesture/%s</file>\\n" % (f, f))
xml = "<?xml version='1.0' encoding='UTF-8'?>\\n<gresources>\\n  <gresource prefix='/org/gtk/libgtk'>\\n"
xml += ''.join(entries)
xml += '  </gresource>\\n</gresources>\\n'
if len(sys.argv) > 2:
    open(sys.argv[2], 'w').write(xml)
else:
    sys.stdout.write(xml)
"""
open(p, 'w').write(s)
PYEOF
    python3 - <<'PYEOF'
p = 'gtk/meson.build'
s = open(p).read()
old = "gtkresources = gnome.compile_resources('gtkresources',\n                                       gtk_gresources_xml,\n"
new = old + "                                       extra_args: ['--manual-register'],\n"
if old in s and '--manual-register' not in s:
    s = s.replace(old, new, 1)
    open(p, 'w').write(s)
PYEOF
    python3 - <<'PYEOF'
p = 'gdk/x11/meson.build'
s = open(p).read()
for src in ("  'gdkdevice-xi2.c',\n", "  'gdkdevicemanager-xi2.c',\n"):
    s = s.replace(src, "")
open(p, 'w').write(s)
PYEOF
    meson setup build-i386 --cross-file "$CROSS" --prefix="$OVERLAY/usr" -Doptimization=s -Ddebug=false \
        -Ddefault_library=static -Dtests=false -Ddemos=false -Dexamples=false \
        -Dintrospection=false -Dx11_backend=true -Dwayland_backend=false \
        -Dbroadway_backend=false -Dquartz_backend=false -Dwin32_backend=false \
        -Dcloudproviders=false -Dcolord=no -Dprofiler=false -Dtracker3=false \
        -Dgtk_doc=false -Dxinerama=no -Dlibepoxy:glx=yes -Dlibepoxy:egl=no \
        -Dlibepoxy:tests=false  \
        > "$LOGS/gtk-setup.log" 2>&1
    ninja -C build-i386 -k 0 gtk/libgtk-3.a gdk/libgdk-3.a gdk/x11/libgdk-x11.a subprojects/libepoxy/src/libepoxy.a > "$LOGS/gtk-build.log" 2>&1
    mkdir -p "$OVERLAY/usr/include/gtk-3.0/gtk" "$OVERLAY/usr/include/gtk-3.0/gdk"
    rsync -a --include='*/' --include='*.h' --exclude='*' gtk/ "$OVERLAY/usr/include/gtk-3.0/gtk/"
    rsync -a --include='*/' --include='*.h' --exclude='*' gdk/ "$OVERLAY/usr/include/gtk-3.0/gdk/"
    cp build-i386/gtk/*.h "$OVERLAY/usr/include/gtk-3.0/gtk/" 2>/dev/null || true
    cp build-i386/gdk/*.h "$OVERLAY/usr/include/gtk-3.0/gdk/" 2>/dev/null || true
    cp build-i386/gtk/libgtk-3.a build-i386/gdk/libgdk-3.a "$OVERLAY/usr/lib/"
    cp build-i386/subprojects/libepoxy/src/libepoxy.a "$OVERLAY/usr/lib/"
    echo "gtk 3.24.38: built gtk/libgtk-3.a gdk/libgdk-3.a gdk/x11/libgdk-x11.a"
}

build_gtk_guest() {
    name="$1"
    src="$2"
    W="$OVERLAY/usr"
    OUT="$ROOT/build-x86/svr4"
    mkdir -p "$OUT"
    "$CC" -Os -ffunction-sections -fdata-sections \
        -I"$W/include/gtk-3.0" -I"$W/include/glib-2.0" -I"$W/include/pango-1.0" \
        -I"$W/include/cairo" -I"$W/include/gdk-pixbuf-2.0" -I"$W/include/atk-1.0" \
        -I"$W/include/freetype2" -I"$W/include/harfbuzz" -I"$W/include/pixman-1" \
        -I"$W/include/fribidi" -c "$src" -o "$WORK/$name.o"
    REUNIX_LD_GC=1 "$CC" "$WORK/$name.o" -o "$OUT/$name" \
        "$W/lib/libgtk-3.a" "$W/lib/libgdk-3.a" \
        $("$PKG_CONFIG" --libs gtk+-3.0) \
        -latk-1.0 -latk-bridge-2.0 -lcairo-gobject -lpangoft2-1.0 \
        -lharfbuzz -lfribidi -lexpat -lepoxy -lpthread -lpcre2-8
    if [ -z "${REUNIX_KEEP_SYM:-}" ]; then
        llvm-strip "$OUT/$name"
    fi
    echo "$name: built $OUT/$name"
}

build_gtk_demo() {
    build_gtk_guest gtk3demo "$ROOT/os/user/cmd_gtk3_demo.c"
    build_gtk_guest gtk3app "$ROOT/os/user/cmd_gtk3_app.c"
    build_gtk_guest gtk3icon "$ROOT/os/user/cmd_gtk3_icon.c"
}

normalize_pc() {
    for pc in "$OVERLAY"/usr/lib/pkgconfig/*.pc; do
        [ -f "$pc" ] || continue
        python3 - "$pc" "$OVERLAY" "$ROOT" <<'PYEOF'
import sys
path, overlay, root = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(path).read()
for p in (overlay, root + '/build-x86/w3-s4', root + '/build-x86/w3'):
    s = s.replace(p + '/usr', '/usr').replace(p, '/usr')
open(path, 'w').write(s)
PYEOF
    done
}

run_stage() {
    stage="$1"
    case "$stage" in
        freetype) build_freetype ;;
        expat) build_expat ;;
        fontconfig) build_fontconfig ;;
        pixman) build_pixman ;;
        cairo) build_cairo ;;
        glib) glib_install ;;
        fribidi) build_fribidi ;;
        libpng) build_libpng ;;
        gdk-pixbuf) build_gdk_pixbuf ;;
        atk) build_atk ;;
        harfbuzz) build_harfbuzz ;;
        pango) build_pango ;;
        gtk) build_gtk ;;
        gtk-demo) build_gtk_demo ;;
        *) echo "unknown stage: $stage" >&2 ; exit 2 ;;
    esac
}

if [ "$MODE" = all ] || [ "$MODE" = chain ]; then
    sh "$ROOT/tools/w3/build-svr4-chain.sh" all > "$LOGS/base-chain.log" 2>&1
    write_cross
    write_pc_files
    for stage in freetype expat fontconfig pixman glib cairo fribidi libpng gdk-pixbuf atk harfbuzz pango gtk; do
        echo "== $stage"
        run_stage "$stage"
        normalize_pc
    done
    exit 0
fi

write_pc_files
run_stage "$MODE"
normalize_pc
