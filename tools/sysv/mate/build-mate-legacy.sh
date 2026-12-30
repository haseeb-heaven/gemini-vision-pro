#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
#
# Cross-build the MATE 1.10 desktop stack for AT&T SVR4.2 (UnixWare 1.0) over
# the ReUnix GTK 3 chain.  MATE 1.10 is the 1.8-1.10 era release series whose
# session, panel and settings daemon talk to the session bus through dbus-glib
# (libdbus) instead of the modern GDBus-only stack, so it is evaluated as an
# alternative to MATE 1.28 on the System V track.
#
# Every component is built from a pinned upstream release tag archive
# (sources-legacy.sha256) with the documented patch series in
# tools/sysv/mate/patches-legacy/<component>/ applied.  Upstream licenses stay
# verbatim in the staged prefix.
#
# usage: tools/sysv/mate/build-mate-legacy.sh [prefix|deps|common|libmateweather|libmatekbd|mate-desktop|mate-menus|marco|mate-session-manager|mate-panel|mate-settings-daemon|caja|schemas|all]
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd)
MODE="${1:-all}"
WORK="${REUNIX_MATE_LEGACY_WORK:-$HOME/.capy/work/reunix-mate/legacy-work}"
SOURCES="${REUNIX_MATE_LEGACY_SOURCES:-$HOME/.capy/work/reunix-mate/sources-legacy}"
DEPS_SOURCES="${REUNIX_MATE_DEPS_SOURCES:-$HOME/.capy/work/reunix-mate/sources-deps}"
BASE_PREFIX="$ROOT/build-x86/mate-s4"
PREFIX="${REUNIX_MATE_LEGACY_PREFIX:-$ROOT/build-x86/mate-legacy-s4}"
SYSROOT="$ROOT/build-x86/sysroot-s4"
OUT="$ROOT/build-x86/svr4"
CC="$ROOT/tools/w3/i386-reunix-cc"
PKG_CONFIG="$ROOT/tools/w3/i386-reunix-pkg-config"
PATCHDIR="$ROOT/tools/sysv/mate/patches-legacy"
LOGS="$PREFIX/logs"
CROSS_FLAGS="-I/opt/homebrew/opt/llvm/include -fcommon -Wno-error=implicit-function-declaration -Wno-error=incompatible-pointer-types -Wno-error=incompatible-function-pointer-types -Wno-error=int-conversion -DGLIB_VERSION_2_84=0x7E7E00"

mkdir -p "$WORK/src" "$WORK/bin" "$PREFIX/usr/lib/pkgconfig" "$PREFIX/usr/include" "$LOGS" "$OUT"

export REUNIX_W3_PREFIX="$PREFIX"
export REUNIX_SYSROOT="$SYSROOT"
export CC AR=llvm-ar RANLIB=llvm-ranlib PKG_CONFIG
export LDFLAGS="-L/opt/homebrew/opt/llvm/lib"
export CPPFLAGS="$CROSS_FLAGS"
export ACLOCAL_PATH="$PREFIX/usr/share/aclocal"
export ACLOCAL_FLAGS="-I $PREFIX/usr/share/aclocal"
export ITSTOOL=true XMLLINT=true
export PATH="$WORK/bin:$PATH"
if [ -x /usr/local/bin/glib-compile-schemas ]; then
    export GLIB_COMPILE_SCHEMAS=/usr/local/bin/glib-compile-schemas
fi
if [ -x /usr/local/bin/glib-compile-resources ]; then
    export GLIB_COMPILE_RESOURCES=/usr/local/bin/glib-compile-resources
fi

verify_sources() {
    manifest="$ROOT/tools/sysv/mate/sources-legacy.sha256"
    mkdir -p "$SOURCES"
    failed=0
    while read -r checksum file url; do
        case "$checksum" in ''|'#'*) continue ;; esac
        target="$SOURCES/$file"
        if [ ! -f "$target" ]; then
            curl -fsSL -o "$target" "$url" || { echo "FAIL $file: download failed" >&2; failed=$((failed + 1)); continue; }
        fi
        actual=$(shasum -a 256 "$target" | awk '{print $1}')
        if [ "$actual" != "$checksum" ]; then
            echo "FAIL $file: sha256 $actual != $checksum" >&2
            failed=$((failed + 1))
        fi
    done < "$manifest"
    [ "$failed" -eq 0 ] || exit 1
}

extract() {
    name="$1"
    archive="$2"
    srcdir="${3:-$SOURCES}"
    dest="$WORK/src/$name"
    if [ ! -d "$dest" ]; then
        mkdir -p "$dest"
        case "$archive" in
            *.tar.gz) tar xzf "$srcdir/$archive" --strip-components=1 -C "$dest" ;;
            *.tar.bz2) tar xjf "$srcdir/$archive" --strip-components=1 -C "$dest" ;;
            *.tar.xz) tar xJf "$srcdir/$archive" --strip-components=1 -C "$dest" ;;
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

ensure_sysroot() {
    if [ ! -f "$SYSROOT/usr/lib/libc.a" ] || \
            find "$ROOT/os/user/posix_shim.c" "$ROOT/os/user/sysroot/include/X11/Xlib.h" -newer "$SYSROOT/usr/lib/libc.a" 2>/dev/null | grep -q .; then
        sh "$ROOT/tools/w3/build-svr4-sysroot.sh" > "$LOGS/sysroot.log" 2>&1
    fi
}

ensure_tool_shims() {
    [ -f "$WORK/bin/automake-1.15" ] || ln -sf /opt/homebrew/bin/automake "$WORK/bin/automake-1.15"
    [ -f "$WORK/bin/aclocal-1.15" ] || ln -sf /opt/homebrew/bin/aclocal "$WORK/bin/aclocal-1.15"
    [ -f "$WORK/bin/libtoolize" ] || ln -sf /opt/homebrew/bin/glibtoolize "$WORK/bin/libtoolize"
    [ -f "$WORK/bin/perl" ] || ln -sf /usr/bin/perl5.34 "$WORK/bin/perl"
    if [ ! -f "$WORK/bin/gtkdocize" ]; then
        cat > "$WORK/bin/gtkdocize" <<'EOF'
#!/bin/sh
case "$1" in --version) echo "gtk-doc 1.34"; exit 0 ;; esac
: > gtk-doc.make
exit 0
EOF
        chmod +x "$WORK/bin/gtkdocize"
    fi
    if [ ! -f "$WORK/bin/yelp-build" ]; then
        printf '#!/bin/sh\nexit 0\n' > "$WORK/bin/yelp-build"
        chmod +x "$WORK/bin/yelp-build"
    fi
    if [ ! -f "$WORK/bin/zenity" ]; then
        printf '#!/bin/sh\nexit 0\n' > "$WORK/bin/zenity"
        chmod +x "$WORK/bin/zenity"
    fi
    # dbus-binding-tool is a host build tool (the staged prefix copy is an
    # SVR4 binary and cannot run on the build host).
    if [ ! -x "$WORK/bin/dbus-binding-tool" ]; then
        host_dbt=""
        for cand in \
            "$HOME/.capy/work/reunix-mate/dbus-glib-host/dbus/dbus-binding-tool" \
            "$(command -v dbus-binding-tool 2>/dev/null || true)"; do
            if [ -n "$cand" ] && [ -x "$cand" ] && \
                    "$cand" --version 2>/dev/null | grep -q 'D-BUS Binding Tool'; then
                host_dbt="$cand"
                break
            fi
        done
        if [ -n "$host_dbt" ]; then
            ln -sf "$host_dbt" "$WORK/bin/dbus-binding-tool"
        else
            echo "WARN: host dbus-binding-tool not found; mate-session-manager glue generation will fail" >&2
        fi
    fi
}

ensure_prefix() {
    if [ ! -f "$PREFIX/usr/lib/libgtk-3.a" ]; then
        if [ ! -f "$BASE_PREFIX/usr/lib/libgtk-3.a" ]; then
            echo "GTK 3 chain missing in $BASE_PREFIX; building via build-mate.sh overlay" >&2
            sh "$ROOT/tools/sysv/mate/build-mate.sh" overlay > "$LOGS/base-overlay.log" 2>&1
        fi
        rsync -a "$BASE_PREFIX/usr/" "$PREFIX/usr/"
        # Modern MATE 1.28 components staged in the shared prefix must not
        # shadow the 1.10 headers, libraries and pkg-config modules.
        rm -f "$PREFIX"/usr/lib/libmate-desktop-2.a "$PREFIX"/usr/lib/libmate-menu.a \
              "$PREFIX"/usr/lib/libmateweather.a "$PREFIX"/usr/lib/libgtksourceview-4.a \
              "$PREFIX"/usr/lib/libpeas*.a "$PREFIX"/usr/lib/libvte-2.91.a \
              "$PREFIX"/usr/lib/libmarco-private.a
        rm -rf "$PREFIX"/usr/include/mate-desktop-2.0 "$PREFIX"/usr/include/mate-menu \
               "$PREFIX"/usr/include/mate-menus "$PREFIX"/usr/include/libmateweather \
               "$PREFIX"/usr/include/gtksourceview-4 "$PREFIX"/usr/include/libpeas-1.0 \
               "$PREFIX"/usr/include/vte-2.91 "$PREFIX"/usr/include/pluma
        rm -f "$PREFIX"/usr/lib/pkgconfig/mate-desktop-2.0.pc \
              "$PREFIX"/usr/lib/pkgconfig/libmate-menu.pc \
              "$PREFIX"/usr/lib/pkgconfig/mateweather.pc \
              "$PREFIX"/usr/lib/pkgconfig/gtksourceview-4.pc \
              "$PREFIX"/usr/lib/pkgconfig/libpeas*.pc \
              "$PREFIX"/usr/lib/pkgconfig/vte-2.91.pc \
              "$PREFIX"/usr/lib/pkgconfig/pluma.pc
    fi
    if [ ! -f "$PREFIX/usr/share/aclocal/reunix-docs-stub.m4" ]; then
        cat > "$PREFIX/usr/share/aclocal/reunix-docs-stub.m4" <<'EOF'
dnl ReUnix: minimal gtk-doc/yelp macros for cross builds with documentation disabled.
AC_DEFUN([GTK_DOC_CHECK],[
  AC_ARG_ENABLE([gtk-doc],
    [AS_HELP_STRING([--enable-gtk-doc],[use gtk-doc to build documentation])],
    [enable_gtk_doc=$enableval],[enable_gtk_doc=no])
  AM_CONDITIONAL([ENABLE_GTK_DOC],[test "x$enable_gtk_doc" = "xyes"])
  AC_SUBST([GTK_DOC_USE_LIBTOOL],[yes])
  AC_SUBST([GTK_DOC_BUILD_HTML],[no])
  AC_SUBST([GTK_DOC_BUILD_PDF],[no])
])
AC_DEFUN([YELP_HELP_INIT],[
  AC_SUBST([YELP_HELP_RULES],[])
  AC_SUBST([HELP_ID],[])
])
EOF
    fi
    : > "$PREFIX/usr/share/aclocal/gtk-doc.m4"
    : > "$PREFIX/usr/share/aclocal/yelp.m4"
    # Compatibility pkg-config modules staged by the modern overlay; the
    # shared prefix copy does not always carry them.
    for pc in gdk-x11-3.0.pc gthread-2.0.pc gmodule-export-2.0.pc; do
        if [ ! -f "$PREFIX/usr/lib/pkgconfig/$pc" ] && [ -f "$ROOT/tools/sysv/mate/pkgconfig/$pc" ]; then
            cp "$ROOT/tools/sysv/mate/pkgconfig/$pc" "$PREFIX/usr/lib/pkgconfig/$pc"
        fi
    done
    # marco 1.10's configure requires a pangoxft module even though only the
    # core Pango API is compiled; the ReUnix Pango uses cairo/ft2, not Xft.
    if [ ! -f "$PREFIX/usr/lib/pkgconfig/pangoxft.pc" ]; then
        cat > "$PREFIX/usr/lib/pkgconfig/pangoxft.pc" <<'EOF'
prefix=/usr
exec_prefix=${prefix}
libdir=${prefix}/lib
includedir=${prefix}/include

Name: Pango Xft
Description: PangoXft (ReUnix compatibility)
Version: 1.42.4
Requires: pango pangoft2
Libs:
Cflags: -I${includedir}/pango-1.0
EOF
    fi
    # libunique 3.0's configure probes the old gtk+-x11-3.0 backend module.
    if [ ! -f "$PREFIX/usr/lib/pkgconfig/gtk+-x11-3.0.pc" ]; then
        cat > "$PREFIX/usr/lib/pkgconfig/gtk+-x11-3.0.pc" <<'EOF'
prefix=/usr
exec_prefix=${prefix}
libdir=${prefix}/lib
includedir=${prefix}/include

Name: GTK+ X11
Description: GTK+ 3 X11 backend (ReUnix compatibility)
Version: 3.24.38
Requires: gtk+-3.0
Libs:
Cflags:
EOF
    fi
    # The staged glib-2.0.pc omits the host code-generator variables that
    # older autotools module rules (AM_PATH_GLIB_2_0) read.
    if [ -f "$PREFIX/usr/lib/pkgconfig/glib-2.0.pc" ] && \
            ! grep -q '^glib_genmarshal=' "$PREFIX/usr/lib/pkgconfig/glib-2.0.pc"; then
        cat >> "$PREFIX/usr/lib/pkgconfig/glib-2.0.pc" <<'EOF'
glib_genmarshal=/opt/homebrew/bin/glib-genmarshal
gobject_query=/opt/homebrew/bin/gobject-query
glib_mkenums=/opt/homebrew/bin/glib-mkenums
EOF
    fi
    # dbus/dbus.h resolves to the sysroot stub ahead of the dbus-1.0
    # include directory because the cross driver puts the overlay include
    # path first; stage the real dbus 1.14 headers under the overlay so both
    # include paths see the same definitions.
    if [ ! -d "$PREFIX/usr/include/dbus" ]; then
        mkdir -p "$PREFIX/usr/include/dbus"
        cp "$PREFIX/usr/include/dbus-1.0/dbus/"*.h "$PREFIX/usr/include/dbus/"
        cp "$PREFIX/usr/lib/dbus-1.0/include/dbus/"*.h "$PREFIX/usr/include/dbus/" 2>/dev/null || true
    fi
    # libcanberra no-op shim (marco links it for the bell/sound events).
    if [ ! -f "$PREFIX/usr/lib/libcanberra-gtk3.a" ]; then
        "$CC" -Os -c "$ROOT/tools/sysv/mate/legacy-compat/libcanberra-stub.c" \
            -I"$ROOT/tools/sysv/mate/legacy-compat" -o "$WORK/libcanberra-stub.o"
        llvm-ar rcs "$PREFIX/usr/lib/libcanberra-gtk3.a" "$WORK/libcanberra-stub.o"
        llvm-ar rcs "$PREFIX/usr/lib/libcanberra.a" "$WORK/libcanberra-stub.o"
        cp "$ROOT/tools/sysv/mate/legacy-compat/canberra-gtk.h" "$PREFIX/usr/include/canberra-gtk.h"
        cp "$ROOT/tools/sysv/mate/legacy-compat/canberra-gtk.h" "$PREFIX/usr/include/canberra.h"
        for mod in libcanberra-gtk3 libcanberra; do
            cat > "$PREFIX/usr/lib/pkgconfig/$mod.pc" <<'EOF'
prefix=/usr
libdir=${prefix}/lib
includedir=${prefix}/include

Name: libcanberra
Description: libcanberra (ReUnix no-op compatibility)
Version: 0.30
Requires: gtk+-3.0
Libs: -L${libdir} -lcanberra-gtk3
Cflags: -I${includedir}
EOF
        done
    fi
    # librsvg no-op shim (mate-panel's clock applet draws its face from SVG).
    if [ ! -f "$PREFIX/usr/lib/librsvg-2.a" ]; then
        mkdir -p "$PREFIX/usr/include/librsvg"
        cp "$ROOT/tools/sysv/mate/legacy-compat/rsvg.h" "$ROOT/tools/sysv/mate/legacy-compat/rsvg-cairo.h" \
            "$PREFIX/usr/include/librsvg/"
        "$CC" -Os -c "$ROOT/tools/sysv/mate/legacy-compat/librsvg-stub.c" -o "$WORK/librsvg-stub.o"
        llvm-ar rcs "$PREFIX/usr/lib/librsvg-2.a" "$WORK/librsvg-stub.o"
        cat > "$PREFIX/usr/lib/pkgconfig/librsvg-2.0.pc" <<'EOF'
prefix=/usr
libdir=${prefix}/lib
includedir=${prefix}/include

Name: librsvg
Description: librsvg (ReUnix no-op compatibility)
Version: 2.40.0
Requires: glib-2.0 gdk-pixbuf-2.0 cairo
Libs: -L${libdir} -lrsvg-2
Cflags: -I${includedir}
EOF
    fi
}

build_common() {
    ensure_prefix
    ensure_tool_shims
    name=mate-common-1.10.0
    extract "$name" "$name.tar.gz"
    dir="$WORK/src/$name"
    (cd "$dir" && autoreconf -fi > "$LOGS/mate-common-autogen.log" 2>&1 \
        && ./configure --prefix="$WORK/install-common" --host=i386-pc-sysv4 --build=arm-apple-darwin > "$LOGS/mate-common-configure.log" 2>&1 \
        && make install > "$LOGS/mate-common-install.log" 2>&1)
    cp -R "$WORK/install-common/share/aclocal/." "$PREFIX/usr/share/aclocal/"
    cp "$WORK/install-common/bin/mate-autogen" "$WORK/install-common/bin/mate-doc-common" "$WORK/bin/"
    chmod +x "$WORK/bin/mate-autogen" "$WORK/bin/mate-doc-common"
    echo "built mate-common 1.10.0"
}

build_libxklavier() {
    ensure_prefix
    name=libxklavier-5.4
    extract "$name" "$name.tar.bz2" "$DEPS_SOURCES"
    dir="$WORK/src/$name"
    if [ ! -f "$PREFIX/usr/lib/libxklavier.a" ]; then
        (cd "$dir" && ./configure --host=i386-pc-sysv4 --build=arm-apple-darwin --prefix=/usr \
            --disable-shared --enable-static --disable-nls --disable-gtk-doc --disable-introspection \
            > "$LOGS/libxklavier-configure.log" 2>&1 \
            && make -j4 > "$LOGS/libxklavier-build.log" 2>&1 \
            && make install DESTDIR="$PREFIX" > "$LOGS/libxklavier-install.log" 2>&1)
    fi
    echo "built libxklavier 5.4"
}

build_libunique() {
    ensure_prefix
    name=libunique-3.0.2
    extract "$name" "$name.tar.xz"
    dir="$WORK/src/$name"
    apply_patches libunique "$dir"
    if [ ! -f "$dir/configure" ] || [ "$dir/configure.ac" -nt "$dir/configure" ]; then
        (cd "$dir" && autoreconf -fi > "$LOGS/libunique-autogen.log" 2>&1)
    fi
    if [ ! -f "$PREFIX/usr/lib/libunique-3.0.a" ]; then
        (cd "$dir" && ./configure --prefix=/usr --host=i386-pc-sysv4 --build=arm-apple-darwin \
            --disable-shared --enable-static --disable-nls --disable-gtk-doc \
            --disable-introspection --disable-bash-completion --disable-dbus \
            > "$LOGS/libunique-configure.log" 2>&1 \
            && make -j4 > "$LOGS/libunique-build.log" 2>&1 \
            && make install DESTDIR="$PREFIX" > "$LOGS/libunique-install.log" 2>&1)
    fi
    echo "built libunique 3.0.2"
}

ensure_deps() {
    ensure_prefix
    ensure_tool_shims
    if [ ! -f "$PREFIX/usr/lib/libnotify.a" ]; then
        echo "missing libnotify.a in $PREFIX; build it with tools/sysv/mate/build-mate-deps.sh libnotify" >&2
        exit 1
    fi
    build_libxklavier
    build_libunique
}

run_autogen() {
    dir="$1"
    name="$2"
    shift 2
    if [ ! -x "$dir/configure" ]; then
        (cd "$dir" && ./autogen.sh "$@" > "$LOGS/$name-autogen.log" 2>&1)
    else
        (cd "$dir" && ./configure "$@" > "$LOGS/$name-configure.log" 2>&1)
    fi
}

build_libmateweather() {
    ensure_deps
    name=libmateweather-1.10.0
    extract "$name" "$name.tar.gz"
    dir="$WORK/src/$name"
    apply_patches libmateweather "$dir"
    run_autogen "$dir" "$name" --prefix=/usr --host=i386-pc-sysv4 --build=arm-apple-darwin \
        --with-gtk=3.0 --disable-shared --enable-static --disable-nls --disable-gtk-doc \
        --disable-schemas-compile --disable-python --disable-introspection
    (cd "$dir" && make -j4 > "$LOGS/$name-build.log" 2>&1 \
        && make install DESTDIR="$PREFIX" > "$LOGS/$name-install.log" 2>&1)
    echo "built libmateweather 1.10.0"
}

build_libmatekbd() {
    ensure_deps
    name=libmatekbd-1.10.1
    extract "$name" "$name.tar.gz"
    dir="$WORK/src/$name"
    apply_patches libmatekbd "$dir"
    run_autogen "$dir" "$name" --prefix=/usr --host=i386-pc-sysv4 --build=arm-apple-darwin \
        --with-gtk=3.0 --disable-shared --enable-static --disable-nls --disable-gtk-doc \
        --disable-schemas-compile --disable-introspection
    # Skip the test directory: its binaries link XKB entry points the ReUnix
    # Xlib stub does not provide (the libraries themselves build cleanly).
    (cd "$dir" && make -C libmatekbd -j4 > "$LOGS/$name-build.log" 2>&1 \
        && make -C libmatekbd install DESTDIR="$PREFIX" > "$LOGS/$name-install.log" 2>&1)
    cp "$dir/libmatekbd.pc" "$dir/libmatekbdui.pc" "$PREFIX/usr/lib/pkgconfig/" 2>/dev/null || true
    echo "built libmatekbd 1.10.1"
}

build_mate_desktop() {
    ensure_deps
    name=mate-desktop-1.10.2
    extract "$name" "$name.tar.gz"
    dir="$WORK/src/$name"
    apply_patches mate-desktop "$dir"
    run_autogen "$dir" "$name" --prefix=/usr --host=i386-pc-sysv4 --build=arm-apple-darwin \
        --with-gtk=3.0 --disable-shared --enable-static --disable-nls --disable-gtk-doc \
        --disable-schemas-compile --disable-user-guide --disable-mate-about \
        --disable-mate-conf-import --disable-mpaste --enable-introspection=no
    (cd "$dir" && make -j4 > "$LOGS/$name-build.log" 2>&1 \
        && make install DESTDIR="$PREFIX" > "$LOGS/$name-install.log" 2>&1)
    echo "built mate-desktop 1.10.2"
}

build_mate_menus() {
    ensure_deps
    name=mate-menus-1.10.1
    extract "$name" "$name.tar.gz"
    dir="$WORK/src/$name"
    apply_patches mate-menus "$dir"
    run_autogen "$dir" "$name" --prefix=/usr --host=i386-pc-sysv4 --build=arm-apple-darwin \
        --disable-shared --enable-static --disable-nls --disable-python --disable-introspection
    # Build only the libmenu library; the tree's spec test binary links GIO
    # without gmodule (GThread/GModule live inside libglib on ReUnix).
    (cd "$dir" && make -C libmenu -j4 > "$LOGS/$name-build.log" 2>&1)
    mkdir -p "$PREFIX/usr/include/mate-menu" "$PREFIX/usr/include/mate-menus"
    cp "$dir"/libmenu/*.h "$PREFIX/usr/include/mate-menu/" 2>/dev/null || true
    cp "$dir"/libmenu/*.h "$PREFIX/usr/include/mate-menus/" 2>/dev/null || true
    cp "$dir"/libmenu/.libs/libmate-menu.a "$PREFIX/usr/lib/"
    cp "$dir"/libmenu/libmate-menu.pc "$PREFIX/usr/lib/pkgconfig/" 2>/dev/null || true
    cp "$dir"/COPYING "$dir"/COPYING.LIB "$PREFIX/usr/lib/" 2>/dev/null || true
    echo "built mate-menus 1.10.1 (libmate-menu.a)"
}

build_marco() {
    ensure_deps
    name=marco-1.10.3
    extract "$name" "$name.tar.gz"
    dir="$WORK/src/$name"
    apply_patches marco "$dir"
    run_autogen "$dir" "$name" --prefix=/usr --host=i386-pc-sysv4 --build=arm-apple-darwin \
        --with-gtk=3.0 --disable-shared --enable-static --disable-nls --disable-gtk-doc \
        --disable-schemas-compile --disable-introspection \
        --disable-sm --disable-startup-notification --disable-compositor \
        --disable-xsync --disable-render --disable-shape --disable-xinerama
    (cd "$dir" && make -j4 > "$LOGS/$name-build.log" 2>&1 \
        && make install DESTDIR="$PREFIX" > "$LOGS/$name-install.log" 2>&1)
    cp "$dir/src/marco" "$OUT/mate-legacy-marco"
    cp "$dir/src/themes/Splint/metacity-theme-1.xml" "$OUT/mate-legacy-theme.xml"
    echo "built marco 1.10.3"
}

build_mate_session() {
    ensure_deps
    name=mate-session-manager-1.10.3
    extract "$name" "$name.tar.gz"
    dir="$WORK/src/$name"
    apply_patches mate-session-manager "$dir"
    run_autogen "$dir" "$name" --prefix=/usr --host=i386-pc-sysv4 --build=arm-apple-darwin \
        --with-gtk=3.0 --disable-shared --enable-static --disable-nls --disable-gtk-doc \
        --disable-schemas-compile --disable-introspection --disable-docbook-docs \
        --disable-sm --disable-systemd --disable-elogind
    # Build only the session binary; the test binaries link GIO with an
    # order the static archive resolver does not satisfy.
    (cd "$dir" && make -C mate-session mate-session > "$LOGS/$name-build.log" 2>&1)
    cp "$dir/mate-session/mate-session" "$OUT/mate-legacy-session"
    echo "built mate-session-manager 1.10.3"
}

build_mate_panel() {
    ensure_deps
    name=mate-panel-1.10.1
    extract "$name" "$name.tar.gz"
    dir="$WORK/src/$name"
    apply_patches mate-panel "$dir"
    run_autogen "$dir" "$name" --prefix=/usr --host=i386-pc-sysv4 --build=arm-apple-darwin \
        --with-gtk=3.0 --disable-shared --enable-static --disable-nls --disable-gtk-doc \
        --disable-schemas-compile --disable-introspection --disable-docbook-docs \
        --with-in-process-applets=all
    # Build the panel plus its in-process applets; skip the helper test
    # programs whose static link order does not satisfy GIO/gmodule.
    (cd "$dir" && make -C mate-panel mate-panel -j4 > "$LOGS/$name-build.log" 2>&1)
    cp "$dir/mate-panel/mate-panel" "$OUT/mate-legacy-panel"
    echo "built mate-panel 1.10.1"
}

build_mate_settings_daemon() {
    ensure_deps
    name=mate-settings-daemon-1.10.3
    extract "$name" "$name.tar.gz"
    dir="$WORK/src/$name"
    apply_patches mate-settings-daemon "$dir"
    run_autogen "$dir" "$name" --prefix=/usr --host=i386-pc-sysv4 --build=arm-apple-darwin \
        --with-gtk=3.0 --disable-shared --enable-static --disable-nls --disable-gtk-doc \
        --disable-schemas-compile --disable-introspection --disable-docbook-docs \
        --disable-pulse --without-libcanberra --without-libmatemixer --disable-smartcard-support \
        --disable-polkit --disable-rfkill --disable-smartcard
    (cd "$dir" && make -j4 > "$LOGS/$name-build.log" 2>&1 \
        && make install DESTDIR="$PREFIX" > "$LOGS/$name-install.log" 2>&1)
    cp "$PREFIX/usr/libexec/mate-settings-daemon" "$OUT/mate-legacy-settings-daemon"
    echo "built mate-settings-daemon 1.10.3"
}

build_caja() {
    ensure_deps
    name=caja-1.10.4
    extract "$name" "$name.tar.gz"
    dir="$WORK/src/$name"
    apply_patches caja "$dir"
    run_autogen "$dir" "$name" --prefix=/usr --host=i386-pc-sysv4 --build=arm-apple-darwin \
        --with-gtk=3.0 --disable-shared --enable-static --disable-nls --disable-gtk-doc \
        --disable-schemas-compile --disable-introspection --disable-docbook-docs \
        --disable-gvfs --without-gvfs --disable-selinux --disable-packagekit --disable-spell
    (cd "$dir" && make -j4 > "$LOGS/$name-build.log" 2>&1 \
        && make install DESTDIR="$PREFIX" UPDATE_MIME_DATABASE=true \
        UPDATE_DESKTOP_DATABASE=true UPDATE_ICON_CACHE=true > "$LOGS/$name-install.log" 2>&1)
    cp "$PREFIX/usr/bin/caja" "$OUT/mate-legacy-caja"
    echo "built caja 1.10.4"
}

build_schemas() {
    dir="$WORK/src/schemas"
    rm -rf "$dir"
    mkdir -p "$dir"
    # mate-panel's schema templates need glib-mkenums expansion in data/ and
    # the panel applets generate their own schema files at build time.
    if [ -d "$WORK/src/mate-panel-1.10.1/data" ]; then
        (cd "$WORK/src/mate-panel-1.10.1" && make -C data > "$LOGS/mate-panel-data.log" 2>&1) || true
    fi
    if [ -d "$WORK/src/mate-session-manager-1.10.3/data" ]; then
        (cd "$WORK/src/mate-session-manager-1.10.3" && make -C data > "$LOGS/mate-session-data.log" 2>&1) || true
    fi
    if [ -f "$WORK/src/mate-panel-1.10.1/data/org.mate.panel.enums.xml" ]; then
        cp "$WORK/src/mate-panel-1.10.1/data/org.mate.panel.enums.xml" "$dir/"
    fi
    for comp in mate-desktop-1.10.2 marco-1.10.3 mate-session-manager-1.10.3 \
            mate-panel-1.10.1 mate-settings-daemon-1.10.3 caja-1.10.4; do
        find "$WORK/src/$comp" -name '*.gschema.xml' 2>/dev/null | while read -r f; do
            cp "$f" "$dir/$(basename "$f" .in)"
        done
    done
    for f in "$dir"/org.mate.background.gschema.xml; do
        [ -f "$f" ] || continue
        sed -i.bak -e 's/@GETTEXT_PACKAGE@/mate-desktop/' "$f" && rm -f "$f.bak"
    done
    glib-compile-schemas "$dir" > "$LOGS/schemas.log" 2>&1 || true
    if [ -f "$dir/gschemas.compiled" ]; then
        cp "$dir/gschemas.compiled" "$OUT/mate-legacy-gschemas.compiled"
        echo "built legacy GSettings schema bundle"
    else
        echo "WARN: legacy schema bundle did not compile" >&2
    fi
}

verify_sources
ensure_sysroot
ensure_prefix

case "$MODE" in
    prefix) ensure_prefix ;;
    deps) ensure_deps ;;
    common) build_common ;;
    libmateweather) build_libmateweather ;;
    libmatekbd) build_libmatekbd ;;
    mate-desktop) build_mate_desktop ;;
    mate-menus) build_mate_menus ;;
    marco) build_marco ;;
    mate-session-manager) build_mate_session ;;
    mate-panel) build_mate_panel ;;
    mate-settings-daemon) build_mate_settings_daemon ;;
    caja) build_caja ;;
    schemas) build_schemas ;;
    all)
        build_common
        ensure_deps
        build_libmateweather
        build_libmatekbd
        build_mate_desktop
        build_mate_menus
        build_marco
        build_mate_session
        build_mate_panel
        build_mate_settings_daemon
        build_caja
        build_schemas
        ;;
    *)
        echo "unknown mode: $MODE" >&2
        exit 2
        ;;
esac
