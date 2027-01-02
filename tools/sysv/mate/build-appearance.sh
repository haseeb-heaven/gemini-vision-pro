#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Build the ReUnix Modern (AT&T SVR4.2 / UnixWare 1.0) MATE desktop appearance
# set from pinned upstream release tarballs (issue #573):
#   - hicolor fallback + MATE / Menta icon themes (hicolor-icon-theme 0.17,
#     mate-icon-theme 1.28.0)
#   - Menta GTK 3 + Marco theme (mate-themes 3.22.26)
#   - ReUnix wallpaper from mate-backgrounds 1.28.0
#   - GSettings defaults compiled with the org.mate.* schema overrides, the
#     matching dconf profile, and the GLib keyfile defaults
#     (/etc/glib-2.0/settings/defaults) used with GSETTINGS_BACKEND=keyfile
#   - the static GTK 3 mate-appearance-probe for the guest test
#
# Upstream COPYING files stay verbatim under
# /usr/share/doc/reunix-appearance/ in the staged appearance tree.
#
# usage: tools/sysv/mate/build-appearance.sh [all|fetch|assets|schemas|probe]
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd)
MODE="${1:-all}"
WORK="${REUNIX_MATE_WORK:-$HOME/.capy/work/reunix-mate}"
SOURCES="${REUNIX_MATE_APPEARANCE_SOURCES:-$WORK/appearance-sources}"
PREFIX="${REUNIX_W3_PREFIX:-$ROOT/build-x86/mate-s4}"
OUT="${REUNIX_SVR4_OUT:-$ROOT/build-x86/svr4}"
ASSETS="$OUT/appearance"
ASSET_WORK="$WORK/appearance-work"
MANIFEST="$ROOT/tools/sysv/mate/appearance.sha256"
PATCH_GSCHEMAS="$ROOT/tools/sysv/mate/gschemas"
DCONF_DIR="$ROOT/tools/sysv/mate/dconf"
KEYFILE_DIR="$ROOT/tools/sysv/mate/keyfile"
CC="$ROOT/tools/w3/i386-reunix-cc"
SYSROOT="$ROOT/build-x86/sysroot-s4"

mkdir -p "$WORK" "$SOURCES" "$OUT"

sha256_of() {
    if command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        sha256sum "$1" | awk '{print $1}'
    fi
}

find_compiler_tool() {
    if command -v "$1" >/dev/null 2>&1; then
        command -v "$1"
    elif [ -x "/opt/homebrew/bin/$1" ]; then
        echo "/opt/homebrew/bin/$1"
    else
        echo "$1"
    fi
}

fetch_appearance() {
    failed=0
    count=0
    while read -r checksum file url; do
        case "$checksum" in ''|'#'*) continue ;; esac
        target="$SOURCES/$file"
        if [ ! -f "$target" ]; then
            echo "fetch $file"
            curl -fsSL -o "$target" "$url" || { echo "FAIL $file: download failed" >&2; failed=$((failed + 1)); continue; }
        fi
        actual=$(sha256_of "$target")
        if [ "$actual" != "$checksum" ]; then
            echo "FAIL $file: sha256 $actual != $checksum" >&2
            failed=$((failed + 1))
            continue
        fi
        echo "OK   $file"
        count=$((count + 1))
    done < "$MANIFEST"
    if [ "$failed" -ne 0 ]; then
        echo "error: $failed appearance source(s) failed verification" >&2
        exit 1
    fi
    echo "Verified $count appearance sources in $SOURCES."
}

extract_asset() {
    name="$1"
    tarball="$SOURCES/$(basename "$name")"
    dir="$ASSET_WORK/src/$2"
    if [ ! -d "$dir" ]; then
        mkdir -p "$ASSET_WORK/src"
        tar xf "$tarball" -C "$ASSET_WORK/src"
    fi
}

copy_tree() {
    src="$1"
    dst="$2"
    mkdir -p "$dst"
    cp -R "$src/." "$dst/"
    find "$dst" -name 'Makefile*' -delete
}

# The guest GTK stack's gdk-pixbuf has only the built-in PNG loader, so the
# Menta metacity theme's SVG button icons are rasterized to 24x24 PNGs at
# staging time.  patches/mate-themes/0001 points the theme XML at the PNGs.
stage_menta_metacity() {
    theme="$ASSETS/usr/share/themes/Menta"
    dir="$theme/metacity-1"
    [ -d "$dir" ] || return 0
    if grep -q '\.svg"' "$dir/metacity-theme-1.xml" 2>/dev/null; then
        patch -d "$theme" -p1 -s \
            < "$ROOT/tools/sysv/mate/patches/mate-themes/0001-rasterize-svg-button-icons.patch"
    fi
    for svg in "$dir"/*.svg; do
        [ -f "$svg" ] || continue
        png="${svg%.svg}.png"
        if command -v rsvg-convert >/dev/null 2>&1; then
            rsvg-convert -w 24 -h 24 "$svg" -o "$png"
        else
            python3 "$ROOT/tools/sysv/mate/rasterize-metacity-icon.py" \
                "$(basename "${svg%.svg}")" "$png"
        fi
        rm -f "$svg"
    done
}

# Keep only the icon sizes MATE asks for (menu 16/24, toolbar 22, app 48,
# panel 24/32, large 64) and regenerate the theme index to match.  The SVG
# directory cannot be rendered by the guest gdk-pixbuf, and 256x256 is dead
# weight on a 1280x800 desktop; both stay out of the guest payload.
prune_mate_icon_theme() {
    dir="$1"
    for d in "$dir"/*/; do
        [ -d "$d" ] || continue
        name=$(basename "$d")
        case "$name" in
            16x16|22x22|24x24|32x32|48x48|64x64) ;;
            *) rm -rf "$d" ;;
        esac
    done
    dirs=$(cd "$dir" && find . -mindepth 2 -maxdepth 2 -type d | sed 's|^\./||' | sort)
    csv=$(printf '%s\n' "$dirs" | paste -sd, -)
    {
        printf '[Icon Theme]\nName=MATE\nComment=Default MATE Theme\nExample=folder\nInherits=hicolor\n\n'
        printf 'Directories=%s\n\n' "$csv"
        for d in $dirs; do
            ctx=${d#*/}
            case "$ctx" in
                actions) context=Actions ;;
                animations) context=Animations ;;
                apps) context=Applications ;;
                categories) context=Categories ;;
                devices) context=Devices ;;
                emblems) context=Emblems ;;
                emotes) context=Emotes ;;
                mimetypes) context=MimeTypes ;;
                places) context=Places ;;
                status) context=Status ;;
                *) continue ;;
            esac
            size=${d%%/*}
            printf '[%s]\nSize=%s\nType=Fixed\nContext=%s\n\n' "$d" "${size%x*}" "$context"
        done
    } > "$dir/index.theme"
}

stage_mate_wallpaper() {
    out="$ASSETS/usr/share/backgrounds/reunix/Float-into-MATE.png"
    src="$ASSET_WORK/src/mate-backgrounds-1.28.0/desktop/Float-into-MATE.png"
    if [ ! -d "$ASSET_WORK/src/mate-backgrounds-1.28.0" ]; then
        src="$WORK/work/mate-backgrounds-1.28.0/desktop/Float-into-MATE.png"
    fi
    if [ -f "$src" ]; then
        mkdir -p "$(dirname "$out")"
        cp "$src" "$out"
    fi
}

stage_mate_index() {
    src="$1"
    dst="$2"
    dirs=$(cd "$src/mate" && find . -mindepth 2 -maxdepth 2 -type d | sed 's|^\./||' | sort)
    csv=$(printf '%s\n' "$dirs" | paste -sd, -)
    sed -n '1,/^# Directory list/p' "$src/index.theme.in.in" > "$dst"
    printf 'Directories=%s\n\n' "$csv" >> "$dst"
    for d in $dirs; do
        ctx=${d#*/}
        case "$ctx" in
            actions) context=Actions ;;
            animations) context=Animations ;;
            apps) context=Applications ;;
            categories) context=Categories ;;
            devices) context=Devices ;;
            emblems) context=Emblems ;;
            emotes) context=Emotes ;;
            mimetypes) context=MimeTypes ;;
            places) context=Places ;;
            status) context=Status ;;
            *) continue ;;
        esac
        printf '[%s]\nContext=%s\n' "$d" "$context" >> "$dst"
        case "$d" in
            scalable/*)
                printf 'Size=16\nMinSize=8\nMaxSize=512\nType=Scalable\n\n' >> "$dst" ;;
            scalable-up-to-32/*)
                printf 'Size=16\nMinSize=16\nMaxSize=32\nType=Scalable\n\n' >> "$dst" ;;
            256x256/*)
                printf 'Size=256\nMinSize=56\nMaxSize=512\nType=Scalable\n\n' >> "$dst" ;;
            *)
                size=${d%%/*}
                printf 'Size=%s\nType=Fixed\n\n' "${size%x*}" >> "$dst" ;;
        esac
    done
}

prefix_assets_present() {
    [ -d "$PREFIX/usr/share/icons/mate" ] && [ -d "$PREFIX/usr/share/icons/menta" ] \
        && [ -f "$PREFIX/usr/share/icons/hicolor/index.theme" ] \
        && [ -d "$PREFIX/usr/share/themes/Menta/gtk-3.0" ] \
        && [ -f "$PREFIX/usr/share/backgrounds/mate/abstract/Flow.png" ]
}

stage_assets() {
    rm -rf "$ASSETS"
    mkdir -p "$ASSETS/usr/share/icons" "$ASSETS/usr/share/themes" \
             "$ASSETS/usr/share/backgrounds/reunix" \
             "$ASSETS/usr/share/doc/reunix-appearance" "$ASSET_WORK/src"

    doc="$ASSETS/usr/share/doc/reunix-appearance"
    if prefix_assets_present; then
        echo "reusing MATE desktop data staged by build-mate.sh in $PREFIX"
        copy_tree "$PREFIX/usr/share/icons/hicolor" "$ASSETS/usr/share/icons/hicolor"
        copy_tree "$PREFIX/usr/share/icons/mate" "$ASSETS/usr/share/icons/mate"
        copy_tree "$PREFIX/usr/share/icons/menta" "$ASSETS/usr/share/icons/menta"
        for sub in gtk-3.0 metacity-1; do
            copy_tree "$PREFIX/usr/share/themes/Menta/$sub" "$ASSETS/usr/share/themes/Menta/$sub"
        done
        cp "$PREFIX/usr/share/themes/Menta/index.theme" "$ASSETS/usr/share/themes/Menta/index.theme"
        cp "$PREFIX/usr/share/backgrounds/mate/abstract/Flow.png" \
           "$ASSETS/usr/share/backgrounds/reunix/Flow.png"
        [ -f "$PREFIX/usr/share/themes/Menta/COPYING" ] && \
            cp "$PREFIX/usr/share/themes/Menta/COPYING" "$doc/COPYING.mate-themes"
    else
        extract_asset hicolor-icon-theme-0.17.tar.xz hicolor-icon-theme-0.17
        extract_asset mate-icon-theme-1.28.0.tar.gz mate-icon-theme-1.28.0
        extract_asset mate-themes-3.22.26.tar.gz mate-themes-3.22.26
        extract_asset mate-backgrounds-1.28.0.tar.gz mate-backgrounds-1.28.0

        hi="$ASSET_WORK/src/hicolor-icon-theme-0.17"
        mi="$ASSET_WORK/src/mate-icon-theme-1.28.0"
        mt="$ASSET_WORK/src/mate-themes-3.22.26"
        mb="$ASSET_WORK/src/mate-backgrounds-1.28.0"

        mkdir -p "$ASSETS/usr/share/icons/hicolor"
        cp "$hi/index.theme" "$ASSETS/usr/share/icons/hicolor/index.theme"

        copy_tree "$mi/mate" "$ASSETS/usr/share/icons/mate"
        stage_mate_index "$mi" "$ASSETS/usr/share/icons/mate/index.theme"
        copy_tree "$mi/menta" "$ASSETS/usr/share/icons/menta"

        for sub in gtk-3.0 metacity-1; do
            copy_tree "$mt/desktop-themes/Menta/$sub" "$ASSETS/usr/share/themes/Menta/$sub"
        done
        cp "$mt/desktop-themes/Menta/index.theme.in" "$ASSETS/usr/share/themes/Menta/index.theme"

        cp "$mb/abstract/Flow.png" "$ASSETS/usr/share/backgrounds/reunix/Flow.png"

        cp "$hi/COPYING" "$doc/COPYING.hicolor-icon-theme"
        cp "$mi/COPYING" "$doc/COPYING.mate-icon-theme"
        cp "$mt/COPYING" "$doc/COPYING.mate-themes"
        cp "$mb/COPYING" "$doc/COPYING.mate-backgrounds"
        [ -f "$mb/COPYING.CCBY4.0" ] && cp "$mb/COPYING.CCBY4.0" "$doc/COPYING.mate-backgrounds.CCBY4.0"
    fi

    prune_mate_icon_theme "$ASSETS/usr/share/icons/mate"
    stage_mate_wallpaper

    # GTK's icon helper aborts when its built-in fallback icon cannot be
    # loaded from the active theme or hicolor, so every staged theme carries
    # the MATE image-missing/image-loading pair.
    for size in 16x16 22x22 24x24 32x32 48x48; do
        for icon in image-missing image-loading; do
            src="$ASSETS/usr/share/icons/mate/$size/status/$icon.png"
            [ -f "$src" ] || continue
            for theme in menta hicolor; do
                dst="$ASSETS/usr/share/icons/$theme/$size/status"
                [ -f "$dst/$icon.png" ] && continue
                mkdir -p "$dst"
                cp "$src" "$dst/$icon.png"
            done
        done
    done
    stage_menta_metacity

    mkdir -p "$ASSETS/etc/dconf/profile" "$ASSETS/etc/dconf/db/reunix.d" \
             "$ASSETS/etc/glib-2.0/settings"
    cp "$DCONF_DIR/profile-user" "$ASSETS/etc/dconf/profile/user"
    cp "$DCONF_DIR/00-reunix-mate-appearance" \
       "$ASSETS/etc/dconf/db/reunix.d/00-reunix-mate-appearance"
    cat "$KEYFILE_DIR/00-reunix-mate-appearance.keyfile" \
        "$KEYFILE_DIR/panel-single-profile.keyfile" \
        > "$ASSETS/etc/glib-2.0/settings/defaults"
    chmod 644 "$ASSETS/etc/glib-2.0/settings/defaults"

    rm -rf "$ASSET_WORK/src"
    echo "staged MATE appearance assets: $ASSETS"
}

ensure_base_sources() {
    for tarball in mate-desktop-1.28.3.tar.xz mate-panel-1.28.8.tar.xz \
                   marco-1.28.2.tar.xz mate-session-manager-1.28.2.tar.xz \
                   mate-settings-daemon-1.28.0.tar.xz; do
        if [ ! -f "$WORK/sources/$tarball" ] && [ ! -f "$WORK/sources-desktop/$tarball" ]; then
            sh "$ROOT/tools/sysv/mate/fetch-sources.sh"
            break
        fi
    done
    for tarball in mate-desktop-1.28.3.tar.xz mate-panel-1.28.8.tar.xz \
                   marco-1.28.2.tar.xz mate-session-manager-1.28.2.tar.xz \
                   mate-settings-daemon-1.28.0.tar.xz; do
        if [ ! -f "$WORK/sources/$tarball" ] && [ ! -f "$WORK/sources-desktop/$tarball" ]; then
            echo "FAIL missing base schema source $tarball" >&2
            exit 1
        fi
    done
}

base_schema_src() {
    srcname="$1"
    tarball="$2"
    if [ -d "$WORK/work/$srcname" ]; then
        echo "$WORK/work/$srcname"
        return 0
    fi
    dir="$ASSET_WORK/schema-src/$srcname"
    if [ ! -d "$dir" ]; then
        tarball_path="$WORK/sources/$tarball"
        [ -f "$tarball_path" ] || tarball_path="$WORK/sources-desktop/$tarball"
        mkdir -p "$ASSET_WORK/schema-src"
        tar xf "$tarball_path" -C "$ASSET_WORK/schema-src"
    fi
    echo "$dir"
}

stage_schemas() {
    ensure_base_sources
    schemas="$ASSET_WORK/schemas"
    rm -rf "$schemas"
    mkdir -p "$schemas" "$ASSETS/usr/share/glib-2.0/schemas"

    md=$(base_schema_src mate-desktop-1.28.3 mate-desktop-1.28.3.tar.xz)
    mp=$(base_schema_src mate-panel-1.28.8 mate-panel-1.28.8.tar.xz)
    ma=$(base_schema_src marco-1.28.2 marco-1.28.2.tar.xz)
    ms=$(base_schema_src mate-session-manager-1.28.2 mate-session-manager-1.28.2.tar.xz)
    sd=$(base_schema_src mate-settings-daemon-1.28.0 mate-settings-daemon-1.28.0.tar.xz)
    ca=$(base_schema_src caja-1.28.1 caja-1.28.1.tar.xz)

    cp "$md"/schemas/*.gschema.xml "$schemas/"
    cp "$ma"/src/*.gschema.xml "$schemas/"

    for f in "$mp"/data/*.gschema.xml "$mp"/applets/*/*.gschema.xml; do
        [ -f "$f" ] || continue
        cp "$f" "$schemas/"
    done
    for f in "$mp"/data/*.gschema.xml.in "$mp"/applets/*/*.gschema.xml.in; do
        [ -f "$f" ] || continue
        base=$(basename "$f" .in)
        sed -e 's/@GETTEXT_PACKAGE@/mate-panel/g' "$f" > "$schemas/$base"
    done
    for f in "$ms"/data/*.gschema.xml "$ms"/data/*.gschema.xml.in; do
        [ -f "$f" ] || continue
        base=$(basename "$f" .in)
        sed -e 's/@GETTEXT_PACKAGE@/mate-session-manager/g' \
            -e 's/@DEFAULT_WM@/marco/g' "$f" > "$schemas/$base"
    done
    for f in "$sd"/data/*.gschema.xml.in; do
        [ -f "$f" ] || continue
        base=$(basename "$f" .in)
        sed -e 's/@GETTEXT_PACKAGE@/mate-settings-daemon/g' "$f" > "$schemas/$base"
    done

    cp "$ca"/libcaja-private/*.gschema.xml "$schemas/"
    if [ -d "$OUT/mcc/schemas" ]; then
        cp "$OUT/mcc/schemas"/*.gschema.xml "$schemas/"
    fi
    cp "$PATCH_GSCHEMAS"/*.gschema.xml "$schemas/"
    cp "$PATCH_GSCHEMAS"/*.gschema.override "$schemas/"

    glib-compile-schemas "$schemas" --targetdir="$ASSETS/usr/share/glib-2.0/schemas"
    cp "$PATCH_GSCHEMAS"/*.gschema.override "$ASSETS/usr/share/glib-2.0/schemas/"
    cp "$ASSETS/usr/share/glib-2.0/schemas/gschemas.compiled" "$OUT/gschemas.compiled"
    rm -rf "$ASSET_WORK/schema-src"
    echo "compiled GSettings schemas with MATE appearance defaults: $ASSETS/usr/share/glib-2.0/schemas/gschemas.compiled"
}

build_probe() {
    mkdir -p "$OUT"
    inc="$PREFIX/usr/include"
    I="-I$inc -I$inc/gtk-3.0 -I$inc/glib-2.0 -I$inc/glib-2.0/glib -I$inc/atk-1.0 -I$inc/cairo -I$inc/pango-1.0 -I$inc/gdk-pixbuf-2.0 -I$inc/pixman-1 -I$inc/epoxy -I$inc/harfbuzz -I$inc/fribidi -I$inc/freetype2 -I$inc/mate-desktop-2.0"
    L="-L$PREFIX/usr/lib -L$SYSROOT/usr/lib -Xlinker --start-group -ldbus-1 -lgtk-3 -lgdk-3 -latk-bridge-2.0 -latk-1.0 -lgdk_pixbuf-2.0 -lpng16 -lpangocairo-1.0 -lpangoft2-1.0 -lpango-1.0 -lcairo-gobject -lcairo -lgobject-2.0 -lglib-2.0 -lgmodule-2.0 -lgio-2.0 -lX11 -lepoxy -lpcre2-8 -lz -lexpat -lffi -lpixman-1 -lfribidi -lharfbuzz -lfreetype -lfontconfig -lintl -lgtk-3 -lgdk-3 -lcairo -lgtk-3 -lgdk-3 -lgdk_pixbuf-2.0 -lpng16 -lcairo -lpango-1.0 -lgobject-2.0 -lglib-2.0 -Xlinker --end-group"
    REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$SYSROOT" \
        "$CC" -Os $I -c "$ROOT/tests/sysv/mate-appearance-probe.c" -o "$WORK/mate-appearance-probe.o"
    REUNIX_LD_GC=1 REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$SYSROOT" \
        "$CC" "$WORK/mate-appearance-probe.o" $L -o "$OUT/mate-appearance-probe"
    llvm-strip "$OUT/mate-appearance-probe" 2>/dev/null || true
    echo "built $OUT/mate-appearance-probe"
}

build_keyfile_probe() {
    mkdir -p "$OUT"
    inc="$PREFIX/usr/include"
    I="-I$inc -I$inc/glib-2.0 -I$inc/glib-2.0/glib"
    L="-L$PREFIX/usr/lib -L$SYSROOT/usr/lib -Xlinker --start-group -lgio-2.0 -lgmodule-2.0 -lgobject-2.0 -lglib-2.0 -lpcre2-8 -lz -lexpat -lffi -lintl -lcharset -lgnulib -Xlinker --end-group"
    REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$SYSROOT" \
        "$CC" -Os $I -c "$ROOT/tests/sysv/mate-keyfile-probe.c" \
        -o "$WORK/mate-keyfile-probe.o"
    REUNIX_LD_GC=1 REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$SYSROOT" \
        "$CC" "$WORK/mate-keyfile-probe.o" $L -o "$OUT/mate-keyfile-probe"
    llvm-strip "$OUT/mate-keyfile-probe" 2>/dev/null || true
    echo "built $OUT/mate-keyfile-probe"
}

build_bridge() {
    mkdir -p "$OUT"
    inc="$PREFIX/usr/include"
    I="-I$inc -I$inc/glib-2.0 -I$inc/glib-2.0/glib"
    L="-L$PREFIX/usr/lib -L$SYSROOT/usr/lib -Xlinker --start-group -lgio-2.0 -lgmodule-2.0 -lgobject-2.0 -lglib-2.0 -lX11 -lpcre2-8 -lz -lffi -lintl -lcharset -lgnulib -Xlinker --end-group"
    REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$SYSROOT" \
        "$CC" -Os $I -c "$ROOT/tools/sysv/mate/reunix-settings-bridge.c" \
        -o "$WORK/reunix-settings-bridge.o"
    REUNIX_LD_GC=1 REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$SYSROOT" \
        "$CC" "$WORK/reunix-settings-bridge.o" $L -o "$OUT/reunix-settings-bridge"
    llvm-strip "$OUT/reunix-settings-bridge" 2>/dev/null || true
    echo "built $OUT/reunix-settings-bridge"
}

build_notifd() {
    mkdir -p "$OUT"
    inc="$PREFIX/usr/include"
    I="-I$inc -I$inc/gtk-3.0 -I$inc/glib-2.0 -I$inc/glib-2.0/glib -I$inc/atk-1.0 -I$inc/cairo -I$inc/pango-1.0 -I$inc/gdk-pixbuf-2.0 -I$inc/pixman-1 -I$inc/epoxy -I$inc/harfbuzz -I$inc/fribidi -I$inc/freetype2 -I$inc/dbus-1.0 -I$PREFIX/usr/lib/dbus-1.0/include"
    L="-L$PREFIX/usr/lib -L$SYSROOT/usr/lib -Xlinker --start-group -ldbus-1 -lgtk-3 -lgdk-3 -latk-bridge-2.0 -latk-1.0 -lgdk_pixbuf-2.0 -lpng16 -lpangocairo-1.0 -lpangoft2-1.0 -lpango-1.0 -lcairo-gobject -lcairo -lgobject-2.0 -lglib-2.0 -lgmodule-2.0 -lgio-2.0 -lX11 -lepoxy -lpcre2-8 -lz -lexpat -lffi -lpixman-1 -lfribidi -lharfbuzz -lfreetype -lfontconfig -lintl -lgtk-3 -lgdk-3 -lcairo -lgtk-3 -lgdk-3 -lgdk_pixbuf-2.0 -lpng16 -lcairo -lpango-1.0 -lgobject-2.0 -lglib-2.0 -Xlinker --end-group"
    REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$SYSROOT" \
        "$CC" -Os $I -c "$ROOT/tools/sysv/mate/reunix-notification-daemon.c" \
        -o "$WORK/reunix-notification-daemon.o"
    REUNIX_LD_GC=1 REUNIX_W3_PREFIX="$PREFIX" REUNIX_SYSROOT="$SYSROOT" \
        "$CC" "$WORK/reunix-notification-daemon.o" $L -o "$OUT/reunix-notification-daemon"
    llvm-strip "$OUT/reunix-notification-daemon" 2>/dev/null || true
    echo "built $OUT/reunix-notification-daemon"
}

case "$MODE" in
    fetch) fetch_appearance ;;
    assets) stage_assets ;;
    schemas) stage_schemas ;;
    probe) build_probe ;;
    bridge) build_bridge ;;
    notifd) build_notifd ;;
    keyfile-probe) build_keyfile_probe ;;
    all)
        if ! prefix_assets_present; then
            fetch_appearance
        fi
        stage_assets
        stage_schemas
        build_probe
        build_bridge
        build_notifd
        build_keyfile_probe
        ;;
    *) echo "unknown mode: $MODE" >&2; exit 2 ;;
esac
