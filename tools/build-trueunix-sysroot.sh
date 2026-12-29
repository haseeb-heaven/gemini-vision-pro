#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Build the IA-32 True Unix POSIX/SVR4 cross-compilation sysroot.

set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT="$ROOT/build-x86"
OBJ="$OUT/sysroot-obj"
SYSROOT="$OUT/sysroot"
CC="${CC:-clang}"
LD="${LD:-ld.lld}"

AR_BIN="${AR:-}"
if [ -z "$AR_BIN" ]; then
    for cand in llvm-ar /opt/homebrew/opt/llvm/bin/llvm-ar ar; do
        if command -v "$cand" >/dev/null 2>&1; then
            AR_BIN="$cand"
            break
        fi
    done
fi
if [ -z "$AR_BIN" ]; then
    echo "Missing ar / llvm-ar" >&2
    exit 1
fi

mkdir -p "$OBJ" "$SYSROOT/bin" "$SYSROOT/usr/include/sys" "$SYSROOT/usr/include/netinet" "$SYSROOT/usr/include/arpa" "$SYSROOT/usr/include/dbus" "$SYSROOT/usr/include/X11" "$SYSROOT/usr/include/X11/extensions" "$SYSROOT/usr/include/glib-2.0/gio" "$SYSROOT/usr/include/glib-2.0/glib" "$SYSROOT/usr/include/cairo" "$SYSROOT/usr/include/pango-1.0/pango" "$SYSROOT/usr/include/gtk-3.0/gtk" "$SYSROOT/usr/include/gtk-3.0/gdk" "$SYSROOT/usr/include/gdk-pixbuf-2.0/gdk-pixbuf" "$SYSROOT/usr/lib/pkgconfig"

for hdr in ctype.h setjmp.h stdarg.h stdbool.h stddef.h stdint.h stdio.h stdlib.h string.h; do
    cp "$ROOT/os/user/include/$hdr" "$SYSROOT/usr/include/$hdr"
done
cp "$ROOT/os/user/sysroot/include/"*.h "$SYSROOT/usr/include/"
cp "$ROOT/os/user/sysroot/include/sys/"*.h "$SYSROOT/usr/include/sys/"
cp "$ROOT/os/user/sysroot/include/netinet/"*.h "$SYSROOT/usr/include/netinet/"
cp "$ROOT/os/user/sysroot/include/arpa/"*.h "$SYSROOT/usr/include/arpa/"
mkdir -p "$SYSROOT/usr/include/net" "$SYSROOT/usr/include/os" "$SYSROOT/usr/include/atk"
cp "$ROOT/os/user/sysroot/include/net/"*.h "$SYSROOT/usr/include/net/"
cp "$ROOT/os/user/sysroot/include/os/"*.h "$SYSROOT/usr/include/os/"
cp "$ROOT/os/user/sysroot/include/dbus/"*.h "$SYSROOT/usr/include/dbus/"
cp "$ROOT/os/user/sysroot/include/X11/"*.h "$SYSROOT/usr/include/X11/"
cp "$ROOT/os/user/sysroot/include/X11/extensions/"*.h "$SYSROOT/usr/include/X11/extensions/"
rm -f "$SYSROOT/usr/include/X11/extensions/XInput2.h"
mkdir -p "$SYSROOT/usr/include/X11/Xcursor"
cp "$ROOT/os/user/sysroot/include/X11/Xcursor/"*.h "$SYSROOT/usr/include/X11/Xcursor/"
cp "$ROOT/os/user/sysroot/include/glib-2.0/"*.h "$SYSROOT/usr/include/glib-2.0/"
cp "$ROOT/os/user/sysroot/include/glib-2.0/glib/"*.h "$SYSROOT/usr/include/glib-2.0/glib/"
cp "$ROOT/os/user/sysroot/include/gdk-pixbuf-2.0/gdk-pixbuf/"*.h "$SYSROOT/usr/include/gdk-pixbuf-2.0/gdk-pixbuf/"
cp "$ROOT/os/user/sysroot/include/glib-2.0/gio/"*.h "$SYSROOT/usr/include/glib-2.0/gio/"
cp "$ROOT/os/user/sysroot/include/cairo/"*.h "$SYSROOT/usr/include/cairo/"
cp "$ROOT/os/user/sysroot/include/pango-1.0/pango/"*.h "$SYSROOT/usr/include/pango-1.0/pango/"
cp "$ROOT/os/user/sysroot/include/gtk-3.0/gtk/"*.h "$SYSROOT/usr/include/gtk-3.0/gtk/"
cp "$ROOT/os/user/sysroot/include/gtk-3.0/gdk/"*.h "$SYSROOT/usr/include/gtk-3.0/gdk/"
cp "$ROOT/os/user/linker.ld" "$SYSROOT/usr/lib/linker.ld"

BASE_CFLAGS="-target i386-unknown-none-elf -march=i386 -m32 -std=c11 -Os -ffreestanding -fno-builtin -fno-stack-protector -fno-pic -fno-pie -nostdinc -Wall -Wextra"
SHIM_CFLAGS="$BASE_CFLAGS -I$SYSROOT/usr/include -I$ROOT/os/user/include -I$ROOT/include"

${CC} -target i386-unknown-none-elf -m32 -c "$ROOT/os/user/v7_crt0.S" -o "$SYSROOT/usr/lib/crt0.o"
${CC} -target i386-unknown-none-elf -m32 -c "$ROOT/os/user/v7_syscalls.S" -o "$OBJ/v7_syscalls.o"
${CC} ${BASE_CFLAGS} -I"$ROOT/os/user/include" -c "$ROOT/os/user/v7_libc.c" -o "$OBJ/v7_libc.o"
${CC} ${BASE_CFLAGS} -I"$ROOT/os/user/include" -c "$ROOT/os/user/v7_dl.c" -o "$OBJ/v7_dl.o"
${CC} -target i386-unknown-none-elf -m32 -c "$ROOT/os/user/setjmp_i386.S" -o "$OBJ/setjmp_i386.o"
${CC} ${BASE_CFLAGS} -I"$ROOT/os/user/include" -c "$ROOT/os/user/v7_pthread.c" -o "$OBJ/v7_pthread.o"
${CC} ${BASE_CFLAGS} -I"$ROOT/os/user/sysroot/include" -I"$ROOT/os/user/include" -c "$ROOT/os/user/v7_threads.c" -o "$OBJ/v7_threads.o"
${CC} ${SHIM_CFLAGS} -c "$ROOT/os/user/posix_shim.c" -o "$OBJ/posix_shim.o"
${CC} ${SHIM_CFLAGS} -c "$ROOT/os/user/v7_iconv.c" -o "$OBJ/v7_iconv.o"
${CC} ${SHIM_CFLAGS} -c "$ROOT/os/user/v7_locale.c" -o "$OBJ/v7_locale.o"
${CC} ${SHIM_CFLAGS} -c "$ROOT/os/user/v7_realtime.c" -o "$OBJ/v7_realtime.o"
${CC} ${SHIM_CFLAGS} -c "$ROOT/os/user/v7_libm.c" -o "$OBJ/v7_libm.o"
${CC} ${SHIM_CFLAGS} -c "$ROOT/os/user/v7_posix_extra.c" -o "$OBJ/v7_posix_extra.o"
${CC} ${SHIM_CFLAGS} -c "$ROOT/os/user/v7_libgcc.c" -o "$OBJ/v7_libgcc.o"

${CC} ${SHIM_CFLAGS} -c "$ROOT/os/user/libdbus_trueunix.c" -o "$OBJ/libdbus_trueunix.o"
${CC} ${SHIM_CFLAGS} -I"$SYSROOT/usr/include/glib-2.0" -c "$ROOT/os/user/libdconf_trueunix.c" -o "$OBJ/libdconf_trueunix.o"
${CC} ${SHIM_CFLAGS} -I"$SYSROOT/usr/include/glib-2.0" -I"$SYSROOT/usr/include/gdk-pixbuf-2.0" -c "$ROOT/os/user/libgdkpixbuf_trueunix.c" -o "$OBJ/libgdkpixbuf_trueunix.o"
${CC} ${SHIM_CFLAGS} -c "$ROOT/os/user/libx11_trueunix.c" -o "$OBJ/libx11_trueunix.o"
${CC} ${SHIM_CFLAGS} -c "$ROOT/os/user/libxext_trueunix.c" -o "$OBJ/libxext_trueunix.o"
${CC} ${SHIM_CFLAGS} -I"$SYSROOT/usr/include/glib-2.0" -c "$ROOT/os/user/libglib_trueunix.c" -o "$OBJ/libglib_trueunix.o"
${CC} ${SHIM_CFLAGS} -I"$SYSROOT/usr/include/cairo" -c "$ROOT/os/user/libcairo_trueunix.c" -o "$OBJ/libcairo_trueunix.o"
${CC} ${SHIM_CFLAGS} -I"$SYSROOT/usr/include/glib-2.0" -I"$SYSROOT/usr/include/cairo" -I"$SYSROOT/usr/include/pango-1.0" -c "$ROOT/os/user/libpango_trueunix.c" -o "$OBJ/libpango_trueunix.o"
${CC} ${SHIM_CFLAGS} -I"$SYSROOT/usr/include/glib-2.0" -I"$SYSROOT/usr/include/cairo" -I"$SYSROOT/usr/include/pango-1.0" -I"$SYSROOT/usr/include/gtk-3.0" -I"$SYSROOT/usr/include/gdk-pixbuf-2.0" -c "$ROOT/os/user/libgtk3_trueunix.c" -o "$OBJ/libgtk3_trueunix.o"
rm -f "$SYSROOT/usr/lib/libc.a" "$SYSROOT/usr/lib/libdl.a" "$SYSROOT/usr/lib/libpthread.a" "$SYSROOT/usr/lib/libdbus-1.a" "$SYSROOT/usr/lib/libdconf.a" "$SYSROOT/usr/lib/libgdk-pixbuf-2.0.a" "$SYSROOT/usr/lib/libX11.a" "$SYSROOT/usr/lib/libglib-2.0.a" "$SYSROOT/usr/lib/libcairo.a" "$SYSROOT/usr/lib/libpango-1.0.a" "$SYSROOT/usr/lib/libgtk-3.a"
"$AR_BIN" rcs "$SYSROOT/usr/lib/libc.a" "$OBJ/v7_syscalls.o" "$OBJ/v7_libc.o" "$OBJ/v7_locale.o" "$OBJ/v7_realtime.o" "$OBJ/posix_shim.o" "$OBJ/setjmp_i386.o" "$OBJ/v7_iconv.o" "$OBJ/v7_libm.o" "$OBJ/v7_posix_extra.o" "$OBJ/v7_libgcc.o"
"$AR_BIN" rcs "$SYSROOT/usr/lib/libdl.a" "$OBJ/v7_dl.o"
printf 'void __reunix_libm_stub(void) {}\n' > "$OBJ/libm-stub.c"
${CC} ${SHIM_CFLAGS} -c "$OBJ/libm-stub.c" -o "$OBJ/libm-stub.o"
rm -f "$SYSROOT/usr/lib/libm.a"
"$AR_BIN" rcs "$SYSROOT/usr/lib/libm.a" "$OBJ/libm-stub.o"
"$AR_BIN" rcs "$SYSROOT/usr/lib/libpthread.a" "$OBJ/v7_pthread.o" "$OBJ/v7_threads.o" "$OBJ/setjmp_i386.o"
"$AR_BIN" rcs "$SYSROOT/usr/lib/libdbus-1.a" "$OBJ/libdbus_trueunix.o"
"$AR_BIN" rcs "$SYSROOT/usr/lib/libdconf.a" "$OBJ/libdconf_trueunix.o"
"$AR_BIN" rcs "$SYSROOT/usr/lib/libgdk-pixbuf-2.0.a" "$OBJ/libgdkpixbuf_trueunix.o"
"$AR_BIN" rcs "$SYSROOT/usr/lib/libX11.a" "$OBJ/libx11_trueunix.o" "$OBJ/libxext_trueunix.o"
printf 'void __reunix_xext_stub(void) {}\n' > "$OBJ/xext-stub.c"
${CC} ${SHIM_CFLAGS} -c "$OBJ/xext-stub.c" -o "$OBJ/xext-stub.o"
rm -f "$SYSROOT/usr/lib/libXext.a" "$SYSROOT/usr/lib/libXrender.a"
"$AR_BIN" rcs "$SYSROOT/usr/lib/libXext.a" "$OBJ/xext-stub.o"
cp "$SYSROOT/usr/lib/libXext.a" "$SYSROOT/usr/lib/libXrender.a"
"$AR_BIN" rcs "$SYSROOT/usr/lib/libglib-2.0.a" "$OBJ/libglib_trueunix.o"
"$AR_BIN" rcs "$SYSROOT/usr/lib/libcairo.a" "$OBJ/libcairo_trueunix.o"
"$AR_BIN" rcs "$SYSROOT/usr/lib/libpango-1.0.a" "$OBJ/libpango_trueunix.o"
"$AR_BIN" rcs "$SYSROOT/usr/lib/libgtk-3.a" "$OBJ/libgtk3_trueunix.o"

cat > "$SYSROOT/usr/lib/pkgconfig/pango.pc" <<PCEOF
prefix=/usr
libdir=\${prefix}/lib
includedir=\${prefix}/include

Name: Pango
Description: True Unix Pango layout library
Version: 1.50.0-reunix
Requires: glib-2.0 cairo
Libs: -L\${libdir} -lpango-1.0
Cflags: -I\${includedir}/pango-1.0
PCEOF
cat > "$SYSROOT/usr/lib/pkgconfig/pangocairo.pc" <<PCEOF
prefix=/usr
libdir=\${prefix}/lib
includedir=\${prefix}/include

Name: Pango Cairo
Description: True Unix PangoCairo library
Version: 1.50.0-reunix
Requires: pango cairo
Libs: -L\${libdir} -lpango-1.0
Cflags: -I\${includedir}/pango-1.0
PCEOF
cat > "$SYSROOT/usr/lib/pkgconfig/gdk-3.0.pc" <<PCEOF
prefix=/usr
libdir=\${prefix}/lib
includedir=\${prefix}/include

Name: GDK
Description: True Unix GDK 3 library
Version: 3.24.0-reunix
Requires: pango cairo x11 glib-2.0 gdk-pixbuf-2.0
Libs: -L\${libdir} -lgdk-3 -lgdk-3
Cflags: -I\${includedir}/gtk-3.0 -I\${includedir}/gdk-pixbuf-2.0
PCEOF
cat > "$SYSROOT/usr/lib/pkgconfig/gtk+-3.0.pc" <<PCEOF
prefix=/usr
libdir=\${prefix}/lib
includedir=\${prefix}/include

Name: GTK+
Description: True Unix GTK+ 3 toolkit over X11/Cairo/Pango/GLib
Version: 3.24.0-reunix
Requires: atk gdk-3.0 gio-2.0 pangocairo cairo pango glib-2.0 x11 gdk-pixbuf-2.0 libepoxy
Libs: -L\${libdir} -lgtk-3 -lgdk-3 -latk-1.0 -latk-bridge-2.0 -lcairo-gobject -lpangocairo-1.0 -lpangoft2-1.0 -lpango-1.0 -lcairo -lgdk_pixbuf-2.0 -lgio-2.0 -lgmodule-2.0 -lgobject-2.0 -lglib-2.0 -lepoxy -lharfbuzz -lfribidi -lpixman-1 -lfreetype -lfontconfig -lexpat -lpcre2-8 -lffi -lintl -lcharset -lgnulib -lz
Cflags: -I\${includedir}/gtk-3.0
PCEOF
cat > "$SYSROOT/usr/lib/pkgconfig/atk.pc" <<PCEOF
prefix=/usr
libdir=\${prefix}/lib
includedir=\${prefix}/include

Name: Atk
Description: Accessibility Toolkit
Version: 2.38.0
Requires: glib-2.0 gobject-2.0
Libs: -L\${libdir} -latk-1.0
Cflags: -I\${includedir}/atk-1.0
PCEOF
cat > "$SYSROOT/usr/lib/pkgconfig/libepoxy.pc" <<PCEOF
prefix=/usr
libdir=\${prefix}/lib
includedir=\${prefix}/include/epoxy

Name: epoxy
Description: epoxy GL dispatch
Version: 1.5.10
Requires: glib-2.0
Libs: -L\${libdir} -lepoxy
Cflags: -I\${includedir}
PCEOF
cat > "$SYSROOT/usr/lib/pkgconfig/dconf.pc" <<PCEOF
prefix=/usr
libdir=\${prefix}/lib
includedir=\${prefix}/include

Name: dconf
Description: True Unix dconf configuration client
Version: 0.40.0
Requires: glib-2.0 gobject-2.0
Libs: -L\${libdir} -ldconf
Cflags: -I\${includedir}
PCEOF
cat > "$SYSROOT/usr/lib/pkgconfig/gdk-pixbuf-2.0.pc" <<PCEOF
prefix=/usr
libdir=\${prefix}/lib
includedir=\${prefix}/include

Name: GdkPixbuf
Description: True Unix GdkPixbuf image library
Version: 2.42.0
Requires: glib-2.0 gobject-2.0
Libs: -L\${libdir} -lgdk-pixbuf-2.0
Cflags: -I\${includedir}/gdk-pixbuf-2.0
PCEOF
cat > "$SYSROOT/usr/lib/pkgconfig/iso-codes.pc" <<PCEOF
prefix=/usr/share/iso-codes

Name: iso-codes
Description: ISO country, language and script codes
Version: 4.15.0
PCEOF

cat > "$SYSROOT/usr/lib/pkgconfig/glib-2.0.pc" <<PCEOF
prefix=/usr
libdir=\${prefix}/lib
includedir=\${prefix}/include

Name: GLib
Description: True Unix GLib 2.0 core library
Version: 2.74.0-reunix
Libs: -L\${libdir} -lglib-2.0
Cflags: -I\${includedir}/glib-2.0
PCEOF
cat > "$SYSROOT/usr/lib/pkgconfig/gobject-2.0.pc" <<PCEOF
prefix=/usr
libdir=\${prefix}/lib
includedir=\${prefix}/include

Name: GObject
Description: True Unix GObject 2.0 library
Version: 2.74.0-reunix
Requires: glib-2.0
Libs: -L\${libdir} -lglib-2.0
Cflags: -I\${includedir}/glib-2.0
PCEOF
cat > "$SYSROOT/usr/lib/pkgconfig/gio-2.0.pc" <<PCEOF
prefix=/usr
libdir=\${prefix}/lib
includedir=\${prefix}/include

Name: GIO
Description: True Unix GIO 2.0 library
Version: 2.74.0-reunix
Requires: glib-2.0 gobject-2.0
Libs: -L\${libdir} -lglib-2.0
Cflags: -I\${includedir}/glib-2.0
PCEOF
cat > "$SYSROOT/usr/lib/pkgconfig/gio-unix-2.0.pc" <<PCEOF
prefix=/usr
libdir=\${prefix}/lib
includedir=\${prefix}/include

Name: GIO unix specific APIs
Description: True Unix GIO Unix library
Version: 2.74.0-reunix
Requires: gio-2.0
Libs: -L\${libdir} -lglib-2.0
Cflags: -I\${includedir}/glib-2.0
PCEOF
cat > "$SYSROOT/usr/lib/pkgconfig/cairo.pc" <<PCEOF
prefix=/usr
libdir=\${prefix}/lib
includedir=\${prefix}/include

Name: cairo
Description: True Unix Cairo Xlib surface library
Version: 1.18.0-reunix
Requires: x11
Libs: -L\${libdir} -lcairo
Cflags: -I\${includedir}/cairo
PCEOF
cat > "$SYSROOT/usr/lib/pkgconfig/x11.pc" <<PCEOF
prefix=/usr
libdir=\${prefix}/lib
includedir=\${prefix}/include

Name: X11
Description: True Unix Xlib client library over /usr/bin/Xorg
Version: 1.8.7-reunix
Libs: -L\${libdir} -lX11
Cflags: -I\${includedir}
PCEOF
cat > "$SYSROOT/usr/lib/pkgconfig/dbus-1.pc" <<PCEOF
prefix=/usr
libdir=\${prefix}/lib
includedir=\${prefix}/include

Name: dbus-1
Description: True Unix offline D-Bus client (ReUnix adapter over dbus-daemon framing)
Version: 1.0.0-reunix
Libs: -L\${libdir} -ldbus-1
Cflags: -I\${includedir}
PCEOF

cat > "$SYSROOT/bin/i386-trueunix-cc" <<EOF
#!/bin/sh
set -eu

SYSROOT="$SYSROOT"
CC_BIN="${CC}"
LD_BIN="${LD}"
CFLAGS="-target i386-unknown-none-elf -march=i386 -m32 -std=c11 -Os -ffreestanding -fno-builtin -fno-stack-protector -fno-pic -fno-pie -nostdinc -I\${SYSROOT}/usr/include"

COMPILE_ONLY=0
SHARED=0
OUT_FILE="a.out"
SRCS=""
OBJS=""
LIBS=""
EXTRA_CFLAGS=""
LINKER_FLAGS=""
ORIG_ARGS="\$@"

while [ \$# -gt 0 ]; do
    case "\$1" in
        --version|-v|-dumpversion|-E|-print-*)
            exec \${CC_BIN} -target i386-unknown-none-elf -march=i386 -m32 "\$@"
            ;;
        -c)
            COMPILE_ONLY=1
            shift
            ;;
        -shared)
            SHARED=1
            shift
            ;;
        -Wl,*)
            WL_ARG="\${1#-Wl,}"
            LINKER_FLAGS="\$LINKER_FLAGS \$(echo "\$WL_ARG" | tr ',' ' ')"
            shift
            ;;
        -o)
            OUT_FILE="\$2"
            shift 2
            ;;
        -I*|-D*|-W*|-O*|-g*|-std=*)
            EXTRA_CFLAGS="\$EXTRA_CFLAGS \$1"
            shift
            ;;
        -MD|-MMD|-MP|-M|-MM)
            EXTRA_CFLAGS="\$EXTRA_CFLAGS \$1"
            shift
            ;;
        -MQ|-MT|-MF|-isystem|-include|-idirafter)
            EXTRA_CFLAGS="\$EXTRA_CFLAGS \$1 \$2"
            shift 2
            ;;
        -l*)
            LNAME="\${1#-l}"
            if [ -f "\${SYSROOT}/usr/lib/lib\${LNAME}.a" ]; then
                LIBS="\$LIBS \${SYSROOT}/usr/lib/lib\${LNAME}.a"
            fi
            shift
            ;;
        -L*)
            shift
            ;;
        *.c|*.S|*.s)
            SRCS="\$SRCS \$1"
            shift
            ;;
        *.o|*.a)
            OBJS="\$OBJS \$1"
            shift
            ;;
        *)
            EXTRA_CFLAGS="\$EXTRA_CFLAGS \$1"
            shift
            ;;
    esac
done

if [ "\$COMPILE_ONLY" -eq 1 ]; then
    exec \${CC_BIN} \${CFLAGS} \${EXTRA_CFLAGS} -c \${SRCS} -o "\$OUT_FILE"
fi

if [ -z "\$SRCS" ] && [ -z "\$OBJS" ]; then
    exec \${CC_BIN} -target i386-unknown-none-elf -march=i386 -m32 \${ORIG_ARGS}
fi

TMP_DIR=\$(mktemp -d)
trap 'rm -rf "\$TMP_DIR"' EXIT
IDX=0
for src in \$SRCS; do
    IDX=\$((IDX + 1))
    obj="\$TMP_DIR/obj_\${IDX}.o"
    \${CC_BIN} \${CFLAGS} \${EXTRA_CFLAGS} -c "\$src" -o "\$obj"
    OBJS="\$OBJS \$obj"
done

if [ "\$SHARED" -eq 1 ]; then
    \${LD_BIN} -m elf_i386 -z norelro -shared \${LINKER_FLAGS} -o "\$OUT_FILE" \${OBJS} \${LIBS}
    exit 0
fi

\${LD_BIN} -m elf_i386 -z norelro -T "\${SYSROOT}/usr/lib/linker.ld" -o "\$OUT_FILE" \\
    "\${SYSROOT}/usr/lib/crt0.o" \${OBJS} \${LIBS} \\
    "\${SYSROOT}/usr/lib/libdbus-1.a" "\${SYSROOT}/usr/lib/libc.a" "\${SYSROOT}/usr/lib/libdl.a" "\${SYSROOT}/usr/lib/libpthread.a"
EOF
chmod +x "$SYSROOT/bin/i386-trueunix-cc"

cat > "$SYSROOT/bin/i386-trueunix-pkg-config" <<EOF
#!/bin/sh
set -eu
export PKG_CONFIG_SYSROOT_DIR="$SYSROOT"
export PKG_CONFIG_LIBDIR="$SYSROOT/usr/lib/pkgconfig"
export PKG_CONFIG_PATH="$SYSROOT/usr/lib/pkgconfig"
exec pkg-config "\$@"
EOF
chmod +x "$SYSROOT/bin/i386-trueunix-pkg-config"

cat > "$SYSROOT/trueunix-i386-cross.ini" <<EOF
[binaries]
c = '$SYSROOT/bin/i386-trueunix-cc'
ar = '$AR_BIN'
pkgconfig = '$SYSROOT/bin/i386-trueunix-pkg-config'
pkg-config = '$SYSROOT/bin/i386-trueunix-pkg-config'

[host_machine]
system = 'unix'
cpu_family = 'x86'
cpu = 'i386'
endian = 'little'

[built-in options]
c_args = []
c_link_args = []
EOF

echo "Built True Unix IA-32 sysroot: $SYSROOT"
