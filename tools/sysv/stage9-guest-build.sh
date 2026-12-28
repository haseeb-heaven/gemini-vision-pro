#!/bin/sh
# Stage 9 guest build: FreeType 2.1.10 (minimal Type 1 build) + ReUnix Desktop 1.0 Preview
# Runs as root inside the UnixWare 1.0 (AT&T SVR4.2) guest with gcc 2.95.3.
set -x
TFTP_HOST=${TFTP_HOST:-192.168.1.10}
ulimit -f 100000
ulimit -d unlimited

[ -d /work ] || mkdir /work
[ -d /work/modern9 ] || mkdir /work/modern9
cd /work/modern9 || exit 1

for f in freetype-2.1.10.tar.gz rd.h rd_ui.h rd_gfx.c rd_apps.c rd_suite.c rd_suite2.c rd_desktop.c ftconfig.h ftmodule.h stage9-modern-session.sh DejaVuSans.ttf DejaVuSans-Bold.ttf DejaVuSansMono.ttf fonts.conf; do
    ( echo binary; echo "get $f"; echo quit ) | tftp $TFTP_HOST
done

# Install the bundled DejaVu font set and fontconfig config for Pango/GTK.
mkdir -p /usr/share/fonts/reunix /etc/fonts /tmp/fonts-cache
cp DejaVuSans.ttf DejaVuSans-Bold.ttf DejaVuSansMono.ttf /usr/share/fonts/reunix/
chmod 644 /usr/share/fonts/reunix/DejaVuSans.ttf /usr/share/fonts/reunix/DejaVuSans-Bold.ttf /usr/share/fonts/reunix/DejaVuSansMono.ttf
cp fonts.conf /etc/fonts/fonts.conf
echo "REUNIX_FONTS_OK"

rm -rf freetype ftcfg ftobj
gzip -dc freetype-2.1.10.tar.gz | tar xf -
[ -d freetype-VER-2-1-10 ] && mv freetype-VER-2-1-10 freetype
mkdir ftobj
mkdir ftcfg
cp ftconfig.h ftcfg/ftconfig.h
mkdir ftcfg/freetype
mkdir ftcfg/freetype/config
cp ftmodule.h ftcfg/freetype/config/ftmodule.h

CC=/opt/gcc295/bin/gcc
FTINC="-I/work/modern9/ftcfg -Ifreetype/include -DFT_CONFIG_CONFIG_H=<ftconfig.h> -DFT2_BUILD_LIBRARY"
ok=1
for f in freetype/src/base/ftsystem.c freetype/src/base/ftinit.c freetype/src/base/ftdebug.c freetype/src/base/ftbase.c freetype/src/base/ftbbox.c freetype/src/base/ftglyph.c freetype/src/base/ftbitmap.c freetype/src/base/fttype1.c freetype/src/type1/*.c freetype/src/psaux/*.c freetype/src/psnames/*.c freetype/src/pshinter/*.c freetype/src/raster/ftraster.c freetype/src/raster/ftrend1.c freetype/src/smooth/ftgrays.c freetype/src/smooth/ftsmooth.c; do
    basename "$f" .c > /tmp/reunix_obj_name
    read base < /tmp/reunix_obj_name
    o=/work/modern9/ftobj/$base.o
    $CC -O2 $FTINC -c "$f" -o "$o" || { ok=0; break; }
done
if [ "$ok" != "1" ]; then echo "REUNIX_FREETYPE_BUILD_FAILED"; exit 1; fi

[ -d /usr/local/ft2 ] || mkdir /usr/local/ft2
rm -f /usr/local/ft2/libfreetype.a
ar rcv /usr/local/ft2/libfreetype.a /work/modern9/ftobj/*.o > /work/modern9/ft-ar.log 2>&1

DINC="-I/usr/X/include -I/work/modern9/ftcfg -I/work/modern9/freetype/include -DFT_CONFIG_CONFIG_H=<ftconfig.h>"
for f in rd_gfx rd_apps rd_suite rd_suite2 rd_desktop; do
    $CC -O2 $DINC -c $f.c -o $f.o || exit 1
done
$CC -O2 -o /usr/local/bin/reunix-desktop rd_desktop.o rd_apps.o rd_suite.o rd_suite2.o rd_gfx.o /usr/local/ft2/libfreetype.a \
    -L/usr/X/lib -lX11 -lXext -lsocket -lnsl -lm || exit 1
chmod 755 /usr/local/bin/reunix-desktop

# Boot-time session (S69xdm stays disabled; S99reunix-desktop runs this script).
cp stage9-modern-session.sh /usr/local/sbin/reunix-desktop
chmod 755 /usr/local/sbin/reunix-desktop
if [ -f /etc/rc2.d/S69xdm ]; then mv /etc/rc2.d/S69xdm /etc/rc2.d/xdm.disabled; fi
cat > /etc/rc2.d/S99reunix-desktop <<'EOF'
#!/bin/sh
case "$1" in
  start)
    /usr/local/sbin/reunix-desktop > /work/reunix-desktop-boot.log 2>&1
    ;;
esac
exit 0
EOF
chmod 755 /etc/rc2.d/S99reunix-desktop

[ -d /work/reunix ] || mkdir /work/reunix
if [ ! -f /work/reunix/welcome.txt ]; then
    cat > /work/reunix/welcome.txt <<'EOF'
ReUnix Desktop 1.0 Preview (ReUnix Modern) on AT&T System V Release 4.2
================================================

This image boots straight into a native C11/Xlib desktop on UnixWare 1.0.
The X server is the USL XWIN WGS X11R5 server (1280x1024, 8-bit PseudoColor).
Anti-aliased text uses FreeType 2.1.10 with the original USL Type 1 fonts.

Open Applications from the panel or the dock for the full C11 suite:
Files, Editor, Calculator, Clock & Calendar, Terminal (/bin/sh on a pty),
Image Viewer, Archive Manager, Disk Usage, System Monitor, Screenshot,
Settings, Package Manager and Menu Editor.  AT&T vi and AT&T ed stay
labelled ORIGINAL.
EOF
fi
if [ ! -f /work/reunix/notes.txt ]; then cp /work/reunix/welcome.txt /work/reunix/notes.txt; fi
sync
ls -l /usr/local/bin/reunix-desktop /usr/local/sbin/reunix-desktop /etc/rc2.d/S99reunix-desktop
echo "REUNIX_DESKTOP_BUILD_OK"
