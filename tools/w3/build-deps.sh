#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Cross-build the real upstream W3 dependency chain (zlib, libffi, GLib) for the
# ReUnix IA-32 True Unix sysroot. Installs into build-x86/w3 (overlay) and logs
# each step under build-x86/w3/logs.
#
# usage: tools/w3/build-deps.sh [zlib|libffi|glib|all]   (default: all)
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
SOURCES="${REUNIX_W3_SOURCES:-$HOME/.capy/work/reunix-w3/sources}"
WORK="${REUNIX_W3_WORK:-$ROOT/build-x86/w3/upstream}"
OVERLAY="${REUNIX_W3_PREFIX:-$ROOT/build-x86/w3}"
SYSROOT="${REUNIX_SYSROOT:-$ROOT/build-x86/sysroot}"
LOGS="${OVERLAY}/logs"
AR_BIN="llvm-ar"
command -v "${AR_BIN}" >/dev/null 2>&1 || AR_BIN="ar"
RANLIB_BIN="llvm-ranlib"
command -v "${RANLIB_BIN}" >/dev/null 2>&1 || RANLIB_BIN="ranlib"
CC="${ROOT}/tools/w3/i386-reunix-cc"
CXX="${ROOT}/tools/w3/i386-reunix-cxx"
PKG_CONFIG="${ROOT}/tools/w3/i386-reunix-pkg-config"
MODE="${1:-all}"

mkdir -p "${WORK}" "${LOGS}" "${OVERLAY}/usr/lib" "${OVERLAY}/usr/include"
sh "${ROOT}/tools/build-trueunix-sysroot.sh" > "${LOGS}/sysroot.log" 2>&1
[ -f "${SOURCES}/zlib-1.3.1.tar.gz" ] || sh "${ROOT}/tools/w3/fetch-sources.sh"

build_zlib() {
    rm -rf "${WORK}/zlib-1.3.1"
    tar xzf "${SOURCES}/zlib-1.3.1.tar.gz" -C "${WORK}"
    obj="${WORK}/zlib-obj"
    mkdir -p "${obj}"
    cflags="-target i386-unknown-none-elf -march=i486 -m32 -std=c11 -Os -ffreestanding -fno-builtin -fno-stack-protector -fno-pic -fno-pie -nostdinc -I${OVERLAY}/usr/include -I${SYSROOT}/usr/include -I${WORK}/zlib-1.3.1 -DZ_HAVE_UNISTD_H"
    ok=0
    for source in adler32 crc32 deflate infback inffast inflate inftrees trees zutil compress uncompr gzclose gzlib gzread gzwrite; do
        clang ${cflags} -c "${WORK}/zlib-1.3.1/${source}.c" -o "${obj}/${source}.o" || return 1
        ok=$((ok + 1))
    done
    rm -f "${OVERLAY}/usr/lib/libz.a"
    "${AR_BIN}" rcs "${OVERLAY}/usr/lib/libz.a" "${obj}"/*.o
    cp "${WORK}/zlib-1.3.1/zlib.h" "${WORK}/zlib-1.3.1/zconf.h" "${OVERLAY}/usr/include/"
    echo "zlib 1.3.1: built ${ok} objects -> ${OVERLAY}/usr/lib/libz.a"
}

build_libffi() {
    rm -rf "${WORK}/libffi-3.4.6"
    tar xzf "${SOURCES}/libffi-3.4.6.tar.gz" -C "${WORK}"
    (cd "${WORK}/libffi-3.4.6" && \
        CC="${CC}" AR="${AR_BIN}" RANLIB="${RANLIB_BIN}" CFLAGS="-fPIC -O2" \
        ./configure --host=i386-unknown-elf --prefix="${OVERLAY}/usr" \
            --disable-shared --disable-docs --disable-builddir && \
        make -j4 && make install)
    echo "libffi 3.4.6: built -> ${OVERLAY}/usr/lib/libffi.a"
}

build_glib() {
    rm -rf "${WORK}/glib-2.74.7"
    tar xJf "${SOURCES}/glib-2.74.7.tar.xz" -C "${WORK}"
    cat > "${WORK}/cross-i386-reunix.txt" <<CROSSEOF
[binaries]
c = '${CC}'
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
c_args = ['-Os', '-ffunction-sections', '-fdata-sections']
cpp_args = ['-Os', '-ffunction-sections', '-fdata-sections']
CROSSEOF
    pyshim="${WORK}/pyshim"
    mkdir -p "${pyshim}/distutils"
    : > "${pyshim}/distutils/__init__.py"
    cat > "${pyshim}/distutils/version.py" <<'PYEOF'
class LooseVersion:
    def __init__(self, vstring=None):
        self.vstring = str(vstring)
        self.version = [int(p) if p.isdigit() else p for p in self.vstring.replace("-", ".").split(".")]

    def _key(self):
        return [(0, v) if isinstance(v, int) else (1, str(v)) for v in self.version]

    def __eq__(self, other): return self._key() == other._key()
    def __lt__(self, other): return self._key() < other._key()
    def __le__(self, other): return self._key() <= other._key()
    def __gt__(self, other): return self._key() > other._key()
    def __ge__(self, other): return self._key() >= other._key()
    def __str__(self): return self.vstring


class StrictVersion(LooseVersion):
    pass
PYEOF
    if [ ! -d "${WORK}/glib-2.74.7/subprojects/pcre2-10.40" ]; then
        (cd "${WORK}/glib-2.74.7" && PYTHONPATH="${pyshim}" meson subprojects download) || true
    fi
    case "${SYSROOT}" in
        *sysroot-s4*)
            for p in "${ROOT}"/tools/w3/patches/glib/*.patch; do
                [ -f "$p" ] || continue
                patch -d "${WORK}/glib-2.74.7" -p1 --forward -s < "$p"
            done
            ;;
    esac
    (cd "${WORK}/glib-2.74.7" && \
        PYTHONPATH="${pyshim}" meson setup build-i386 --cross-file "${WORK}/cross-i386-reunix.txt" -Doptimization=s -Ddebug=false \
            -Dtests=false -Dnls=disabled -Dlibmount=disabled -Dselinux=disabled -Dxattr=false \
            -Ddefault_library=static && \
        PYTHONPATH="${pyshim}" ninja -C build-i386 -k 0 \
            glib/libglib-2.0.a gobject/libgobject-2.0.a gmodule/libgmodule-2.0.a \
            gio/libgio-2.0.a gio/xdgmime/libxdgmime.a \
            subprojects/pcre2-10.40/libpcre2-8.a subprojects/proxy-libintl/libintl.a \
            glib/libcharset/libcharset.a glib/gnulib/libgnulib.a)
    echo "glib 2.74.7: core+GObject+GIO built -> ${WORK}/glib-2.74.7/build-i386/{glib,gobject,gio,gmodule}"
}

case "${MODE}" in
    zlib)
        if ! build_zlib > "${LOGS}/zlib.log" 2>&1; then
            cat "${LOGS}/zlib.log" >&2
            exit 1
        fi
        cat "${LOGS}/zlib.log"
        ;;
    libffi) build_libffi 2>&1 | tee "${LOGS}/libffi.log" ;;
    glib) build_glib 2>&1 | tee "${LOGS}/glib.log" ;;
    all)
        build_zlib 2>&1 | tee "${LOGS}/zlib.log"
        build_libffi 2>&1 | tee "${LOGS}/libffi.log"
        build_glib 2>&1 | tee "${LOGS}/glib.log" || echo "glib: see ${LOGS}/glib.log (GIO subset unfinished)"
        ;;
    *) echo "usage: $0 [zlib|libffi|glib|all]" >&2; exit 2 ;;
esac
