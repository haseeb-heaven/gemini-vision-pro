#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Boot the V7 guest, run the real upstream GLib 2.74.7 core probe, require the marker.
set -eu

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
VERSION_NUM="$(sed -n '1s/-[^-]*$//p' "${ROOT_DIR}/VERSION" | tr -d '[:space:]')"
IMAGE="${REUNIX_W3_IMAGE:-${ROOT_DIR}/build-x86/reunix-${VERSION_NUM}-x86.img}"
V7FS="${ROOT_DIR}/build/v7fs_tool"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT

if ! command -v qemu-system-i386 >/dev/null 2>&1; then
    echo "missing qemu-system-i386" >&2
    exit 2
fi
if [ ! -f "${IMAGE}" ] || [ ! -x "${V7FS}" ]; then
    echo "build the image first: ./tools/build-reunix-image.sh (or set REUNIX_W3_IMAGE)" >&2
    exit 2
fi

GLIB_WORK="${REUNIX_W3_WORK:-${ROOT_DIR}/build-x86/w3/upstream}"
G="${GLIB_WORK}/glib-2.74.7"
B="${G}/build-i386"
OVERLAY="${REUNIX_W3_PREFIX:-${ROOT_DIR}/build-x86/w3}"
if [ ! -f "${B}/glib/libglib-2.0.a" ] || [ ! -f "${B}/gobject/libgobject-2.0.a" ] || \
   [ ! -f "${OVERLAY}/usr/lib/libffi.a" ]; then
    if [ ! -f "${OVERLAY}/usr/lib/libz.a" ]; then
        echo "building W3 zlib overlay (tools/w3/build-deps.sh zlib)"
        sh "${ROOT_DIR}/tools/w3/build-deps.sh" zlib
    fi
    if [ ! -f "${OVERLAY}/usr/lib/libffi.a" ]; then
        echo "building W3 libffi overlay (tools/w3/build-deps.sh libffi)"
        sh "${ROOT_DIR}/tools/w3/build-deps.sh" libffi
    fi
    if [ ! -f "${B}/glib/libglib-2.0.a" ] || [ ! -f "${B}/gobject/libgobject-2.0.a" ]; then
        echo "building W3 GLib 2.74.7 (tools/w3/build-deps.sh glib)"
        sh "${ROOT_DIR}/tools/w3/build-deps.sh" glib
    fi
fi

"${ROOT_DIR}/tools/w3/i386-reunix-cc" -o "${WORK_DIR}/w3glib" "${ROOT_DIR}/os/user/cmd_w3_glib_test.c" \
    -I"${G}" -I"${B}" -I"${G}/glib" -I"${B}/glib" -I"${G}/gobject" -I"${B}/gobject" \
    "${B}/gobject/libgobject-2.0.a" "${B}/glib/libglib-2.0.a" \
    "${B}/subprojects/pcre2-10.40/libpcre2-8.a" "${B}/subprojects/proxy-libintl/libintl.a" \
    "${B}/glib/libcharset/libcharset.a" "${B}/glib/gnulib/libgnulib.a" "${OVERLAY}/usr/lib/libffi.a"

llvm-strip "${WORK_DIR}/w3glib"

cp "${IMAGE}" "${WORK_DIR}/test.img"
"${V7FS}" put "${WORK_DIR}/test.img" e "${WORK_DIR}/w3glib" /bin/w3glib 0755
"${V7FS}" mknod "${WORK_DIR}/test.img" a /dev/sr0 020666 3 0
cat > "${WORK_DIR}/profile" <<'PROFILE'
PATH=/usr/bin:/bin
export PATH
/etc/mount /dev/hd0e /usr >/dev/null 2>&1
exec /bin/sh < /dev/sr0 > /dev/sr0 2>&1
PROFILE
"${V7FS}" put "${WORK_DIR}/test.img" a "${WORK_DIR}/profile" /.profile 0755

LOG="${WORK_DIR}/serial.log"
(
    sleep 14
    printf '/usr/bin/w3glib\n'
    sleep 8
) | timeout 60 qemu-system-i386 -M pc -m 1024 -rtc base=utc \
        -drive file="${WORK_DIR}/test.img",format=raw,media=disk \
        -nic none -vga std -display none -serial stdio -monitor none > "${LOG}" 2>&1 || true

if grep -q "REUNIX_W3_GLIB_OK" "${LOG}"; then
    grep "REUNIX_W3_" "${LOG}" | tr -d '\000'
    echo "PASS w3-glib-upstream"
    exit 0
fi
echo "FAIL w3-glib-upstream" >&2
tr -d '\000' < "${LOG}" | tail -30 >&2
exit 1
