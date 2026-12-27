#!/bin/sh
# Install the current ReUnix Xorg + marco build artifacts onto a fresh copy of
# the harness base image, mirroring the marco-debug-x.sh install sequence.
# Not part of the repo; helper for the modern-ude marco bring-up track.
set -eu

ROOT_DIR=/Users/haseeb-mir/Documents/Code/ReUnix-worktrees/modern-ude
BASE_IMAGE="${ROOT_DIR}/build-x86/reunix-0.0.4-x86.img"
V7FS="${ROOT_DIR}/build/v7fs_tool"

WORK_DIR="${1:-/private/var/folders/q0/rj0k1xgn28x14thfz4gnbm5c0000gn/T/opencode/marco-debug-x}"
mkdir -p "$WORK_DIR"
IMG="${WORK_DIR}/test.img"

if [ ! -f "$BASE_IMAGE" ]; then
    echo "Missing base image: $BASE_IMAGE" >&2
    exit 1
fi

cp "$BASE_IMAGE" "$IMG"

soname_of() {
    llvm-readelf -d "$1" | sed -n 's/.*Library soname: \[\(.*\)\]/\1/p'
}

install_shared_lib() {
    lib="$1"
    soname="$(soname_of "$lib")"
    "$V7FS" put "$IMG" a "$lib" "/lib/${soname}" 0755
}

# Binaries and shared libs live on the root filesystem (-a) in this image.
"$V7FS" put "$IMG" a "${ROOT_DIR}/build-x86/Xorg" /bin/Xorg 0755
"$V7FS" put "$IMG" a "${ROOT_DIR}/build-mate/marco/src/marco" /bin/marco 0755
"$V7FS" put "$IMG" a "${ROOT_DIR}/build-x86/ld.so.1" /lib/ld.so.1 0755
install_shared_lib "${ROOT_DIR}/build-mate/marco/src/libmarco-private.so.2.2901.0"
install_shared_lib "${ROOT_DIR}/build-x86/sysroot/usr/lib/libmate-desktop-2.so.17.1.4"

# marco needs at least one window-border theme. V7 path components are limited
# to 14 characters, so the theme XML is installed as theme-1.xml and the glib
# shim translates the upstream "metacity-theme-1.xml" request.
"$V7FS" mkdir "$IMG" e /share/themes/Simple/metacity-1 0755
"$V7FS" put "$IMG" e \
    "${ROOT_DIR}/build-x86/sysroot/usr/share/themes/ClearlooksRe/metacity-1/metacity-theme-1.xml" \
    /share/themes/Simple/metacity-1/theme-1.xml 0644

# GSettings schemas: V7 basenames are limited to 14 characters, so the MATE
# schemas are installed under short basenames and the GLib shim scans the
# whole directory.
"$V7FS" mkdir "$IMG" e /share/glib-2.0/schemas 0755
"$V7FS" put "$IMG" e \
    "${ROOT_DIR}/build-x86/sysroot/usr/share/glib-2.0/schemas/org.mate.marco.gschema.xml" \
    /share/glib-2.0/schemas/marco.xml 0644

# Serial-redirect device node for the harness console.
"$V7FS" mknod "$IMG" a /dev/sr0 020666 3 0

echo "installed test image: $IMG"
"$V7FS" ls "$IMG" a /bin/Xorg >/dev/null
"$V7FS" ls "$IMG" a /bin/marco >/dev/null
"$V7FS" ls "$IMG" a /lib/ld.so.1 >/dev/null
echo "ok"
