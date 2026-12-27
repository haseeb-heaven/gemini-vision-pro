#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Verify kernel AF_INET loopback SOCK_STREAM & SOCK_DGRAM in QEMU.

set -eu

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
VERSION_STR="$(tr -d '[:space:]' < "${ROOT_DIR}/VERSION")"
VERSION_NUM="$(printf '%s' "${VERSION_STR}" | sed -n '1s/-[^-]*$//p')"
ARTIFACT_ID="${VERSION_NUM}"
case "${VERSION_STR}" in
    *-v[0-9]*) ARTIFACT_ID="${VERSION_STR##*-}-${VERSION_NUM}" ;;
    *) ;;
esac
IMAGE="${REUNIX_IMAGE:-${ROOT_DIR}/build-x86/reunix-${ARTIFACT_ID}-x86.img}"
V7FS="${ROOT_DIR}/build/v7fs_tool"
SYSROOT_CC="${ROOT_DIR}/build-x86/sysroot/bin/i386-trueunix-cc"
WORK_DIR="$(mktemp -d)"

cleanup() {
    rm -rf "${WORK_DIR}"
}
trap cleanup EXIT

if ! command -v qemu-system-i386 >/dev/null 2>&1; then
    echo "missing qemu-system-i386" >&2
    exit 2
fi

if [ ! -f "${IMAGE}" ] || [ ! -x "${V7FS}" ]; then
    echo "build the image first: ./tools/build-reunix-image.sh" >&2
    exit 2
fi

"${ROOT_DIR}/tools/build-trueunix-sysroot.sh"
"${SYSROOT_CC}" -Wall -Wextra -o "${WORK_DIR}/inettest" "${ROOT_DIR}/os/user/cmd_inettest.c"

cp "${IMAGE}" "${WORK_DIR}/test.img"
"${V7FS}" put "${WORK_DIR}/test.img" e "${WORK_DIR}/inettest" /bin/inettest 0755
"${V7FS}" mknod "${WORK_DIR}/test.img" a /dev/sr0 020666 3 0
cat > "${WORK_DIR}/profile" <<'EOF'
PATH=/usr/bin:/bin
export PATH
/etc/mount /dev/hd0e /usr >/dev/null 2>&1
exec /bin/sh < /dev/sr0 > /dev/sr0 2>&1
EOF
"${V7FS}" put "${WORK_DIR}/test.img" a "${WORK_DIR}/profile" /.profile 0755

LOG="${WORK_DIR}/serial.log"
(
    sleep 12
    printf '/usr/bin/inettest\n'
    sleep 6
) | timeout 90 qemu-system-i386 -M pc -m 1024 -rtc base=utc \
        -drive file="${WORK_DIR}/test.img",format=raw,media=disk \
        -nic none -vga std -display none -serial stdio -monitor none > "${LOG}" 2>&1 || true

if grep -q "REUNIX_AF_INET_OK" "${LOG}"; then
    echo "PASS kernel-af-inet"
    exit 0
fi

echo "FAIL kernel-af-inet" >&2
tr -d '\000' < "${LOG}" | tail -40 >&2
exit 1
