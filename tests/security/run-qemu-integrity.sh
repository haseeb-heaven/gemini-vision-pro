#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Boot-time kernel/image integrity verification acceptance (issue #574).
# 1. Clean image: kernel prints REUNIX_INTEGRITY_OK before init/login.
# 2. Tampered /bin/login: hash mismatch fails closed (panic, no login prompt).
# 3. Tampered /etc/integrity signature: bad_signature fails closed.

set -eu

ROOT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)"
VERSION_STR="$(tr -d '[:space:]' < "${ROOT_DIR}/VERSION")"
VERSION_NUM="$(printf '%s' "${VERSION_STR}" | sed -n '1s/-[^-]*$//p')"
ARTIFACT_ID="${VERSION_NUM}"
case "${VERSION_STR}" in
    *-v[0-9]*) ARTIFACT_ID="${VERSION_STR##*-}-${VERSION_NUM}" ;;
esac
IMAGE="${ROOT_DIR}/build-x86/reunix-${ARTIFACT_ID}-x86.img"
V7FS="${ROOT_DIR}/build/v7fs_tool"
WORK_DIR="$(mktemp -d)"

cleanup() {
    rm -rf "${WORK_DIR}"
}
trap cleanup EXIT

for tool in qemu-system-i386 timeout; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "BLOCKED integrity-acceptance: missing ${tool}" >&2
        exit 2
    fi
done
if [ ! -x "${V7FS}" ]; then
    echo "BLOCKED integrity-acceptance: build host tools first" >&2
    exit 2
fi
if [ ! -f "${IMAGE}" ]; then
    echo "BLOCKED integrity-acceptance: build the image first" >&2
    exit 2
fi

prepare_profile() {
    img="$1"
    "${V7FS}" mknod "${img}" a /dev/sr0 020666 3 0
    printf '%s\n' \
        'PATH=/usr/bin:/bin' \
        'export PATH' \
        '/etc/mount /dev/hd0e /usr >/dev/null 2>&1' \
        'exec /etc/getty console < /dev/sr0 > /dev/sr0 2>&1' > "${WORK_DIR}/profile"
    "${V7FS}" put "${img}" a "${WORK_DIR}/profile" /.profile 0755
}

boot_capture() {
    img="$1"
    log="$2"
    ( sleep 14 ) | timeout 24 qemu-system-i386 -M pc -m 1024 -rtc base=utc \
        -drive file="${img}",format=raw,media=disk \
        -vga std -display none -serial stdio -monitor none > "${log}" 2>&1 || true
}

# 1. Clean boot verifies the manifest and reaches the login prompt.
EXPECTED_DIGEST="$(sed -n 's/^REUNIX_INTEGRITY_DIGEST //p' "${ROOT_DIR}/build-x86/integrity-digest.txt")"
if [ -z "${EXPECTED_DIGEST}" ]; then
    echo "FAIL integrity-acceptance: missing build-x86/integrity-digest.txt" >&2
    exit 1
fi
cp "${IMAGE}" "${WORK_DIR}/clean.img"
prepare_profile "${WORK_DIR}/clean.img"
boot_capture "${WORK_DIR}/clean.img" "${WORK_DIR}/clean.log"
if ! grep -q "REUNIX_INTEGRITY_OK files=" "${WORK_DIR}/clean.log"; then
    echo "FAIL integrity-acceptance: clean boot did not report REUNIX_INTEGRITY_OK" >&2
    tr -d '\000' < "${WORK_DIR}/clean.log" | head -40 >&2
    exit 1
fi
if ! grep -q "REUNIX_INTEGRITY_DIGEST ${EXPECTED_DIGEST}" "${WORK_DIR}/clean.log"; then
    echo "FAIL integrity-acceptance: clean boot digest does not match published digest" >&2
    tr -d '\000' < "${WORK_DIR}/clean.log" | head -40 >&2
    exit 1
fi
if grep -q "REUNIX_INTEGRITY_FAIL" "${WORK_DIR}/clean.log"; then
    echo "FAIL integrity-acceptance: clean boot reported integrity failure" >&2
    exit 1
fi
if ! grep -q "ReUnix login: " "${WORK_DIR}/clean.log"; then
    echo "FAIL integrity-acceptance: clean boot did not reach login prompt" >&2
    exit 1
fi
echo "PASS integrity-clean-boot"

# 2. Tampered login binary must be detected and fail closed.
cp "${IMAGE}" "${WORK_DIR}/tamper-bin.img"
printf 'tampered-login-binary\n' > "${WORK_DIR}/junk"
"${V7FS}" put "${WORK_DIR}/tamper-bin.img" a "${WORK_DIR}/junk" /bin/login 0755
prepare_profile "${WORK_DIR}/tamper-bin.img"
boot_capture "${WORK_DIR}/tamper-bin.img" "${WORK_DIR}/tamper-bin.log"
if ! grep -q "REUNIX_INTEGRITY_FAIL reason=hash_mismatch path=/bin/login" \
    "${WORK_DIR}/tamper-bin.log"; then
    echo "FAIL integrity-acceptance: tampered /bin/login not detected" >&2
    tr -d '\000' < "${WORK_DIR}/tamper-bin.log" | head -40 >&2
    exit 1
fi
if grep -q "ReUnix login: " "${WORK_DIR}/tamper-bin.log"; then
    echo "FAIL integrity-acceptance: unverified image reached login prompt" >&2
    exit 1
fi
echo "PASS integrity-tampered-binary"

# 3. Forged manifest signature must be rejected and fail closed.
cp "${IMAGE}" "${WORK_DIR}/tamper-sig.img"
{
    printf '%064d  /unix\n' 0
    printf 'sig %064d\n' 0
} > "${WORK_DIR}/bad-manifest"
"${V7FS}" put "${WORK_DIR}/tamper-sig.img" a "${WORK_DIR}/bad-manifest" /etc/integrity 0644
prepare_profile "${WORK_DIR}/tamper-sig.img"
boot_capture "${WORK_DIR}/tamper-sig.img" "${WORK_DIR}/tamper-sig.log"
if ! grep -q "REUNIX_INTEGRITY_FAIL reason=bad_signature" "${WORK_DIR}/tamper-sig.log"; then
    echo "FAIL integrity-acceptance: forged manifest signature not rejected" >&2
    tr -d '\000' < "${WORK_DIR}/tamper-sig.log" | head -40 >&2
    exit 1
fi
if grep -q "ReUnix login: " "${WORK_DIR}/tamper-sig.log"; then
    echo "FAIL integrity-acceptance: forged manifest reached login prompt" >&2
    exit 1
fi
echo "PASS integrity-forged-signature"

echo "PASS integrity-acceptance"
exit 0
