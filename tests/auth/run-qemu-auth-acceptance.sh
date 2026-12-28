#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Scripted QEMU acceptance test for ReUnix accounts, authentication and sessions.
#
# Boots the real ReUnix image through getty/login on the serial console,
# rejects a wrong password, logs in as reunix/root/guest, verifies the shell
# runs with the right UID/GID, checks account-file protection, changes a
# password with passwd(1), logs out back to the login prompt, and re-logs in
# with the new password.

set -eu

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
VERSION_STR="$(tr -d '[:space:]' < "${ROOT_DIR}/VERSION")"
VERSION_NUM="$(printf '%s' "${VERSION_STR}" | sed -n '1s/-[^-]*$//p')"
ARTIFACT_ID="${VERSION_NUM}"
case "${VERSION_STR}" in
    *-v[0-9]*) ARTIFACT_ID="${VERSION_STR##*-}-${VERSION_NUM}" ;;
esac
IMAGE="${ROOT_DIR}/build-x86/reunix-${ARTIFACT_ID}-x86.img"
V7FS="${ROOT_DIR}/build/v7fs_tool"
ELF2AOUT="${ROOT_DIR}/build/elf2aout"
OBJ_DIR="${ROOT_DIR}/build-x86/user-obj"
WORK_DIR="$(mktemp -d)"

cleanup() {
    rm -rf "${WORK_DIR}"
}
trap cleanup EXIT

for tool in qemu-system-i386 timeout clang ld.lld; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "BLOCKED auth-acceptance: missing ${tool}" >&2
        exit 2
    fi
done
if [ ! -x "${V7FS}" ]; then
    echo "BLOCKED auth-acceptance: build host tools first (cmake -S . -B build && cmake --build build)" >&2
    exit 2
fi
if [ ! -f "${IMAGE}" ]; then
    echo "BLOCKED auth-acceptance: build the image first (tools/build-reunix-image.sh)" >&2
    exit 2
fi

if [ ! -f "${OBJ_DIR}/v7_libc.o" ]; then
    "${ROOT_DIR}/tools/build-v7-userland.sh"
fi
CFLAGS="-target i386-unknown-none-elf -march=i386 -m32 -std=c11 -Os -ffreestanding \
    -fno-builtin -fno-stack-protector -fno-pic -fno-pie -nostdinc -Wall -Wextra \
    -DREUNIX_V7_TARGET -I${ROOT_DIR}/os/user/include -I${ROOT_DIR}/include"
clang ${CFLAGS} -c "${ROOT_DIR}/tests/security/sec_probe.c" -o "${WORK_DIR}/sec_probe.o"
ld.lld -m elf_i386 -T "${ROOT_DIR}/os/user/linker.ld" -o "${WORK_DIR}/sec_probe.elf" \
    "${OBJ_DIR}/v7_crt0.o" "${OBJ_DIR}/v7_syscalls.o" "${OBJ_DIR}/v7_libc.o" \
    "${OBJ_DIR}/v7_locale.o" \
    "${WORK_DIR}/sec_probe.o"
"${ELF2AOUT}" --magic 0407 "${WORK_DIR}/sec_probe.elf" "${WORK_DIR}/sec_probe"

cp "${IMAGE}" "${WORK_DIR}/test.img"
"${V7FS}" mknod "${WORK_DIR}/test.img" a /dev/sr0 020666 3 0
"${V7FS}" put "${WORK_DIR}/test.img" a "${WORK_DIR}/sec_probe" /bin/sec_probe 0755
printf '%s\n' \
    'wheel:*:0:root' \
    'desk:*:1200:reunix' \
    'reunix:*:1000:reunix' \
    'guest:*:1001:guest' > "${WORK_DIR}/group"
"${V7FS}" put "${WORK_DIR}/test.img" a "${WORK_DIR}/group" /etc/group 0644

cat > "${WORK_DIR}/profile" <<'EOF'
PATH=/usr/bin:/bin
export PATH
/etc/mount /dev/hd0e /usr >/dev/null 2>&1
chmod 0600 /etc/shadow >/dev/null 2>&1
mkdir /root >/dev/null 2>&1
chmod 0700 /root >/dev/null 2>&1
mkdir /home >/dev/null 2>&1
chmod 0755 /home >/dev/null 2>&1
mkdir /home/reunix >/dev/null 2>&1
chown reunix /home/reunix >/dev/null 2>&1
chmod 0700 /home/reunix >/dev/null 2>&1
mkdir /home/guest >/dev/null 2>&1
chown guest /home/guest >/dev/null 2>&1
chmod 0700 /home/guest >/dev/null 2>&1
exec /etc/getty console < /dev/sr0 > /dev/sr0 2>&1
EOF
"${V7FS}" put "${WORK_DIR}/test.img" a "${WORK_DIR}/profile" /.profile 0755

LOG="${WORK_DIR}/serial.log"
(
    sleep 12
    printf 'reunix\n'
    sleep 2
    printf 'wrong1\n'
    sleep 2
    printf 'reunix\n'
    sleep 2
    printf 'wrong2\n'
    sleep 2
    printf 'reunix\n'
    sleep 2
    printf 'wrong3\n'
    sleep 3
    printf 'reunix\n'
    sleep 2
    printf 'reunix\n'
    sleep 3
    printf 'id\n'
    sleep 2
    printf '/bin/sec_probe groups 1200 && echo AUTH_SUPP_GROUPS_OK\n'
    sleep 2
    printf 'ls -l /etc/passwd /etc/shadow /bin/login\n'
    sleep 2
    printf 'cat /etc/shadow\n'
    sleep 2
    printf 'echo AUTH_SHADOW_DENIED\n'
    sleep 2
    printf 'echo HACK > /etc/passwd\n'
    sleep 2
    printf 'echo AUTH_PASSWD_PROTECTED\n'
    sleep 2
    printf 'logout\n'
    sleep 4
    printf 'root\n'
    sleep 2
    printf 'root\n'
    sleep 3
    printf 'id\n'
    sleep 2
    printf 'logout\n'
    sleep 4
    printf 'guest\n'
    sleep 2
    printf 'guest\n'
    sleep 3
    printf 'id\n'
    sleep 2
    printf 'passwd\n'
    sleep 2
    printf 'guest\n'
    sleep 2
    printf 'newpass\n'
    sleep 2
    printf 'newpass\n'
    sleep 3
    printf 'echo AUTH_PASSWD_OK\n'
    sleep 2
    printf 'logout\n'
    sleep 4
    printf 'guest\n'
    sleep 2
    printf 'newpass\n'
    sleep 3
    printf 'id\n'
    sleep 2
    printf 'echo AUTH_ACCEPTANCE_PASSED\n'
    sleep 2
    printf 'sync\n'
    sleep 4
    printf 'logout\n'
    sleep 2
) | timeout 130 qemu-system-i386 -M pc -m 1024 -rtc base=utc \
        -drive file="${WORK_DIR}/test.img",format=raw,media=disk \
        -vga std -display none -serial stdio -monitor none > "${LOG}" 2>&1 || true

fail_with_log() {
    echo "FAIL auth-acceptance: $1" >&2
    tr -d '\000' < "${LOG}" | tail -120 >&2
    exit 1
}

require_marker() {
    if ! grep -q "$1" "${LOG}"; then
        fail_with_log "missing serial marker: $1"
    fi
}

require_marker "ReUnix login: "
require_marker "Login incorrect"
wrong_count=$(grep -c "Login incorrect" "${LOG}" || true)
if [ "${wrong_count}" -lt 3 ]; then
    fail_with_log "expected 3 rejected wrong-password attempts, saw ${wrong_count}"
fi
require_marker "uid=1000(reunix) gid=1000(reunix)"
require_marker "uid=0(root) gid=0(wheel)"
require_marker "uid=1001(guest) gid=1001(guest)"
require_marker "rw-r--r-- 1 root"
require_marker "rw------- 1 root"
require_marker "rwxr-xr-x 1 root"
require_marker "cat: can't open /etc/shadow"
require_marker "AUTH_SHADOW_DENIED"
require_marker "/etc/passwd: cannot create"
require_marker "AUTH_PASSWD_PROTECTED"
require_marker "AUTH_PASSWD_OK"
require_marker "AUTH_ACCEPTANCE_PASSED"
require_marker "SEC_PROBE uid=1000 euid=1000 gid=1000 egid=1000"
require_marker "AUTH_SUPP_GROUPS_OK"
if grep -q '\$r1\$' "${LOG}"; then
    fail_with_log "password hash leaked to the serial console"
fi
if grep -q '^HACK:' "${LOG}"; then
    fail_with_log "non-root modified /etc/passwd"
fi
session_ended=$(grep -c "ReUnix login session ended" "${LOG}" || true)
if [ "${session_ended}" -lt 4 ]; then
    fail_with_log "logout did not return to login prompt ${session_ended} times"
fi

# Reboot the same disk image and prove the changed password and account
# database persisted across a machine restart.
LOG2="${WORK_DIR}/serial-reboot.log"
(
    sleep 12
    printf 'guest\n'
    sleep 2
    printf 'newpass\n'
    sleep 3
    printf 'id\n'
    sleep 2
    printf 'echo AUTH_REBOOT_PERSISTED\n'
    sleep 2
    printf 'logout\n'
    sleep 2
) | timeout 70 qemu-system-i386 -M pc -m 1024 -rtc base=utc \
        -drive file="${WORK_DIR}/test.img",format=raw,media=disk \
        -vga std -display none -serial stdio -monitor none > "${LOG2}" 2>&1 || true
if ! grep -q "AUTH_REBOOT_PERSISTED" "${LOG2}"; then
    echo "FAIL auth-acceptance: changed password did not persist across reboot" >&2
    tr -d '\000' < "${LOG2}" | tail -80 >&2
    exit 1
fi
if ! grep -q "uid=1001(guest) gid=1001(guest)" "${LOG2}"; then
    echo "FAIL auth-acceptance: reboot login did not reach guest shell" >&2
    exit 1
fi

echo "PASS auth-acceptance"
exit 0
