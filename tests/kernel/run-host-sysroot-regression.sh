#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Regression for the sysroot link metadata: the V7 sysroot must resolve
# gtk+-3.0 via pkg-config (atk/libepoxy modules) and the SVR4.2 syscall backend
# must define waitpid so the W3/GTK3/MATE S4 guests link.
set -eu

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
WORK_DIR="$(mktemp -d)"

cleanup() {
    rm -rf "${WORK_DIR}"
}
trap cleanup EXIT

sh "${ROOT_DIR}/tools/build-trueunix-sysroot.sh" > "${WORK_DIR}/sysroot.log" 2>&1
SYSROOT_PC="${ROOT_DIR}/build-x86/sysroot/bin/i386-trueunix-pkg-config"
SYSROOT_CC="${ROOT_DIR}/build-x86/sysroot/bin/i386-trueunix-cc"

for pkg in glib-2.0 gio-unix-2.0 gtk+-3.0 x11 dbus-1 cairo pango atk libepoxy; do
    if ! "${SYSROOT_PC}" --exists "${pkg}"; then
        echo "FAIL sysroot-regression: missing ${pkg}.pc" >&2
        exit 1
    fi
done

if ! "${SYSROOT_CC}" -Wall -Wextra -o "${WORK_DIR}/gtk3test" \
        "${ROOT_DIR}/os/user/cmd_gtk3test.c" \
        $("${SYSROOT_PC}" --cflags --libs gtk+-3.0) > "${WORK_DIR}/gtk3-link.log" 2>&1; then
    echo "FAIL sysroot-regression: gtk+-3.0 link failed" >&2
    tail -20 "${WORK_DIR}/gtk3-link.log" >&2
    exit 1
fi

sh "${ROOT_DIR}/tools/w3/build-svr4-sysroot.sh" > "${WORK_DIR}/svr4-sysroot.log" 2>&1
S4_SYSROOT="${ROOT_DIR}/build-x86/sysroot-s4"
printf '#include <sys/wait.h>\nint main(void) { int st; return waitpid(-1, &st, 0) == 0; }\n' \
    > "${WORK_DIR}/waitpid.c"
if ! REUNIX_SYSROOT="${S4_SYSROOT}" \
        "${ROOT_DIR}/tools/w3/i386-reunix-cc" -o "${WORK_DIR}/waitpid" \
        "${WORK_DIR}/waitpid.c" > "${WORK_DIR}/svr4-link.log" 2>&1; then
    echo "FAIL sysroot-regression: SVR4 waitpid link failed" >&2
    tail -20 "${WORK_DIR}/svr4-link.log" >&2
    exit 1
fi

echo "SYSROOT_REGRESSION_OK"
