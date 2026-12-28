# ReUnix project code; not part of original Research Unix V7.
# Shared helpers for tests/drivers/*.sh. Source this file with ROOT_DIR set.

DRIVERS_CLANG="${CLANG:-clang}"
DRIVERS_LD="${LD:-ld.lld}"
DRIVERS_CFLAGS="-target i386-unknown-none-elf -march=i386 -m32 -std=c11 -Os -ffreestanding -fno-builtin -fno-stack-protector -fno-pic -fno-pie -nostdinc -Wall -Wextra -DREUNIX_V7_TARGET"

drivers_has_qemu() {
    command -v qemu-system-i386 >/dev/null 2>&1
}

# drivers_image_path
# Resolves the bootable image path with the same artifact naming rule as
# tools/build-reunix-image.sh (e.g. VERSION 0.2.1-v10 -> reunix-v10-0.2.1-x86.img).
drivers_image_path() {
    version_str="$(tr -d '[:space:]' < "${ROOT_DIR}/VERSION")"
    version_num="$(printf '%s' "${version_str}" | sed -n '1s/-[^-]*$//p')"
    artifact_id="${version_num}"
    case "${version_str}" in
        *-v[0-9]*) artifact_id="${version_str##*-}-${version_num}" ;;
    esac
    printf '%s\n' "${ROOT_DIR}/build-x86/reunix-${artifact_id}-x86.img"
}

drivers_find_ld() {
    if command -v "${DRIVERS_LD}" >/dev/null 2>&1; then
        return 0
    fi
    if [ -x /opt/homebrew/opt/llvm/bin/ld.lld ]; then
        DRIVERS_LD=/opt/homebrew/opt/llvm/bin/ld.lld
        return 0
    fi
    return 1
}

# drivers_build_guest <source.c> <out-binary>
# Builds a freestanding guest test program using the same toolchain and
# runtime objects as tools/build-v7-userland.sh.
drivers_build_guest() {
    src="$1"
    out="$2"
    drivers_find_ld || { echo "ld.lld not found" >&2; return 1; }
    obj="${out}.o"
    elf="${out}.elf"
    ${DRIVERS_CLANG} ${DRIVERS_CFLAGS} \
        -I"${ROOT_DIR}/os/user/include" \
        -I"${ROOT_DIR}/os/user/compat" \
        -I"${ROOT_DIR}/include" \
        -c "${src}" -o "${obj}"
    "${DRIVERS_LD}" -m elf_i386 -z norelro -T "${ROOT_DIR}/os/user/linker.ld" \
        -o "${elf}" \
        "${ROOT_DIR}/build-x86/user-obj/v7_crt0.o" \
        "${ROOT_DIR}/build-x86/user-obj/v7_syscalls.o" \
        "${ROOT_DIR}/build-x86/user-obj/v7_libc.o" \
        "${ROOT_DIR}/build-x86/user-obj/v7_locale.o" \
        "${obj}"
    "${ROOT_DIR}/build/elf2aout" --magic 0407 "${elf}" "${out}"
}

# drivers_prepare_image <source-image> <dest-image> <guest-binary> [name-in-/usr/bin]
# Copies the boot image, installs serial-shell /.profile and the guest binary
# under /bin on partition e (mounted on /usr by the profile).
drivers_prepare_image() {
    src="$1"
    dst="$2"
    bin="$3"
    name="${4:-drvtest}"
    cp "${src}" "${dst}"
    "${ROOT_DIR}/build/v7fs_tool" mknod "${dst}" a /dev/sr0 020666 3 0 >/dev/null 2>&1 || true
    "${ROOT_DIR}/build/v7fs_tool" put "${dst}" a "${ROOT_DIR}/tests/boot/serial-shell.profile" /.profile 0755
    "${ROOT_DIR}/build/v7fs_tool" put "${dst}" e "${bin}" "/bin/${name}" 0755
}

# drivers_wait_log <log> <marker> <seconds>
# Waits up to the given number of seconds for marker to appear in the log.
drivers_wait_log() {
    log="$1"
    marker="$2"
    limit="$3"
    i=0
    while [ "${i}" -lt "${limit}" ]; do
        if grep -q "${marker}" "${log}" 2>/dev/null; then
            return 0
        fi
        sleep 1
        i=$((i + 1))
    done
    return 1
}

# drivers_qmp <unix-socket> <json-command>
# Sends one QMP command on a fresh connection (QEMU requires qmp_capabilities).
drivers_qmp() {
    sock="$1"
    cmd="$2"
    ( printf '{"execute":"qmp_capabilities"}\n%s\n' "${cmd}"; sleep 0.3 ) |
        timeout 0.4 nc -U "${sock}" >/dev/null 2>&1 || true
}

# drivers_qmp_stream <unix-socket> <json-command-file>
# Streams a batch of QMP commands on one connection (used for input storms).
drivers_qmp_stream() {
    sock="$1"
    file="$2"
    ( printf '{"execute":"qmp_capabilities"}\n'; cat "${file}"; sleep 1.0 ) |
        timeout 2 nc -U "${sock}" >/dev/null 2>&1 || true
}

# drivers_kill_pid <pid>
drivers_kill_pid() {
    pid="$1"
    if [ -n "${pid}" ]; then
        kill "${pid}" 2>/dev/null || true
        wait "${pid}" 2>/dev/null || true
    fi
}
