#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Build and run the process-model QEMU tests.
#
# Each case boots the ReUnix IA-32 image, runs one test binary, and requires
# that binary's success marker in the serial log.
#
# Usage: tests/process/run-qemu-process-tests.sh [case ...]
# Cases: fork_wait pipe_ipc signals exec resources table stack

set -eu

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
VERSION_STR="$(tr -d '[:space:]' < "${ROOT_DIR}/VERSION")"
VERSION_NUM="$(sed -n '1s/-[^-]*$//p' "${ROOT_DIR}/VERSION" | tr -d '[:space:]')"
ARTIFACT_ID="${VERSION_NUM}"
case "${VERSION_STR}" in
    *-v[0-9]*) ARTIFACT_ID="${VERSION_STR##*-}-${VERSION_NUM}" ;;
    *) ;;
esac
IMAGE="${ROOT_DIR}/build-x86/reunix-${ARTIFACT_ID}-x86.img"
if [ ! -f "${IMAGE}" ]; then
    IMAGE="${ROOT_DIR}/build-x86/reunix-${VERSION_NUM}-x86.img"
fi
V7FS="${ROOT_DIR}/build/v7fs_tool"
ELF2AOUT="${ROOT_DIR}/build/elf2aout"
OBJ_DIR="${ROOT_DIR}/build-x86/user-obj"
BIN_DIR="${ROOT_DIR}/build-x86/process-tests"
MEM="${PROCESS_TEST_MEM:-32M}"
WORK_DIR="$(mktemp -d)"
KEEP_LOGS="${PROCESS_TEST_KEEP_LOGS:-0}"
CASE_LOG_DIR="${ROOT_DIR}/build-x86/process-test-logs"

trap 'if [ "${KEEP_LOGS}" = "1" ]; then mkdir -p "${CASE_LOG_DIR}"; cp "${WORK_DIR}"/*.serial.log "${CASE_LOG_DIR}/" 2>/dev/null || true; echo "logs kept in ${CASE_LOG_DIR}"; fi; rm -rf "${WORK_DIR}"' EXIT

for tool in clang ld.lld qemu-system-i386; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "missing ${tool}" >&2
        exit 2
    fi
done
if [ ! -x "${V7FS}" ] || [ ! -x "${ELF2AOUT}" ]; then
    echo "build the host tools first: cmake -S . -B build && cmake --build build" >&2
    exit 2
fi
if [ ! -f "${IMAGE}" ]; then
    echo "build the image first: REUNIX_MATERIALS=... ./tools/build-reunix-image.sh" >&2
    exit 2
fi
if [ ! -f "${OBJ_DIR}/v7_libc.o" ]; then
    "${ROOT_DIR}/tools/build-v7-userland.sh"
fi

mkdir -p "${BIN_DIR}"

clang -target i386-unknown-none-elf -m32 -c "${ROOT_DIR}/tests/process/process_test_sys.S" \
    -o "${BIN_DIR}/process_test_sys.o"

link_bin() {
    link_src="$1"
    link_name="$2"
    clang -target i386-unknown-none-elf -march=i386 -m32 -std=c11 -Os -ffreestanding \
        -fno-builtin -fno-stack-protector -fno-pic -fno-pie -nostdinc -Wall -Wextra \
        -DREUNIX_V7_TARGET -I"${ROOT_DIR}/tests/process" -I"${ROOT_DIR}/os/user/include" \
        -I"${ROOT_DIR}/include" \
        -c "${link_src}" -o "${BIN_DIR}/${link_name}.o"
    ld.lld -m elf_i386 -z norelro -T "${ROOT_DIR}/os/user/linker.ld" -o "${BIN_DIR}/${link_name}.elf" \
        "${OBJ_DIR}/v7_crt0.o" "${OBJ_DIR}/v7_syscalls.o" "${OBJ_DIR}/v7_libc.o" \
        "${OBJ_DIR}/v7_locale.o" \
        "${BIN_DIR}/process_test_sys.o" "${BIN_DIR}/${link_name}.o"
    "${ELF2AOUT}" --magic 0407 "${BIN_DIR}/${link_name}.elf" "${BIN_DIR}/${link_name}"
}

# V7 directory entries are limited to 14 characters, so installed names are short.
build_case_bin() {
    build_src="$1"
    build_bin="$2"
    if [ -f "${ROOT_DIR}/tests/process/${build_src}.c" ]; then
        link_bin "${ROOT_DIR}/tests/process/${build_src}.c" "${build_bin}"
    fi
}

build_case_bin process_fork_wait pfork
build_case_bin process_pipe_ipc pipipc
build_case_bin process_signals psig
build_case_bin process_exec pexec
build_case_bin process_resources presrc
build_case_bin process_table ptable
build_case_bin process_stack pstack
# Exec targets: one installed as a.out (0407), one as raw ELF32 ET_EXEC.
link_bin "${ROOT_DIR}/tests/process/process_exec_helper.c" phaout
cp "${BIN_DIR}/phaout.elf" "${BIN_DIR}/phelf"

install_targets() {
    install_img="$1"
    for inst_t in pfork pipipc psig pexec presrc ptable pstack phaout phelf; do
        if [ -f "${BIN_DIR}/${inst_t}" ]; then
            "${V7FS}" put "${install_img}" a "${BIN_DIR}/${inst_t}" "/bin/${inst_t}" 0755
        fi
    done
}

run_case() {
    case_name="$1"
    bin_name="$2"
    marker="$3"
    post_sleep="$4"
    img="${WORK_DIR}/${case_name}.img"
    log="${WORK_DIR}/${case_name}.serial.log"
    limit=$((8 + post_sleep))
    t=0

    cp "${IMAGE}" "${img}"
    install_targets "${img}"
    "${V7FS}" mknod "${img}" a /dev/sr0 020666 3 0
    cat > "${WORK_DIR}/${case_name}.profile" <<EOF
PATH=/usr/bin:/bin
export PATH
/etc/mount /dev/hd0e /usr >/dev/null 2>&1
exec /bin/${bin_name} < /dev/sr0 > /dev/sr0 2>&1
EOF
    "${V7FS}" put "${img}" a "${WORK_DIR}/${case_name}.profile" /.profile 0755

    qemu-system-i386 -M pc -m "${MEM}" -rtc base=utc \
        -drive file="${img}",format=raw,media=disk \
        -nic none -vga std -display none -serial "file:${log}" -monitor none \
        < /dev/null > "${WORK_DIR}/${case_name}.qemu.out" 2>&1 &
    qpid=$!
    while kill -0 "${qpid}" 2>/dev/null; do
        if grep -q "${marker}" "${log}" 2>/dev/null; then
            break
        fi
        if grep -q "PROCESS_TEST_FAIL" "${log}" 2>/dev/null; then
            sleep 1
            break
        fi
        if [ "${t}" -ge "${limit}" ]; then
            break
        fi
        sleep 1
        t=$((t + 1))
    done
    kill "${qpid}" 2>/dev/null || true
    wait "${qpid}" 2>/dev/null || true

    if grep -q "${marker}" "${log}"; then
        echo "PASS process-${case_name}"
        return 0
    fi
    echo "FAIL process-${case_name}" >&2
    tr -d '\000' < "${log}" | tail -30 >&2
    return 1
}

failed=0
if [ "$#" -eq 0 ]; then
    set -- fork_wait pipe_ipc signals exec resources table stack
fi

for c in "$@"; do
    case "${c}" in
        fork_wait)
            run_case fork_wait pfork REUNIX_PROC_FORK_WAIT_OK 4 || failed=1 ;;
        pipe_ipc)
            run_case pipe_ipc pipipc REUNIX_PROC_PIPE_IPC_OK 10 || failed=1 ;;
        signals)
            run_case signals psig REUNIX_PROC_SIGNALS_OK 15 || failed=1 ;;
        exec)
            run_case exec pexec REUNIX_PROC_EXEC_OK 15 || failed=1 ;;
        resources)
            run_case resources presrc REUNIX_PROC_RESOURCES_OK 25 || failed=1 ;;
        table)
            run_case table ptable REUNIX_PROC_TABLE_OK 30 || failed=1 ;;
        stack)
            run_case stack pstack REUNIX_PROC_STACK_OK 20 || failed=1 ;;
        *)
            echo "unknown case: ${c}" >&2
            exit 2 ;;
    esac
done

if [ "${failed}" -ne 0 ]; then
    exit 1
fi
exit 0
