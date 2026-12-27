#!/bin/sh
# ReUnix project code; not part of original AT&T / Bell Labs Unix.
# Clean-clone build and reproducibility comparison (issue #572).
#
# Clones the current committed HEAD into two fresh paths outside the working
# tree, builds the host tools, 32-bit plain C kernel, bootable IMG and ISO in
# each clone from pinned inputs, boots the image in QEMU, and compares the
# SHA-256 of every artifact between the two clones.
#
# Usage:
#   sh tools/verify-clean-clone-build.sh [--report-dir DIR] [--materials DIR]
#                                        [--no-host-tests] [--no-boot-test] [--keep] [--allow-dirty]
set -u

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
REPORT_DIR="${ROOT}/build-x86/reproducibility"
MATERIALS="${REUNIX_MATERIALS:-${ROOT}/reunix-materials}"
MATERIALS_SET=0
HOST_TESTS=1
BOOT_TEST=1
KEEP=0
ALLOW_DIRTY=0

while [ "$#" -gt 0 ]; do
    case "$1" in
        --report-dir)
            shift; [ "$#" -gt 0 ] || { echo "clean-clone: --report-dir needs a value" >&2; exit 2; }
            REPORT_DIR="$1" ;;
        --materials)
            shift; [ "$#" -gt 0 ] || { echo "clean-clone: --materials needs a value" >&2; exit 2; }
            MATERIALS="$1"; MATERIALS_SET=1 ;;
        --no-host-tests) HOST_TESTS=0 ;;
        --no-boot-test) BOOT_TEST=0 ;;
        --keep) KEEP=1 ;;
        --allow-dirty) ALLOW_DIRTY=1 ;;
        -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
        *) echo "clean-clone: unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

mkdir -p "${REPORT_DIR}"
REPORT_DIR="$(CDPATH= cd -- "${REPORT_DIR}" && pwd)"
LOG_DIR="${REPORT_DIR}/logs"
rm -rf "${LOG_DIR}"
mkdir -p "${LOG_DIR}"

SHA="$(git -C "${ROOT}" rev-parse HEAD 2>/dev/null || echo unknown)"
BRANCH="$(git -C "${ROOT}" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
if [ -n "$(git -C "${ROOT}" status --porcelain 2>/dev/null)" ] && [ "${ALLOW_DIRTY}" -eq 0 ]; then
    echo "FAIL clean-clone: working tree is dirty; commit changes first (or pass --allow-dirty)" >&2
    exit 1
fi

export LC_ALL=C
export TZ=UTC
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-1767225600}"

if [ "${MATERIALS_SET}" -eq 0 ] && [ ! -f "${MATERIALS}/extracted/v7x86-vm/v7x86-0.8a-vm/hd0.img" ]; then
    MATERIALS="${REPORT_DIR}/materials"
fi
if [ ! -f "${MATERIALS}/extracted/v7x86-vm/v7x86-0.8a-vm/hd0.img" ]; then
    echo "clean-clone: fetching pinned inputs into ${MATERIALS}" | tee "${LOG_DIR}/inputs.log"
    if ! sh "${ROOT}/tools/fetch-reunix-inputs.sh" --materials "${MATERIALS}" --scope image >> "${LOG_DIR}/inputs.log" 2>&1; then
        cat "${LOG_DIR}/inputs.log"
        echo "FAIL clean-clone: could not stage pinned inputs" >&2
        exit 1
    fi
fi
mkdir -p "${MATERIALS}"
MATERIALS="$(CDPATH= cd -- "${MATERIALS}" && pwd)"
export REUNIX_MATERIALS="${MATERIALS}"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/reunix-repro.XXXXXX")"
cleanup() {
    if [ "${KEEP}" -eq 1 ]; then
        echo "kept work dir: ${WORK}"
    else
        rm -rf "${WORK}"
    fi
}
trap cleanup EXIT INT TERM

FAILED=0
step_fail() {
    echo "FAIL clean-clone: $1" >&2
    FAILED=1
}

clone_at() {
    dest="$1"
    git clone --quiet --no-hardlinks "${ROOT}" "${dest}" >/dev/null 2>&1 || { step_fail "git clone into ${dest}"; return 1; }
    git -C "${dest}" checkout --quiet --detach "${SHA}" || { step_fail "checkout ${SHA} in ${dest}"; return 1; }
    [ -z "$(git -C "${dest}" status --porcelain)" ] || { step_fail "clone ${dest} is not clean"; return 1; }
}

hash_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        shasum -a 256 "$1" | awk '{print $1}'
    fi
}

build_clone() {
    tag="$1"; dir="$2"; do_host="$3"
    log="${LOG_DIR}/clean-${tag}.log"
    : > "${log}"
    (
        echo "== clean clone ${tag}: ${dir}"
        echo "commit=${SHA} env: LC_ALL=C TZ=UTC SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH} REUNIX_MATERIALS=${REUNIX_MATERIALS}"
        cd "${dir}" || exit 1
        echo "--- verify pinned inputs"
        sh tools/verify-inputs.sh --materials "${REUNIX_MATERIALS}" --scope image || exit 1
        echo "--- provenance and manifest checks"
        sh tools/verify-provenance.sh || exit 1
        sh tests/check-manifest.sh || exit 1
        if [ "${do_host}" -eq 1 ]; then
            echo "--- host configure/build/ctest"
            cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug || exit 1
            cmake --build build --parallel || exit 1
            ctest --test-dir build --output-on-failure || exit 1
        else
            echo "--- host tools for image build"
            cmake -S . -B build >/dev/null || exit 1
            cmake --build build --parallel >/dev/null || exit 1
        fi
        echo "--- 32-bit kernel build"
        sh tools/build-kernel.sh || exit 1
        echo "--- image build"
        sh tools/build-reunix-image.sh || exit 1
        echo "--- ISO build"
        sh tools/build-reunix-iso.sh || exit 1
    ) >> "${log}" 2>&1
    rc=$?
    if [ "${rc}" -ne 0 ]; then
        step_fail "build ${tag} failed (rc=${rc}); tail:"
        tail -30 "${log}" >&2
        return 1
    fi
    return 0
}

collect_hashes() {
    tag="$1"; dir="$2"; out="$3"
    : > "${out}"
    for rel in build-x86/unix build-x86/unix.elf; do
        if [ -f "${dir}/${rel}" ]; then
            printf '%s  %s\n' "$(hash_of "${dir}/${rel}")" "${rel}" >> "${out}"
        else
            printf 'MISSING  %s\n' "${rel}" >> "${out}"
            step_fail "missing artifact ${rel} in ${tag}"
        fi
    done
    img="$(find "${dir}/build-x86" -maxdepth 1 -name 'reunix-*-x86.img' | head -1)"
    iso="$(find "${dir}/build-x86" -maxdepth 1 -name 'reunix-*-x86.iso' | head -1)"
    if [ -n "${img}" ] && [ -f "${img}" ]; then
        printf '%s  %s\n' "$(hash_of "${img}")" "${img##*/}" >> "${out}"
        printf '%s\n' "${img}" > "${out}.img_path"
    else
        printf 'MISSING  reunix-image\n' >> "${out}"
        step_fail "missing image in ${tag}"
    fi
    if [ -n "${iso}" ] && [ -f "${iso}" ]; then
        printf '%s  %s\n' "$(hash_of "${iso}")" "${iso##*/}" >> "${out}"
    else
        printf 'MISSING  reunix-iso\n' >> "${out}"
        step_fail "missing ISO in ${tag} (install xorriso)"
    fi
}

A="${WORK}/clone-a"
B="${WORK}/clone-b"
clone_at "${A}" || exit 1
clone_at "${B}" || exit 1

if ! build_clone a "${A}" "${HOST_TESTS}"; then
    echo "FAIL clean-clone: first clean build failed" >&2
    exit 1
fi

collect_hashes a "${A}" "${REPORT_DIR}/hashes-a.txt"
IMAGE_A="$(find "${A}/build-x86" -maxdepth 1 -name 'reunix-*-x86.img' | head -1)"
IMAGE_SIZE_A=""
if [ -n "${IMAGE_A}" ] && [ -f "${IMAGE_A}" ]; then
    IMAGE_SIZE_A="$(wc -c < "${IMAGE_A}" | tr -d '[:space:]')"
fi

BOOT_RESULT="NOT_RUN"
if [ "${BOOT_TEST}" -eq 1 ]; then
    if command -v qemu-system-i386 >/dev/null 2>&1; then
        img_a="$(find "${A}/build-x86" -maxdepth 1 -name 'reunix-*-x86.img' | head -1)"
        REUNIX_MATERIALS="${REUNIX_MATERIALS}" sh "${A}/tools/test-boot.sh" --no-build --image "${img_a}" \
            --log "${LOG_DIR}/boot-clone-a.log" > "${LOG_DIR}/boot-clone-a.out" 2>&1
        boot_rc=$?
        if [ "${boot_rc}" -eq 0 ] && grep -q '^PASS test-boot' "${LOG_DIR}/boot-clone-a.out"; then
            BOOT_RESULT="PASS"
        else
            BOOT_RESULT="FAIL"
            step_fail "QEMU boot test of clean-clone image failed"
            tail -20 "${LOG_DIR}/boot-clone-a.out" >&2
        fi
        iso_a="$(find "${A}/build-x86" -maxdepth 1 -name 'reunix-*-x86.iso' | head -1)"
        if [ -n "${iso_a}" ] && command -v xorriso >/dev/null 2>&1; then
            iso_log="${LOG_DIR}/iso-boot-clone-a.log"
            iso_img="${WORK}/iso-extracted.img"
            img_in_iso="${img_a##*/}"
            rm -f "${iso_img}"
            if xorriso -osirrox on -indev "${iso_a}" -extract "/${img_in_iso}" "${iso_img}" \
                > "${iso_log}" 2>&1 && [ -f "${iso_img}" ] && \
                [ "$(hash_of "${iso_img}")" = "$(hash_of "${img_a}")" ]; then
                if REUNIX_MATERIALS="${REUNIX_MATERIALS}" sh "${A}/tools/test-boot.sh" --no-build \
                    --image "${iso_img}" --log "${LOG_DIR}/iso-extracted-boot.log" \
                    >> "${iso_log}" 2>&1 && grep -q '^PASS test-boot' "${iso_log}"; then
                    ISO_BOOT_RESULT="PASS_EXTRACTED_IMG"
                else
                    ISO_BOOT_RESULT="FAIL"
                    step_fail "QEMU boot test of image extracted from ISO failed"
                fi
            else
                ISO_BOOT_RESULT="FAIL"
                step_fail "ISO does not contain the verified bootable image"
            fi
        else
            ISO_BOOT_RESULT="FAIL"
            step_fail "missing ISO or xorriso; cannot verify ISO payload"
        fi
    else
        echo "SKIP clean-clone: QEMU not installed; boot test not run" | tee "${LOG_DIR}/boot-clone-a.log"
        BOOT_RESULT="SKIP"
    fi
else
    ISO_BOOT_RESULT="NOT_RUN"
fi

# Free the first clone's artifacts before building the second clone; hashes
# and boot logs are already recorded.
rm -rf "${A}/build-x86" "${A}/build"

if ! build_clone b "${B}" 0; then
    echo "FAIL clean-clone: second clean build failed" >&2
    exit 1
fi

collect_hashes b "${B}" "${REPORT_DIR}/hashes-b.txt"

REPRO_RESULT="PASS"
if ! diff -u "${REPORT_DIR}/hashes-a.txt" "${REPORT_DIR}/hashes-b.txt" > "${REPORT_DIR}/hash-diff.txt"; then
    REPRO_RESULT="FAIL"
    step_fail "clean builds are not bit-for-bit identical"
fi
[ -s "${REPORT_DIR}/hash-diff.txt" ] || rm -f "${REPORT_DIR}/hash-diff.txt"

CLANG_VERSION="$(clang --version 2>/dev/null | head -1 || echo unknown)"
LDLLD_VERSION="$(ld.lld --version 2>/dev/null | head -1 || echo unknown)"
CMAKE_VERSION="$(cmake --version 2>/dev/null | head -1 || echo unknown)"
QEMU_VERSION="$(qemu-system-i386 --version 2>/dev/null | head -1 || echo 'not installed')"
XORRISO_VERSION="$(xorriso --version 2>&1 | head -1 || echo 'not installed')"
ARCH="$(uname -sm)"

{
    echo "commit sha:        ${SHA}"
    echo "branch:            ${BRANCH}"
    echo "host:              ${ARCH}"
    echo "toolchain:         ${CLANG_VERSION}; ${LDLLD_VERSION}; ${CMAKE_VERSION}"
    echo "qemu:              ${QEMU_VERSION}"
    echo "xorriso:           ${XORRISO_VERSION}"
    echo "environment:       LC_ALL=C TZ=UTC SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH}"
    echo "materials:         ${MATERIALS}"
    echo "clean builds:      clone-a=${A} clone-b=${B}"
    echo "reproducibility:   ${REPRO_RESULT}"
    echo "qemu boot (IMG):   ${BOOT_RESULT}"
    echo "ISO payload boot:  ${ISO_BOOT_RESULT} (ISO-9660 archive carrier; direct CD boot is UNSUPPORTED: IA-32 kernel root is ATA hd0)"
    echo "command:           sh tools/verify-clean-clone-build.sh"
} > "${REPORT_DIR}/header.txt"

{
    echo "# ReUnix clean-clone reproducibility report"
    echo
    echo '```text'
    cat "${REPORT_DIR}/header.txt"
    echo '```'
    echo
    echo "## Artifact hashes (clean clone A)"
    echo
    echo '```text'
    cat "${REPORT_DIR}/hashes-a.txt"
    echo '```'
    echo
    echo "## Clean clone B comparison"
    echo
    echo '```text'
    cat "${REPORT_DIR}/hashes-b.txt"
    echo '```'
    echo
    if [ -f "${REPORT_DIR}/hash-diff.txt" ]; then
        echo "## Differences"
        echo
        echo '```text'
        cat "${REPORT_DIR}/hash-diff.txt"
        echo '```'
        echo
    fi
    echo "Result: **${REPRO_RESULT}**"
    if [ -n "${IMAGE_SIZE_A}" ]; then
        echo
        echo "Image size: ${IMAGE_SIZE_A} bytes"
    fi
    echo
    echo "Logs: \`logs/\`"
} > "${REPORT_DIR}/report.md"

echo "== clean-clone reproducibility =="
cat "${REPORT_DIR}/header.txt"
cat "${REPORT_DIR}/hashes-a.txt"
if [ "${FAILED}" -ne 0 ]; then
    echo "CLEAN_CLONE_BUILD: FAIL (see ${REPORT_DIR}/report.md)"
    exit 1
fi
echo "CLEAN_CLONE_BUILD: PASS"
exit 0
