#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Manifest-driven test runner for the ReUnix verification pipeline.
#
# Usage: sh tests/run-tests.sh [selector ...] [options]
#
# Selectors (default: host):
#   host       host tier (CMake build, CTest, make test, provenance)
#   qemu       QEMU tier (boot and every in-guest suite)
#   meta       build phase entries (kernel build, image build)
#   sysv       System V track checks
#   coverage   LLVM source-based coverage measurement (tests/coverage.sh)
#   all        host + meta + qemu + sysv
#   <facet>    any facet name from tests/suites.manifest
#   <id>       a single suite id from tests/suites.manifest
#
# Options:
#   --build-dir DIR    CMake build directory (default: <root>/build)
#   --no-build         skip the host-build entry
#   --manifest FILE    alternate manifest (default: tests/suites.manifest)
#   --report-dir DIR   write per-suite logs to DIR (<id>.log)
#   --results FILE     append TSV results: status id facet tier seconds detail
#   --timeout-scale N  multiply manifest timeouts by N (default: 1)
#   --list             print the selected manifest entries and exit
#   -h, --help         show this help
#
# Status vocabulary: PASS FAIL SKIP UNSUPPORTED BLOCKED NOT_RUN
# Exit status: 0 when no suite FAILed, non-zero when any suite FAILed.

set -u

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
BUILD_DIR="${ROOT}/build"
MANIFEST="${ROOT}/tests/suites.manifest"
DO_BUILD=1
REPORT_DIR=""
RESULTS_FILE=""
TIMEOUT_SCALE=1
LIST_ONLY=0
SELECTORS=""

while [ "$#" -gt 0 ]; do
    case "$1" in
        --build-dir)
            shift; [ "$#" -gt 0 ] || { echo "run-tests: --build-dir needs a value" >&2; exit 2; }
            BUILD_DIR="$1" ;;
        --no-build) DO_BUILD=0 ;;
        --manifest)
            shift; [ "$#" -gt 0 ] || { echo "run-tests: --manifest needs a value" >&2; exit 2; }
            MANIFEST="$1" ;;
        --report-dir)
            shift; [ "$#" -gt 0 ] || { echo "run-tests: --report-dir needs a value" >&2; exit 2; }
            REPORT_DIR="$1" ;;
        --results)
            shift; [ "$#" -gt 0 ] || { echo "run-tests: --results needs a value" >&2; exit 2; }
            RESULTS_FILE="$1" ;;
        --timeout-scale)
            shift; [ "$#" -gt 0 ] || { echo "run-tests: --timeout-scale needs a value" >&2; exit 2; }
            TIMEOUT_SCALE="$1" ;;
        --list) LIST_ONLY=1 ;;
        -h|--help) sed -n '2,33p' "$0"; exit 0 ;;
        -*) echo "run-tests: unknown argument: $1" >&2; exit 2 ;;
        *) SELECTORS="${SELECTORS} $1" ;;
    esac
    shift
done

[ -n "${SELECTORS}" ] || SELECTORS=" host"
[ -r "${MANIFEST}" ] || { echo "run-tests: cannot read manifest: ${MANIFEST}" >&2; exit 2; }

VERSION_NUM="$(sed -n '1s/-[^-]*$//p' "${ROOT}/VERSION" | tr -d '[:space:]')"
IMAGE="${ROOT}/build-x86/reunix-${VERSION_NUM}-x86.img"
if [ -z "${REUNIX_MATERIALS:-}" ] && [ -d "${ROOT}/reunix-materials" ]; then
    REUNIX_MATERIALS="${ROOT}/reunix-materials"
fi
export REUNIX_MATERIALS="${REUNIX_MATERIALS:-}"
TIMEOUT_BIN=""
if command -v timeout >/dev/null 2>&1; then
    TIMEOUT_BIN="timeout"
elif command -v gtimeout >/dev/null 2>&1; then
    TIMEOUT_BIN="gtimeout"
fi

TMP_LOG_DIR=""
if [ -z "${REPORT_DIR}" ]; then
    TMP_LOG_DIR="$(mktemp -d)"
    REPORT_DIR="${TMP_LOG_DIR}/logs"
fi
mkdir -p "${REPORT_DIR}"
if [ -n "${RESULTS_FILE}" ]; then
    mkdir -p "$(dirname "${RESULTS_FILE}")"
fi
trap '[ -n "${TMP_LOG_DIR}" ] && rm -rf "${TMP_LOG_DIR}"' EXIT

PASS_COUNT=0
FAIL_COUNT=0
SKIP_COUNT=0
UNSUPPORTED_COUNT=0
BLOCKED_COUNT=0
NOT_RUN_COUNT=0

record() {
    status="$1"; id="$2"; facet="$3"; tier="$4"; secs="$5"; detail="$6"
    printf '%-11s %-34s %-10s %4ss  %s\n' "${status}" "${id}" "${facet}" "${secs}" "${detail}"
    case "${status}" in
        PASS) PASS_COUNT=$((PASS_COUNT + 1)) ;;
        FAIL) FAIL_COUNT=$((FAIL_COUNT + 1)) ;;
        SKIP) SKIP_COUNT=$((SKIP_COUNT + 1)) ;;
        UNSUPPORTED) UNSUPPORTED_COUNT=$((UNSUPPORTED_COUNT + 1)) ;;
        BLOCKED) BLOCKED_COUNT=$((BLOCKED_COUNT + 1)) ;;
        NOT_RUN) NOT_RUN_COUNT=$((NOT_RUN_COUNT + 1)) ;;
    esac
    if [ -n "${RESULTS_FILE}" ]; then
        printf '%s\t%s\t%s\t%s\t%s\t%s\n' "${status}" "${id}" "${facet}" "${tier}" "${secs}" "${detail}" >> "${RESULTS_FILE}"
    fi
}

selected() {
    id="$1"; facet="$2"; tier="$3"
    for sel in ${SELECTORS}; do
        case "${sel}" in
            all)
                case "${tier}" in coverage) ;; *) return 0 ;; esac ;;
            host|qemu|meta|sysv|coverage)
                [ "${tier}" = "${sel}" ] && return 0 ;;
            *)
                if [ "${id}" = "${sel}" ] || [ "${facet}" = "${sel}" ]; then return 0; fi ;;
        esac
    done
    return 1
}

expand_placeholders() {
    printf '%s' "$1" | sed \
        -e "s|@ROOT@|${ROOT}|g" \
        -e "s|@BUILD_DIR@|${BUILD_DIR}|g" \
        -e "s|@IMAGE@|${IMAGE}|g" \
        -e "s|@VERSION@|${VERSION_NUM}|g"
}

missing_requires() {
    reqs="$1"; missing=""
    OLD_IFS="${IFS}"
    IFS=';'
    for req in ${reqs}; do
        IFS="${OLD_IFS}"
        case "${req}" in
            "") ;;
            qemu) command -v qemu-system-i386 >/dev/null 2>&1 || missing="${missing} ${req}" ;;
            image) [ -f "${IMAGE}" ] || missing="${missing} ${req}" ;;
            host-tools) [ -x "${ROOT}/build/v7fs_tool" ] && [ -x "${ROOT}/build/elf2aout" ] || missing="${missing} ${req}" ;;
            materials)
                mat="${REUNIX_MATERIALS:-${ROOT}/reunix-materials}"
                [ -f "${mat}/extracted/v7x86-vm/v7x86-0.8a-vm/hd0.img" ] || missing="${missing} ${req}" ;;
            clang) command -v clang >/dev/null 2>&1 || missing="${missing} ${req}" ;;
            ld.lld)
                command -v ld.lld >/dev/null 2>&1 || [ -x /opt/homebrew/opt/llvm/bin/ld.lld ] || missing="${missing} ${req}" ;;
            od) command -v od >/dev/null 2>&1 || missing="${missing} ${req}" ;;
            readelf) command -v readelf >/dev/null 2>&1 || command -v greadelf >/dev/null 2>&1 || command -v llvm-readelf >/dev/null 2>&1 || [ -x /opt/homebrew/opt/llvm/bin/llvm-readelf ] || missing="${missing} ${req}" ;;
            bash) command -v bash >/dev/null 2>&1 || missing="${missing} ${req}" ;;
            timeout) [ -n "${TIMEOUT_BIN}" ] || missing="${missing} ${req}" ;;
            sysv-svr4-disk)
                workdir="${REUNIX_SYSV_WORKDIR:-$HOME/.capy/work/sysv}"
                [ -f "${workdir}/vm/svr4.qcow2" ] || missing="${missing} ${req}" ;;
            sysv-unixware-disk)
                workdir="${REUNIX_SYSV_WORKDIR:-$HOME/.capy/work/sysv}"
                [ -f "${workdir}/unixware10/unixware10x86-lemu/unixware10.qcow2" ] || missing="${missing} ${req}" ;;
            sysv-kde-disk)
                kde_image="${REUNIX_SYSV_E2E_KDE_IMAGE:-${REUNIX_KDE_IMAGE:-${REUNIX_SYSV_WORKDIR:-$HOME/.capy/work/sysv}/kde112/unixware10.qcow2}}"
                [ -f "${kde_image}" ] || missing="${missing} ${req}" ;;
            *) echo "run-tests: unknown prerequisite '${req}' in manifest" >&2 ;;
        esac
        IFS=';'
    done
    IFS="${OLD_IFS}"
    printf '%s' "${missing}"
}

while IFS='|' read -r id facet tier tmo cmd markers reqs <&3; do
    case "${id}" in ''|\#*) continue ;; esac
    # Trim CR from CRLF manifests.
    facet="$(printf '%s' "${facet}" | tr -d '\r')"
    tier="$(printf '%s' "${tier}" | tr -d '\r')"
    tmo="$(printf '%s' "${tmo}" | tr -d ' \r')"
    cmd="$(printf '%s' "${cmd}" | tr -d '\r')"
    markers="$(printf '%s' "${markers}" | tr -d '\r')"
    reqs="$(printf '%s' "${reqs}" | tr -d '\r')"

    selected "${id}" "${facet}" "${tier}" || continue
    if [ "${DO_BUILD}" -eq 0 ] && [ "${id}" = "host-build" ]; then
        continue
    fi
    cmd_expanded="$(expand_placeholders "${cmd}")"
    if [ "${LIST_ONLY}" -eq 1 ]; then
        printf '%-24s facet=%-10s tier=%-8s timeout=%-4s %s\n' "${id}" "${facet}" "${tier}" "${tmo}" "${cmd_expanded}"
        continue
    fi

    missing="$(missing_requires "${reqs}")"
    if [ -n "${missing}" ]; then
        record BLOCKED "${id}" "${facet}" "${tier}" 0 "missing prerequisite:${missing}"
        continue
    fi

    duration="${tmo}"
    if [ "${TIMEOUT_SCALE}" -gt 1 ]; then
        duration=$((tmo * TIMEOUT_SCALE))
    fi
    log="${REPORT_DIR}/${id}.log"
    : > "${log}"
    start="$(date +%s)"
    if [ -n "${TIMEOUT_BIN}" ]; then
        ( cd "${ROOT}" && ${TIMEOUT_BIN} "${duration}" /bin/sh -c "${cmd_expanded}" ) 3<&- < /dev/null >"${log}" 2>&1
    else
        ( cd "${ROOT}" && /bin/sh -c "${cmd_expanded}" ) 3<&- < /dev/null >"${log}" 2>&1
    fi
    rc=$?
    end="$(date +%s)"
    secs=$((end - start))

    if [ "${rc}" -eq 124 ]; then
        record FAIL "${id}" "${facet}" "${tier}" "${secs}" "timeout after ${duration}s (log: ${log})"
        continue
    fi
    if [ "${rc}" -eq 2 ]; then
        detail="$(grep -m1 -v '^[[:space:]]*$' "${log}" 2>/dev/null | tr '\n' ' ')"
        record BLOCKED "${id}" "${facet}" "${tier}" "${secs}" "${detail:-exit 2}"
        continue
    fi
    if [ "${rc}" -ne 0 ]; then
        detail="$(tail -1 "${log}" 2>/dev/null | tr '\n' ' ')"
        record FAIL "${id}" "${facet}" "${tier}" "${secs}" "exit ${rc}; ${detail}"
        continue
    fi
    if grep -q '^SKIP' "${log}" 2>/dev/null; then
        detail="$(grep -m1 '^SKIP' "${log}" | tr '\n' ' ')"
        record SKIP "${id}" "${facet}" "${tier}" "${secs}" "${detail}"
        continue
    fi
    if grep -q '^UNSUPPORTED' "${log}" 2>/dev/null; then
        detail="$(grep -m1 '^UNSUPPORTED' "${log}" | tr '\n' ' ')"
        record UNSUPPORTED "${id}" "${facet}" "${tier}" "${secs}" "${detail}"
        continue
    fi
    missing_markers=""
    OLD_IFS="${IFS}"
    IFS=';'
    for m in ${markers}; do
        IFS="${OLD_IFS}"
        [ -n "${m}" ] || continue
        grep -Fq -- "${m}" "${log}" || missing_markers="${missing_markers} '${m}'"
        IFS=';'
    done
    IFS="${OLD_IFS}"
    if [ -n "${missing_markers}" ]; then
        record FAIL "${id}" "${facet}" "${tier}" "${secs}" "missing marker:${missing_markers}"
    else
        record PASS "${id}" "${facet}" "${tier}" "${secs}" "ok"
    fi
done 3< "${MANIFEST}"

if [ "${LIST_ONLY}" -eq 1 ]; then
    exit 0
fi

echo "== summary =="
printf 'PASS=%d FAIL=%d SKIP=%d UNSUPPORTED=%d BLOCKED=%d NOT_RUN=%d\n' \
    "${PASS_COUNT}" "${FAIL_COUNT}" "${SKIP_COUNT}" "${UNSUPPORTED_COUNT}" \
    "${BLOCKED_COUNT}" "${NOT_RUN_COUNT}"

[ "${FAIL_COUNT}" -eq 0 ]
