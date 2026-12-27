#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Full verification pipeline for ReUnix.
#
# Runs, in order:
#   1. clean build (cmake configure + build)
#   2. host tier: CTest suite, make test, provenance, manifest check
#   3. host coverage measurement (tests/coverage.sh, LLVM source-based)
#   4. kernel build (tools/build-kernel.sh)
#   5. bootable image build (tools/build-reunix-image.sh)
#   6. boot test + every QEMU suite in tests/suites.manifest
#   7. System V track checks
#
# Writes logs and reports to tests/reports/verify-<sha>/ with a report header
# (commit sha, branch, toolchain, arch, QEMU version, config, exit code,
# artifact sha256), a per-suite result table and a per-facet summary.
#
# Usage: sh tools/verify-all.sh [--no-clean] [--build-dir DIR] [--report-dir DIR]
#                               [--manifest FILE] [--no-sysv]
# Exit status: 0 when no suite FAILed, non-zero when any suite FAILed.

set -u

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
BUILD_DIR="${ROOT}/build"
CLEAN=1
RUN_SYSV=1
MANIFEST="${ROOT}/tests/suites.manifest"
REPORT_DIR=""

while [ "$#" -gt 0 ]; do
    case "$1" in
        --no-clean) CLEAN=0 ;;
        --build-dir)
            shift; [ "$#" -gt 0 ] || { echo "verify-all: --build-dir needs a value" >&2; exit 2; }
            BUILD_DIR="$1" ;;
        --report-dir)
            shift; [ "$#" -gt 0 ] || { echo "verify-all: --report-dir needs a value" >&2; exit 2; }
            REPORT_DIR="$1" ;;
        --manifest)
            shift; [ "$#" -gt 0 ] || { echo "verify-all: --manifest needs a value" >&2; exit 2; }
            MANIFEST="$1" ;;
        --no-sysv) RUN_SYSV=0 ;;
        -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
        *) echo "verify-all: unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done

SHA="$(git -C "${ROOT}" rev-parse HEAD 2>/dev/null || echo unknown)"
BRANCH="$(git -C "${ROOT}" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
VERSION_LINE="$(sed -n '1p' "${ROOT}/VERSION" | tr -d '[:space:]')"
VERSION_NUM="$(printf '%s' "${VERSION_LINE}" | sed 's/-[^-]*$//')"
ARTIFACT_ID="${VERSION_NUM}"
case "${VERSION_LINE}" in
    *-v[0-9]*) ARTIFACT_ID="${VERSION_LINE##*-}-${VERSION_NUM}" ;;
esac
IMAGE="${ROOT}/build-x86/reunix-${ARTIFACT_ID}-x86.img"

if [ -z "${REUNIX_MATERIALS:-}" ]; then
    if [ -d "${ROOT}/reunix-materials" ]; then
        REUNIX_MATERIALS="${ROOT}/reunix-materials"
    fi
fi
export REUNIX_MATERIALS="${REUNIX_MATERIALS:-}"
if [ ! -f "${REUNIX_MATERIALS:-/nonexistent}/extracted/v7x86-vm/v7x86-0.8a-vm/hd0.img" ]; then
    echo "verify-all: missing pinned image inputs under '${REUNIX_MATERIALS:-${ROOT}/reunix-materials}'" >&2
    echo "verify-all: run: sh tools/fetch-reunix-inputs.sh --materials \"${REUNIX_MATERIALS:-${ROOT}/reunix-materials}\"" >&2
fi

[ -n "${REPORT_DIR}" ] || REPORT_DIR="${ROOT}/tests/reports/verify-${SHA}"
LOG_DIR="${REPORT_DIR}/logs"
RESULTS_TSV="${REPORT_DIR}/results.tsv"
mkdir -p "${LOG_DIR}"
: > "${RESULTS_TSV}"

START_UTC="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
START_EPOCH="$(date +%s)"

QEMU_VERSION="$(qemu-system-i386 --version 2>/dev/null | head -1 || echo 'not installed')"
CC_BIN="${CC:-}"
if [ -z "${CC_BIN}" ]; then
    if command -v clang >/dev/null 2>&1; then CC_BIN=clang; else CC_BIN=cc; fi
fi
CC_VERSION="$(${CC_BIN} --version 2>/dev/null | head -1 || echo 'unknown')"
CMAKE_VERSION="$(cmake --version 2>/dev/null | head -1 || echo 'unknown')"
LD_LLD_VERSION="$(ld.lld --version 2>/dev/null | head -1 || echo 'unknown')"
ARCH="$(uname -sm) host / i386 guest"
QEMU_CONFIG="-M pc -m 1024 -rtc base=utc -display none -serial stdio -monitor none (per tests/*/run-qemu-*.sh; memory matrix varies -m)"

echo "== ReUnix verify-all =="
echo "commit=${SHA} branch=${BRANCH} report=${REPORT_DIR}"

phase() {
    label="$1"
    shift
    echo
    echo "---- ${label} ----"
    "$@"
}

if [ "${CLEAN}" -eq 1 ]; then
    echo "[clean] removing build, build-cov, build-make, build-x86"
    rm -rf "${BUILD_DIR}" "${ROOT}/build-cov" "${ROOT}/build-make" "${ROOT}/build-x86"
fi

RUNNER_RC=0
run_phase() {
    phase_name="$1"
    shift
    sh "${ROOT}/tests/run-tests.sh" "$@" \
        --build-dir "${BUILD_DIR}" --manifest "${MANIFEST}" \
        --report-dir "${LOG_DIR}" --results "${RESULTS_TSV}"
    rc=$?
    [ "${rc}" -ne 0 ] && RUNNER_RC=1
    return 0
}

run_phase "host" host
run_phase "coverage" host-coverage
run_phase "build" meta
run_phase "qemu" qemu
if [ "${RUN_SYSV}" -eq 1 ]; then
    run_phase "sysv" sysv
fi

END_EPOCH="$(date +%s)"
END_UTC="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
ELAPSED=$((END_EPOCH - START_EPOCH))

ARTIFACT_SHA="n/a"
ARTIFACT_SIZE="n/a"
if [ -f "${IMAGE}" ]; then
    ARTIFACT_SHA="$(shasum -a 256 "${IMAGE}" 2>/dev/null | awk '{print $1}')"
    [ -n "${ARTIFACT_SHA}" ] || ARTIFACT_SHA="$(sha256sum "${IMAGE}" 2>/dev/null | awk '{print $1}')"
    ARTIFACT_SIZE="$(wc -c < "${IMAGE}" | tr -d '[:space:]')"
fi

PASS_TOTAL="$(awk -F'\t' '$1=="PASS"{n++} END{print n+0}' "${RESULTS_TSV}")"
FAIL_TOTAL="$(awk -F'\t' '$1=="FAIL"{n++} END{print n+0}' "${RESULTS_TSV}")"
SKIP_TOTAL="$(awk -F'\t' '$1=="SKIP"{n++} END{print n+0}' "${RESULTS_TSV}")"
UNSUP_TOTAL="$(awk -F'\t' '$1=="UNSUPPORTED"{n++} END{print n+0}' "${RESULTS_TSV}")"
BLOCKED_TOTAL="$(awk -F'\t' '$1=="BLOCKED"{n++} END{print n+0}' "${RESULTS_TSV}")"
NOTRUN_TOTAL="$(awk -F'\t' '$1=="NOT_RUN"{n++} END{print n+0}' "${RESULTS_TSV}")"
if [ "${FAIL_TOTAL}" -gt 0 ] || [ "${RUNNER_RC}" -ne 0 ]; then
    FINAL_RC=1
else
    FINAL_RC=0
fi

{
    echo "commit sha:      ${SHA}"
    echo "branch:          ${BRANCH}"
    echo "toolchain:       ${CC_VERSION}; ${CMAKE_VERSION}; ${LD_LLD_VERSION}"
    echo "target arch:     ${ARCH}"
    echo "qemu version:    ${QEMU_VERSION}"
    echo "qemu config:     ${QEMU_CONFIG}"
    echo "config:          clean=${CLEAN} sysv=${RUN_SYSV} manifest=${MANIFEST#"${ROOT}"/} build_dir=${BUILD_DIR#"${ROOT}"/}"
    echo "test command:    sh tools/verify-all.sh"
    echo "started:         ${START_UTC}"
    echo "finished:        ${END_UTC} (${ELAPSED}s)"
    echo "exit code:       ${FINAL_RC}"
    echo "output:          ${REPORT_DIR}"
    echo "artifact sha256: ${ARTIFACT_SHA} (${ARTIFACT_SIZE} bytes; ${IMAGE#"${ROOT}"/})"
    echo "totals:          PASS=${PASS_TOTAL} FAIL=${FAIL_TOTAL} SKIP=${SKIP_TOTAL} UNSUPPORTED=${UNSUP_TOTAL} BLOCKED=${BLOCKED_TOTAL} NOT_RUN=${NOTRUN_TOTAL}"
} > "${REPORT_DIR}/header.txt"

{
    echo "# ReUnix verification report"
    echo
    echo '```text'
    cat "${REPORT_DIR}/header.txt"
    echo '```'
    echo
    echo "## Facet summary"
    echo
    echo "| Facet | PASS | FAIL | SKIP | UNSUPPORTED | BLOCKED | NOT_RUN |"
    echo "| --- | --- | --- | --- | --- | --- | --- |"
    awk -F'\t' '
        {
            facet = $3
            count[facet, $1]++
            if (!(facet in seen)) { seen[facet] = 1; order[++n] = facet }
        }
        END {
            for (i = 1; i <= n; i++) {
                f = order[i]
                printf "| %s | %d | %d | %d | %d | %d | %d |\n", f, count[f,"PASS"]+0, count[f,"FAIL"]+0, count[f,"SKIP"]+0, count[f,"UNSUPPORTED"]+0, count[f,"BLOCKED"]+0, count[f,"NOT_RUN"]+0
            }
            printf "| **TOTAL** | %d | %d | %d | %d | %d | %d |\n", pt, ft, st, ut, bt, nt
        }
        BEGIN { pt = ft = st = ut = bt = nt = 0 }
        $1 == "PASS" { pt++ } $1 == "FAIL" { ft++ } $1 == "SKIP" { st++ }
        $1 == "UNSUPPORTED" { ut++ } $1 == "BLOCKED" { bt++ } $1 == "NOT_RUN" { nt++ }
    ' "${RESULTS_TSV}"
    echo
    echo "## Suite results"
    echo
    echo "| Suite | Facet | Tier | Status | Seconds | Detail |"
    echo "| --- | --- | --- | --- | --- | --- |"
    awk -F'\t' '{ printf "| %s | %s | %s | **%s** | %s | %s |\n", $2, $3, $4, $1, $5, $6 }' "${RESULTS_TSV}"
    echo
    echo "Exit code: **${FINAL_RC}** (elapsed ${ELAPSED}s)."
    echo
    COV_TXT="${ROOT}/tests/reports/coverage-${SHA}.txt"
    if [ -f "${COV_TXT}" ]; then
        echo "Coverage report: [tests/reports/coverage-${SHA}.txt](../coverage-${SHA}.txt)"
        grep -A1 '^== product-code headline' "${COV_TXT}" | tail -1
        grep -A1 '^== all instrumented host code' "${COV_TXT}" | tail -1
        grep -m1 '^functions tracked' "${COV_TXT}"
        echo
    fi
    echo "Logs: ${REPORT_DIR}/logs/"
} > "${REPORT_DIR}/summary.md"

cp "${RESULTS_TSV}" "${REPORT_DIR}/results.tsv.tmp" 2>/dev/null || true
rm -f "${REPORT_DIR}/results.tsv.tmp"

echo
echo "== verify-all summary =="
echo "PASS=${PASS_TOTAL} FAIL=${FAIL_TOTAL} SKIP=${SKIP_TOTAL} UNSUPPORTED=${UNSUP_TOTAL} BLOCKED=${BLOCKED_TOTAL} NOT_RUN=${NOTRUN_TOTAL}"
awk -F'\t' '{
    if ($1 == "FAIL") printf "FAIL    %-24s %s\n", $2, $6
    else if ($1 == "BLOCKED") printf "BLOCKED %-24s %s\n", $2, $6
}' "${RESULTS_TSV}"
echo "report:  ${REPORT_DIR}/summary.md"
echo "header:  ${REPORT_DIR}/header.txt"
echo "logs:    ${LOG_DIR}/"
echo "exit:    ${FINAL_RC}"
exit "${FINAL_RC}"
