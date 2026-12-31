#!/bin/sh
# ReUnix project code; not part of original AT&T / Bell Labs Unix.
# CI suite gate: run selected manifests suites, write a report, and fail
# closed unless every selected suite is PASS.  BLOCKED, SKIP, UNSUPPORTED and
# NOT_RUN are never treated as success.
#
# Usage:
#   sh tools/verify-ci-suites.sh --report-dir DIR [--no-build] [--timeout-scale N]
#                                [--environment-blocked ID[,ID...]] SELECTOR...
#
# --environment-blocked names optional suites that require out-of-tree media or
# build products unavailable on a hosted runner.  They are reported with an
# explicit ENVIRONMENT_BLOCKED status and are never counted as PASS; every
# other suite must be PASS for the gate to succeed.  Suites registered in
# tests/environment-blocked.txt are always environment-blocked with their
# recorded reason.
#
# Writes DIR/results.tsv, DIR/logs/<suite>.log, DIR/summary.md and DIR/header.txt.
set -u

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
REPORT_DIR=""
NO_BUILD=0
TIMEOUT_SCALE=1
SELECTORS=""
ENV_BLOCKED=","
ENV_ALLOWLIST="${ROOT}/tests/environment-blocked.txt"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --report-dir)
            shift; [ "$#" -gt 0 ] || { echo "verify-ci-suites: --report-dir needs a value" >&2; exit 2; }
            REPORT_DIR="$1" ;;
        --no-build) NO_BUILD=1 ;;
        --timeout-scale)
            shift; [ "$#" -gt 0 ] || { echo "verify-ci-suites: --timeout-scale needs a value" >&2; exit 2; }
            TIMEOUT_SCALE="$1" ;;
        --environment-blocked)
            shift; [ "$#" -gt 0 ] || { echo "verify-ci-suites: --environment-blocked needs a value" >&2; exit 2; }
            ENV_BLOCKED="${ENV_BLOCKED}$1," ;;
        -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
        -*) echo "verify-ci-suites: unknown option: $1" >&2; exit 2 ;;
        *) SELECTORS="${SELECTORS} $1" ;;
    esac
    shift
done

[ -n "${REPORT_DIR}" ] || { echo "verify-ci-suites: --report-dir is required" >&2; exit 2; }
[ -n "${SELECTORS}" ] || { echo "verify-ci-suites: at least one selector is required" >&2; exit 2; }

if [ -r "${ENV_ALLOWLIST}" ]; then
    while IFS='|' read -r blocked_id blocked_reason; do
        case "${blocked_id}" in
            ''|\#*) continue ;;
        esac
        ENV_BLOCKED="${ENV_BLOCKED}${blocked_id},"
    done < "${ENV_ALLOWLIST}"
fi

mkdir -p "${REPORT_DIR}/logs"
RESULTS="${REPORT_DIR}/results.tsv"
: > "${RESULTS}"

SHA="$(git -C "${ROOT}" rev-parse HEAD 2>/dev/null || echo unknown)"
START_UTC="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
START_EPOCH="$(date +%s)"

EXPECTED_FILE="${REPORT_DIR}/expected.txt"
sh "${ROOT}/tests/run-tests.sh" --list ${SELECTORS} | awk '{print $1}' > "${EXPECTED_FILE}"

RUN_ARGS="--report-dir ${REPORT_DIR}/logs --results ${RESULTS} --timeout-scale ${TIMEOUT_SCALE}"
if [ "${NO_BUILD}" -eq 1 ]; then
    RUN_ARGS="${RUN_ARGS} --no-build"
fi
# shellcheck disable=SC2086
sh "${ROOT}/tests/run-tests.sh" ${SELECTORS} ${RUN_ARGS}
RUNNER_RC=$?

END_EPOCH="$(date +%s)"
END_UTC="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
ELAPSED=$((END_EPOCH - START_EPOCH))

PASS_N="$(awk -F'\t' '$1=="PASS"{n++} END{print n+0}' "${RESULTS}")"
FAIL_N="$(awk -F'\t' '$1=="FAIL"{n++} END{print n+0}' "${RESULTS}")"
SKIP_N="$(awk -F'\t' '$1=="SKIP"{n++} END{print n+0}' "${RESULTS}")"
UNSUP_N="$(awk -F'\t' '$1=="UNSUPPORTED"{n++} END{print n+0}' "${RESULTS}")"
BLOCK_N="$(awk -F'\t' '$1=="BLOCKED"{n++} END{print n+0}' "${RESULTS}")"
NOTRUN_N="$(awk -F'\t' '$1=="NOT_RUN"{n++} END{print n+0}' "${RESULTS}")"

MISSING_LIST=""
while IFS= read -r id; do
    [ -n "${id}" ] || continue
    if ! awk -F'\t' -v id="${id}" '$2 == id { found = 1 } END { exit found ? 0 : 1 }' "${RESULTS}"; then
        MISSING_LIST="${MISSING_LIST} ${id}"
    fi
done < "${EXPECTED_FILE}"
if [ -n "${MISSING_LIST}" ]; then
    for id in ${MISSING_LIST}; do
        printf 'NOT_RUN\t%s\t-\t-\t0\tno result recorded\n' "${id}" >> "${RESULTS}"
    done
    NOTRUN_N=$((NOTRUN_N + $(printf '%s\n' ${MISSING_LIST} | wc -l | tr -d ' ')))
fi

# Optional environment-blocked suites are reported explicitly; they are not
# PASS.  Any other non-PASS result fails the gate.
ENV_BLOCKED_N=0
REMAINING_BLOCKED=0
REMAINING_SKIP=0
REMAINING_UNSUP=0
while IFS='	' read -r st id facet tier secs detail; do
    case "${st}" in
        BLOCKED|SKIP|UNSUPPORTED)
            case "${ENV_BLOCKED}" in
                *",${id},"*)
                    ENV_BLOCKED_N=$((ENV_BLOCKED_N + 1))
                    continue ;;
            esac
            case "${st}" in
                BLOCKED) REMAINING_BLOCKED=$((REMAINING_BLOCKED + 1)) ;;
                SKIP) REMAINING_SKIP=$((REMAINING_SKIP + 1)) ;;
                UNSUPPORTED) REMAINING_UNSUP=$((REMAINING_UNSUP + 1)) ;;
            esac ;;
    esac
done < "${RESULTS}"

FINAL_RC=0
if [ "${RUNNER_RC}" -ne 0 ] || [ "${FAIL_N}" -gt 0 ] || [ "${REMAINING_SKIP}" -gt 0 ] || \
   [ "${REMAINING_UNSUP}" -gt 0 ] || [ "${REMAINING_BLOCKED}" -gt 0 ] || \
   [ "${NOTRUN_N}" -gt 0 ] || { [ "${PASS_N}" -eq 0 ] && [ "${ENV_BLOCKED_N}" -eq 0 ]; }; then
    FINAL_RC=1
fi

{
    echo "commit sha:      ${SHA}"
    echo "selectors:       ${SELECTORS# }"
    echo "started:         ${START_UTC}"
    echo "finished:        ${END_UTC} (${ELAPSED}s)"
    echo "totals:          PASS=${PASS_N} FAIL=${FAIL_N} SKIP=${SKIP_N} UNSUPPORTED=${UNSUP_N} BLOCKED=${BLOCK_N} NOT_RUN=${NOTRUN_N} ENVIRONMENT_BLOCKED=${ENV_BLOCKED_N}"
    echo "environment-blocked: ${ENV_BLOCKED#,}"
    echo "runner exit:     ${RUNNER_RC}"
    echo "gate exit:       ${FINAL_RC}"
} > "${REPORT_DIR}/header.txt"

{
    echo "# ReUnix CI suite report"
    echo
    echo '```text'
    cat "${REPORT_DIR}/header.txt"
    echo '```'
    echo
    echo "| Suite | Facet | Tier | Status | Seconds | Detail |"
    echo "| --- | --- | --- | --- | --- | --- |"
    awk -F'\t' -v blocked="${ENV_BLOCKED}" '{
        st = $1
        if ((st == "BLOCKED" || st == "SKIP" || st == "UNSUPPORTED") && index(blocked, "," $2 ",") > 0) st = "ENVIRONMENT_BLOCKED"
        printf "| %s | %s | %s | **%s** | %s | %s |\n", $2, $3, $4, st, $5, $6
    }' "${RESULTS}"
    if [ "${ENV_BLOCKED_N}" -gt 0 ] && [ -r "${ENV_ALLOWLIST}" ]; then
        echo
        echo "Environment-blocked suites:"
        while IFS='|' read -r blocked_id blocked_reason; do
            case "${blocked_id}" in
                ''|\#*) continue ;;
            esac
            if awk -F'\t' -v id="${blocked_id}" '($1 == "BLOCKED" || $1 == "SKIP" || $1 == "UNSUPPORTED") && $2 == id { found = 1 } END { exit found ? 0 : 1 }' "${RESULTS}"; then
                echo "- ${blocked_id}: ${blocked_reason}"
            fi
        done < "${ENV_ALLOWLIST}"
    fi
    echo
    if [ "${FINAL_RC}" -ne 0 ]; then
        echo "Result: **FAIL** — required suites must be PASS; non-PASS required suites are listed above."
    else
        if [ "${ENV_BLOCKED_N}" -gt 0 ]; then
            echo "Result: **PASS** — all required suites reported PASS; ${ENV_BLOCKED_N} optional suite(s) explicitly ENVIRONMENT_BLOCKED, not counted as PASS."
        else
            echo "Result: **PASS** — all selected suites reported PASS."
        fi
    fi
} > "${REPORT_DIR}/summary.md"

echo "== verify-ci-suites ${SELECTORS# } =="
cat "${REPORT_DIR}/header.txt"
awk -F'\t' -v blocked="${ENV_BLOCKED}" '{
    st = $1
    if ((st == "BLOCKED" || st == "SKIP" || st == "UNSUPPORTED") && index(blocked, "," $2 ",") > 0) st = "ENVIRONMENT_BLOCKED"
    if (st != "PASS") printf "%s %s: %s\n", st, $2, $6
}' "${RESULTS}"
exit "${FINAL_RC}"
