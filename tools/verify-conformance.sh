#!/bin/sh
# ReUnix project code; not part of original AT&T / Bell Labs Unix.
# Run the POSIX/SUS conformance probe suite in QEMU and gate on regressions
# against the committed baseline.  The job reports the exact PASS/FAIL/
# UNSUPPORTED counts and never presents FAIL or UNSUPPORTED as PASS.
#
# Usage:
#   sh tools/verify-conformance.sh [--report-dir DIR] [--no-build]
set -u

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
REPORT_DIR="${ROOT}/build-x86/ci-conformance"
BASELINE="${CONF_BASELINE:-${ROOT}/docs/evidence/posix-conformance/results.json}"
NO_BUILD=0

while [ "$#" -gt 0 ]; do
    case "$1" in
        --report-dir)
            shift; [ "$#" -gt 0 ] || { echo "verify-conformance: --report-dir needs a value" >&2; exit 2; }
            REPORT_DIR="$1" ;;
        --baseline)
            shift; [ "$#" -gt 0 ] || { echo "verify-conformance: --baseline needs a value" >&2; exit 2; }
            BASELINE="$1" ;;
        --no-build) NO_BUILD=1 ;;
        -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
        *) echo "verify-conformance: unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

mkdir -p "${REPORT_DIR}"
OUT="${REPORT_DIR}/conformance"
LOG="${REPORT_DIR}/runner.log"
SHA="$(git -C "${ROOT}" rev-parse HEAD 2>/dev/null || echo unknown)"

if [ "${NO_BUILD}" -eq 1 ]; then
    sh "${ROOT}/tests/conformance/runner/run-conformance.sh" --output "${OUT}" --no-build > "${LOG}" 2>&1
else
    sh "${ROOT}/tests/conformance/runner/run-conformance.sh" --output "${OUT}" > "${LOG}" 2>&1
fi
RUN_RC=$?
cat "${LOG}"

FINAL_RC=0
if [ "${RUN_RC}" -ne 0 ]; then
    echo "CONFORMANCE_GATE: FAIL (runner exit ${RUN_RC})"
    FINAL_RC=1
fi

if [ -f "${OUT}/results.json" ] && command -v python3 >/dev/null 2>&1; then
    python3 - "${OUT}/results.json" "${BASELINE}" > "${REPORT_DIR}/gate.txt" <<'PY'
import json, sys
cur_path, base_path = sys.argv[1], sys.argv[2]
cur = json.load(open(cur_path))
s = cur.get("summary", {})
regressions = cur.get("regressions", [])
base = None
if base_path:
    try:
        base = json.load(open(base_path)).get("summary", {})
    except Exception:
        base = None
print("commit", cur.get("meta", {}).get("commit", "unknown"))
print("image_sha256", cur.get("meta", {}).get("image_sha256", "unknown"))
print("total", s.get("total", 0))
print("pass", s.get("pass", 0))
print("fail", s.get("fail", 0))
print("unsupported", s.get("unsupported", 0))
print("not_run", s.get("not_run", 0))
print("baseline_fail", (base or {}).get("fail", "none"))
print("regressions", len(regressions))
for r in regressions:
    print("regression", r.get("id"), r.get("previous"), "->", r.get("current"))
# Fail if any previously passing probe regressed, or if fail/unsupported/not_run
# exceeds the committed baseline counts.
bad = bool(regressions)
if base:
    if s.get("fail", 0) > base.get("fail", 0):
        bad = True
    if s.get("unsupported", 0) > base.get("unsupported", 0):
        bad = True
    if s.get("not_run", 0) > base.get("not_run", 0):
        bad = True
if s.get("total", 0) == 0:
    bad = True
print("gate", "FAIL" if bad else "PASS")
sys.exit(1 if bad else 0)
PY
    GATE_RC=$?
    cat "${REPORT_DIR}/gate.txt"
    if [ "${GATE_RC}" -ne 0 ]; then
        FINAL_RC=1
    fi
else
    echo "CONFORMANCE_GATE: FAIL (missing results.json)"
    FINAL_RC=1
fi

{
    echo "commit sha: ${SHA}"
    echo "baseline: ${BASELINE#${ROOT}/}"
    echo "runner exit: ${RUN_RC}"
    echo "gate exit: ${FINAL_RC}"
} > "${REPORT_DIR}/header.txt"

if [ "${FINAL_RC}" -eq 0 ]; then
    echo "CONFORMANCE_GATE: PASS (no regressions; see counts above; this is not certification)"
else
    echo "CONFORMANCE_GATE: FAIL"
fi
exit "${FINAL_RC}"
