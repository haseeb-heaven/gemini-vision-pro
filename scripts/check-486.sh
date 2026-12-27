#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Issue #486 end-to-end check: AT&T/Bell Labs source authenticity,
# POSIX/SUS conformance probe score, and UNIX certification gaps.
# Reuses tools/verify-provenance.sh and tests/conformance/runner/run-conformance.sh.
#
# Usage: scripts/check-486.sh [--no-build]
# Output lands in scratch/486/ (gitignored).

set -eu

ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT_DIR"

SCRATCH_DIR="${SCRATCH_DIR:-$ROOT_DIR/scratch/486}"
CONF_DIR="$SCRATCH_DIR/conformance"
MATRIX_DOC="$ROOT_DIR/docs/POSIX_CONFORMANCE_MATRIX.md"
ROADMAP_DOC="$ROOT_DIR/docs/UNIX_CERTIFICATION_ROADMAP.md"
SCORECARD_DOC="$ROOT_DIR/docs/TRUE_UNIX_CONFORMANCE_SCORECARD.md"

RUNNER_NO_BUILD=""
while [ $# -gt 0 ]; do
    case "$1" in
        --no-build) RUNNER_NO_BUILD="--no-build"; shift ;;
        -h|--help)
            echo "usage: $0 [--no-build]"
            exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

mkdir -p "$SCRATCH_DIR"

COMMIT=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)

echo "=== ReUnix issue #486 check ==="
echo "commit: $COMMIT ($BRANCH)"
echo "target: IA-32 (32-bit x86) AT&T Unix guest, plain C"
echo "scratch: $SCRATCH_DIR"
echo

echo "[A] AT&T / Bell Labs source authenticity"
PROV_FAILED=0
if "$ROOT_DIR/tools/verify-provenance.sh" > "$SCRATCH_DIR/provenance.log" 2>&1; then
    echo "  checksum verification: OK"
else
    echo "  checksum verification: FAILED (see $SCRATCH_DIR/provenance.log)"
    PROV_FAILED=1
fi
tail -n 1 "$SCRATCH_DIR/provenance.log" | sed 's/^/  /'

MANIFEST_TOTAL=$(wc -l < vendor/unix-v7/MANIFEST.sha256 | tr -d ' ')
TUHS_TOTAL=$(wc -l < vendor/unix-v7/TUHS_V7_ONLY.sha256 | tr -d ' ')
TUHS_PCT=$(awk -v a="$TUHS_TOTAL" -v b="$MANIFEST_TOTAL" 'BEGIN { printf "%.1f", 100 * a / b }')
ORIGIN_SUMMARY=$(awk -F '\t' '{ c[$2]++ } END { printf "tuhs-v7=%d v7x86-modified=%d v7x86-new=%d", c["tuhs-v7"], c["v7x86-modified"], c["v7x86-new"] }' vendor/v7x86/FILE_ORIGIN.tsv)
echo "  byte-identical TUHS Research Unix V7 files: $TUHS_TOTAL / $MANIFEST_TOTAL ($TUHS_PCT%)"
echo "  V7/x86 origin breakdown: $ORIGIN_SUMMARY"

HIST_FILES=0
HIST_LINES=0
for d in kernel userland utils shell; do
    files=$(find "$d" -type f ! -name NOTICE.md | wc -l | tr -d ' ')
    lines=$(find "$d" -type f ! -name NOTICE.md -print0 | xargs -0 cat | wc -l | tr -d ' ')
    HIST_FILES=$((HIST_FILES + files))
    HIST_LINES=$((HIST_LINES + lines))
    printf '  historical %-9s %4s files %7s lines\n' "$d" "$files" "$lines"
done
echo "  historical V7 lineage total: $HIST_FILES files, $HIST_LINES lines (excluding NOTICE.md)"

MOD_FILES=$(grep -rl "ReUnix project code" \
    --include='*.c' --include='*.h' --include='*.S' --include='*.s' \
    --exclude-dir=build --exclude-dir=build-x86 --exclude-dir=vendor --exclude-dir=scratch . 2>/dev/null | wc -l | tr -d ' ')
echo "  ReUnix-authored C/asm source files (modern layer, separate): $MOD_FILES"
echo

echo "[B] POSIX/SUS conformance probe score (engineering measurement, not certification)"
run_runner() {
    if [ -n "$RUNNER_NO_BUILD" ]; then
        "$ROOT_DIR/tests/conformance/runner/run-conformance.sh" --output "$CONF_DIR" --no-build
    else
        "$ROOT_DIR/tests/conformance/runner/run-conformance.sh" --output "$CONF_DIR"
    fi
}
CONF_FAILED=0
if run_runner > "$SCRATCH_DIR/conformance-run.log" 2>&1; then
    echo "  runner: OK ($SCRATCH_DIR/conformance-run.log)"
else
    echo "  runner: FAILED (see $SCRATCH_DIR/conformance-run.log)"
    CONF_FAILED=1
fi
tail -n 1 "$SCRATCH_DIR/conformance-run.log" | sed 's/^/  /'

RESULTS_JSON="$CONF_DIR/results.json"
DOC_MISMATCH=0
if [ -f "$RESULTS_JSON" ]; then
    SUMMARY=$(python3 - "$RESULTS_JSON" "$SCRATCH_DIR/conformance-detail.txt" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
s = d["summary"]
m = d.get("meta", {})
with open(sys.argv[2], "w") as out:
    out.write("  run commit: {} image: {}\n".format(
        m.get("commit", "?")[:8], m.get("image", "?")))
    for t in d["tests"]:
        if t["status"] != "PASS":
            out.write("  {}: {} {}\n".format(t["status"], t["id"], t.get("detail", "")))
print(s["total"], s["pass"], s["fail"], s["unsupported"], s["not_run"], s["pass_rate_percent"])
PY
)
    set -- $SUMMARY
    LIVE_TOTAL=$1
    LIVE_PASS=$2
    LIVE_FAIL=$3
    LIVE_UNSUP=$4
    LIVE_NOTRUN=$5
    LIVE_RATE=$6
    cat "$SCRATCH_DIR/conformance-detail.txt"
    echo "  live run: total=$LIVE_TOTAL pass=$LIVE_PASS fail=$LIVE_FAIL unsupported=$LIVE_UNSUP not_run=$LIVE_NOTRUN pass_rate=$LIVE_RATE%"

    DOC_TOTAL=$(awk -F'|' 'NF == 4 && $2 == " Total probe results " { gsub(/[^0-9]/, "", $3); print $3; exit }' "$MATRIX_DOC")
    DOC_PASS=$(awk -F'|' 'NF == 4 && $2 == " PASS " { gsub(/[^0-9]/, "", $3); print $3; exit }' "$MATRIX_DOC")
    DOC_FAIL=$(awk -F'|' 'NF == 4 && $2 == " FAIL " { gsub(/[^0-9]/, "", $3); print $3; exit }' "$MATRIX_DOC")
    if [ "$DOC_TOTAL" = "$LIVE_TOTAL" ] && [ "$DOC_PASS" = "$LIVE_PASS" ] && [ "$DOC_FAIL" = "$LIVE_FAIL" ]; then
        echo "  docs/POSIX_CONFORMANCE_MATRIX.md: matches the live run ($DOC_TOTAL probes, $DOC_PASS pass, $DOC_FAIL fail)"
    else
        echo "  WARNING: docs/POSIX_CONFORMANCE_MATRIX.md disagrees with the live run (doc: total=$DOC_TOTAL pass=$DOC_PASS fail=$DOC_FAIL)"
        DOC_MISMATCH=1
    fi
else
    echo "  no results.json produced"
    DOC_MISMATCH=1
fi
echo

echo "[C] What real UNIX certification still needs"
awk '/^Target selected in/ { l = $0; while (l !~ /\.$/) { if (getline <= 0) break; l = l " " $0 } print "  " l; exit }' "$ROADMAP_DOC"
awk -F'|' '/^\| [0-9]+\./ && ($3 ~ /Remaining/ || $3 ~ /Partially closed/) {
    gsub(/^ +| +$/, "", $2);
    printf "  - %s\n", $2
}' "$ROADMAP_DOC"
grep -m1 'Areas demonstrated conformant' "$SCORECARD_DOC" | sed 's/\*//g; s/^/  /'
grep -m1 '^| Authorized test suite executed' "$SCORECARD_DOC" | sed 's/\*//g; s/^/  /'
grep -m1 '^| Certification status' "$SCORECARD_DOC" | sed 's/\*//g; s/^/  /'
echo "  Probe results are project-authored; they do not establish POSIX or UNIX certification."
echo

if [ "$PROV_FAILED" -ne 0 ] || [ "$CONF_FAILED" -ne 0 ] || [ "$DOC_MISMATCH" -ne 0 ]; then
    echo "RESULT: CHECK FAILED (provenance=$PROV_FAILED conformance=$CONF_FAILED doc_mismatch=$DOC_MISMATCH)"
    exit 1
fi
echo "RESULT: provenance OK, conformance suite ran, docs match live run"
