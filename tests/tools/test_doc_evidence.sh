#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Documentation-evidence consistency test (issue #578).
# Fails when the repository's own claims drift from the files or test
# artifacts they cite.
set -u

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)"
fail=0

note_fail() {
    echo "FAIL docs-evidence: $1" >&2
    fail=1
}

# 1. README showcase keeps exactly the two pinned entries and every image it
#    embeds actually exists.
README="${ROOT}/README.md"
if [ ! -r "${README}" ]; then
    note_fail "README.md missing"
else
    for heading in "### 1. ReUnix Original" "### 2. ReUnix Modern"; do
        if ! grep -Fq -- "${heading}" "${README}"; then
            note_fail "README.md missing showcase heading: ${heading}"
        fi
    done
    showcase_headings="$(grep -c '^### [0-9]\. ' "${README}")"
    if [ "${showcase_headings}" -ne 2 ]; then
        note_fail "README.md has ${showcase_headings} numbered showcase entries, expected 2"
    fi
    missing_images="$(grep -o '!\[[^]]*\]([^)]*)' "${README}" \
        | sed 's/^.*](//; s/)$//' \
        | while IFS= read -r rel; do
            [ -f "${ROOT}/${rel}" ] || printf '%s\n' "${rel}"
        done)"
    if [ -n "${missing_images}" ]; then
        note_fail "README.md references missing images: ${missing_images}"
    fi
fi

# 2. POSIX conformance scorecard must quote the stored results.json numbers.
SCORECARD="${ROOT}/docs/TRUE_UNIX_CONFORMANCE_SCORECARD.md"
RESULTS="${ROOT}/docs/evidence/posix-conformance/results.json"
if [ ! -r "${SCORECARD}" ] || [ ! -r "${RESULTS}" ]; then
    note_fail "conformance scorecard or results.json missing"
else
    summary="$(tr -d ' \n' < "${RESULTS}" | grep -o '"summary":{[^}]*}')"
    for key in total pass fail unsupported not_run; do
        want="$(printf '%s' "${summary}" | grep -o "\"${key}\":[0-9]*" | cut -d: -f2)"
        if [ -z "${want}" ]; then
            note_fail "results.json summary has no '${key}' field"
            continue
        fi
    done
    want_pass="$(printf '%s' "${summary}" | grep -o '"pass":[0-9]*' | cut -d: -f2)"
    want_fail="$(printf '%s' "${summary}" | grep -o '"fail":[0-9]*' | cut -d: -f2)"
    want_total="$(printf '%s' "${summary}" | grep -o '"total":[0-9]*' | cut -d: -f2)"
    if ! grep -Fq -- "| PASS | **${want_pass}** |" "${SCORECARD}"; then
        note_fail "scorecard PASS count does not match results.json (${want_pass})"
    fi
    if ! grep -Fq -- "| FAIL | **${want_fail}** |" "${SCORECARD}"; then
        note_fail "scorecard FAIL count does not match results.json (${want_fail})"
    fi
    if ! grep -Fq -- "| Total probes | ${want_total} |" "${SCORECARD}"; then
        note_fail "scorecard total probe count does not match results.json (${want_total})"
    fi
fi

# 3. The e2e report table must match the checked-in checks.tsv files.
REPORT="${ROOT}/docs/evidence/e2e/report.md"
if [ -r "${REPORT}" ]; then
    check_count() {
        tsv="${ROOT}/docs/evidence/e2e/$1"
        label="$2"
        [ -r "${tsv}" ] || { echo "missing ${tsv}" >&2; return; }
        n="$(grep -c '^PASS' "${tsv}")"
        f="$(grep -c '^FAIL' "${tsv}")"
        total="$(wc -l < "${tsv}" | tr -d ' ')"
        status="PASS"
        [ "${f}" -gt 0 ] && status="FAIL"
        if ! grep -Eq "\| ${label} \| ${status} \| ${total} \| ${f} \|" "${REPORT}"; then
            printf '%s\n' "report.md row for ${label} does not state ${status} with ${total} checks (${n} PASS) / ${f} failed"
        fi
        # The per-check table for this OS must list every checks.tsv row with
        # the same result, so a stale report cannot survive a checks.tsv update.
        section="$(awk -v want="## ${label} " 'index($0, want) == 1 { p = 1; next } /^## / { p = 0 } p' "${REPORT}")"
        if [ -z "${section}" ]; then
            printf '%s\n' "report.md has no section for ${label}"
            return
        fi
        heading="## ${label} — ${status}"
        if ! grep -Fq -- "${heading}" "${REPORT}"; then
            printf '%s\n' "report.md heading for ${label} does not state ${heading}"
        fi
        rows="$(printf '%s\n' "${section}" | grep -Ec '^\| .* \| (PASS|FAIL) \|')"
        if [ "${rows}" -ne "${total}" ]; then
            printf '%s\n' "report.md ${label} table has ${rows} check rows, checks.tsv has ${total}"
        fi
        while IFS="$(printf '\t')" read -r state name _; do
            if ! printf '%s\n' "${section}" | grep -Fq -- "| ${name} | ${state} |"; then
                printf '%s\n' "report.md ${label} row for ${name} does not state ${state}"
            fi
        done < "${tsv}"
    }
    mismatch="$(check_count v10.checks.tsv v10; check_count svr4-desktop.checks.tsv svr4-desktop; check_count kde112.checks.tsv kde112)"
    if [ -n "${mismatch}" ]; then
        note_fail "e2e report counts disagree with checks.tsv: ${mismatch}"
    fi
else
    note_fail "docs/evidence/e2e/report.md missing"
fi

# 4. Every repository path cited in docs/CAPABILITY_EVIDENCE.md must exist.
EVIDENCE="${ROOT}/docs/CAPABILITY_EVIDENCE.md"
if [ ! -r "${EVIDENCE}" ]; then
    note_fail "docs/CAPABILITY_EVIDENCE.md missing"
else
    bad="$(grep -o '`[A-Za-z0-9_][A-Za-z0-9_./-]*`' "${EVIDENCE}" \
        | tr -d '`' \
        | grep -Ev '(^|[^A-Za-z0-9_./-])[*<]|demo-|\.\.\.' \
        | grep -E '^(docs|tests|tools|gui|os|src|user|vendor|scripts|kernel|userland|utils|shell|include|system-monitor|mate|assets|demo)/' \
        | while IFS= read -r p; do
            [ -e "${ROOT}/${p}" ] || printf '%s\n' "${p}"
        done)"
    if [ -n "${bad}" ]; then
        note_fail "CAPABILITY_EVIDENCE.md cites missing paths: $(printf '%s' "${bad}" | tr '\n' ' ')"
    fi
    suites="$(awk '!/^#/ && NF > 0 { n++ } END { print n + 0 }' "${ROOT}/tests/suites.manifest")"
    if ! grep -Fq -- "${suites} suites" "${EVIDENCE}"; then
        note_fail "CAPABILITY_EVIDENCE.md does not state the current manifest count (${suites} suites)"
    fi
fi

if [ "${fail}" -ne 0 ]; then
    echo "FAIL docs-evidence: documentation/evidence drift found"
    exit 1
fi
echo "PASS docs-evidence: README, scorecard, e2e report and CAPABILITY_EVIDENCE.md agree with stored evidence"
exit 0
