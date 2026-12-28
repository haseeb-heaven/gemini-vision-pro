#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Validate tests/suites.manifest: unique ids, 7 fields, and every QEMU test
# script in the repository registered in the manifest.
set -u

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
MANIFEST="${1:-${ROOT}/tests/suites.manifest}"
fail=0

[ -r "${MANIFEST}" ] || { echo "FAIL manifest: cannot read ${MANIFEST}"; exit 1; }

dups="$(awk -F'|' '!/^#/ && NF > 0 { if (seen[$1]++) print $1 }' "${MANIFEST}")"
if [ -n "${dups}" ]; then
    echo "FAIL manifest: duplicate ids: ${dups}" >&2
    fail=1
fi

bad="$(awk -F'|' '!/^#/ && NF > 0 { if (NF != 7) print NR ":" $1 " (" NF " fields)" }' "${MANIFEST}")"
if [ -n "${bad}" ]; then
    echo "FAIL manifest: entries without 7 fields:" >&2
    printf '%s\n' "${bad}" >&2
    fail=1
fi

for script in "${ROOT}"/tests/*/run-qemu-*.sh; do
    [ -f "${script}" ] || continue
    rel="${script#"${ROOT}"/}"
    if ! grep -Fq -- "${rel}" "${MANIFEST}"; then
        echo "FAIL manifest: ${rel} is not registered" >&2
        fail=1
    fi
done

for script in "${ROOT}"/tools/build-reunix-*.sh "${ROOT}"/tools/build-kernel.sh \
              "${ROOT}"/tools/build-v7-userland.sh "${ROOT}"/tools/build-v10-userland.sh \
              "${ROOT}"/tools/build-ude.sh "${ROOT}"/tools/build-trueunix-sysroot.sh \
              "${ROOT}"/tests/conformance/runner/run-conformance.sh \
              "${ROOT}"/tests/e2e/run-e2e-v10.sh "${ROOT}"/tests/e2e/run-e2e-sysv-desktop.sh \
              "${ROOT}"/tests/e2e/run-e2e-kde.sh; do
    [ -f "${script}" ] || continue
    if grep -En '/Users/|/home/haseeb|Documents/Code/ReUnix' "${script}" >/dev/null 2>&1; then
        echo "FAIL manifest: ${script#"${ROOT}"/} contains a developer-local path" >&2
        fail=1
    fi
done

registrations="$(awk '!/^#/ && NF > 0 { n++ } END { print n + 0 }' "${MANIFEST}")"
if [ "${fail}" -ne 0 ]; then
    echo "FAIL manifest: ${registrations} entries checked"
    exit 1
fi
echo "MANIFEST_OK ${registrations} entries; all QEMU scripts registered"
exit 0
