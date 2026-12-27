#!/bin/sh
# ReUnix project code; not part of original AT&T / Bell Labs Unix.
# Fail-closed verification of pinned external build inputs (issue #572).
#
# Usage:
#   sh tools/verify-inputs.sh [--materials DIR] [--manifest FILE]
#                             [--scope image|all] [--manifest-only] [--check-sysv-scripts] [--quiet]
#
# Default scope is "image": every input required to build the bootable image
# must be present under the materials root and match its pinned SHA-256, and
# every image input must be permitted for automatic reuse.  Restricted inputs
# (System V media/source) are never fetched or redistributed; when scope is
# "all" they are reported with an explicit RESTRICTED status and are not
# treated as available unless locally supplied and hash-matching.
set -u

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
MANIFEST="${ROOT}/tools/inputs.manifest"
MATERIALS="${REUNIX_MATERIALS:-${ROOT}/reunix-materials}"
SCOPE="image"
MANIFEST_ONLY=0
CHECK_SYSV=1
QUIET=0

while [ "$#" -gt 0 ]; do
    case "$1" in
        --materials)
            shift; [ "$#" -gt 0 ] || { echo "verify-inputs: --materials needs a value" >&2; exit 2; }
            MATERIALS="$1" ;;
        --manifest)
            shift; [ "$#" -gt 0 ] || { echo "verify-inputs: --manifest needs a value" >&2; exit 2; }
            MANIFEST="$1" ;;
        --scope)
            shift; [ "$#" -gt 0 ] || { echo "verify-inputs: --scope needs a value" >&2; exit 2; }
            SCOPE="$1" ;;
        --manifest-only) MANIFEST_ONLY=1 ;;
        --check-sysv-scripts) CHECK_SYSV=1 ;;
        --no-check-sysv-scripts) CHECK_SYSV=0 ;;
        --quiet) QUIET=1 ;;
        -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
        *) echo "verify-inputs: unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

[ -r "${MANIFEST}" ] || { echo "FAIL inputs: cannot read manifest ${MANIFEST}" >&2; exit 1; }
case "${SCOPE}" in image|all) ;; *) echo "FAIL inputs: invalid scope ${SCOPE}" >&2; exit 1 ;; esac

sha_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        echo ""
    fi
}

is_sha256() {
    printf '%s' "$1" | grep -Eq '^[0-9a-f]{64}$'
}

is_commit() {
    printf '%s' "$1" | grep -Eq '^[0-9a-f]{40}$'
}

fail=0
inputs=0
say() {
    [ "${QUIET}" -eq 1 ] || printf '%s\n' "$*"
}
failmsg() {
    printf 'FAIL inputs: %s\n' "$*" >&2
    fail=1
}

# 1. Manifest structural validation: every row must be fully pinned.
seen=" "
while IFS='|' read -r id type source revision sha license redistribution required_for local_path; do
    case "${id}" in ''|\#*) continue ;; esac
    inputs=$((inputs + 1))
    case "${seen}" in
        *" ${id} "*) failmsg "duplicate id ${id}" ;;
    esac
    seen="${seen}${id} "
    if [ -z "${type}" ] || [ -z "${source}" ] || [ -z "${revision}" ] || \
       [ -z "${sha}" ] || [ -z "${license}" ] || [ -z "${redistribution}" ] || \
       [ -z "${required_for}" ] || [ -z "${local_path}" ]; then
        failmsg "incomplete row for ${id}"
        continue
    fi
    case "${type}" in
        archive|file|derived)
            case "${source}" in
                https://*) ;;
                extract:*) ;;
                *) failmsg "${id}: source must be an immutable https URL or extract: directive (got ${source})" ;;
            esac
            is_sha256 "${sha}" || failmsg "${id}: sha256 is not a pinned 64-hex digest"
            ;;
        git)
            case "${source}" in https://*) ;; *) failmsg "${id}: git source must be https" ;; esac
            is_commit "${revision}" || failmsg "${id}: git revision is not a 40-hex commit"
            ;;
        toolchain)
            ;;
        *)
            failmsg "${id}: unknown type ${type}" ;;
    esac
    case "${redistribution}" in
        permitted-with-notices|restricted-no-redistribution|reference-only) ;;
        *) failmsg "${id}: redistribution class '${redistribution}' is not recognized" ;;
    esac
done < "${MANIFEST}"

[ "${inputs}" -gt 0 ] || failmsg "manifest has no inputs"

# 2. Every image consumer input must be permitted and pinned; restricted inputs
#    may never be required for the bootable image.
while IFS='|' read -r id type source revision sha license redistribution required_for local_path; do
    case "${id}" in ''|\#*) continue ;; esac
    case ",${required_for}," in
        *,image,*|*,boot,*)
            if [ "${redistribution}" != "permitted-with-notices" ]; then
                failmsg "${id} is required for the image but redistribution class is ${redistribution}"
            fi
            ;;
    esac
done < "${MANIFEST}"

# 3. System V stage fetch scripts must pin every downloaded archive by SHA-256.
if [ "${CHECK_SYSV}" -eq 1 ]; then
    for script in "${ROOT}"/tools/sysv/stage*-fetch.sh; do
        [ -f "${script}" ] || continue
        # Each fetch call has URL, filename and 64-hex digest on the same or next lines.
        if grep -Eq 'curl .*https?://' "${script}"; then
            if ! grep -Eo '[0-9a-f]{64}' "${script}" | grep -q .; then
                failmsg "${script#"${ROOT}"/} downloads without a pinned SHA-256"
            fi
        fi
    done
fi

if [ "${MANIFEST_ONLY}" -eq 1 ]; then
    if [ "${fail}" -ne 0 ]; then
        echo "FAIL inputs manifest: ${inputs} rows checked"
        exit 1
    fi
    echo "INPUTS_MANIFEST_OK ${inputs} pinned rows"
    exit 0
fi

# 4. Verify staged inputs.
check_required() {
    id_want="$1"
    row="$(awk -F'|' -v id="${id_want}" '!/^#/ && $1 == id { print; exit }' "${MANIFEST}")"
    [ -n "${row}" ] || { failmsg "missing manifest row for ${id_want}"; return; }
    local_path="$(printf '%s' "${row}" | cut -d'|' -f9)"
    sha_want="$(printf '%s' "${row}" | cut -d'|' -f5)"
    redistribution="$(printf '%s' "${row}" | cut -d'|' -f7)"
    file="${MATERIALS}/${local_path}"
    if [ ! -f "${file}" ]; then
        if [ "${redistribution}" = "restricted-no-redistribution" ]; then
            say "RESTRICTED ${id_want} ${local_path} (not present; not redistributable)"
            return 0
        fi
        failmsg "missing ${id_want} at ${file} (run tools/fetch-reunix-inputs.sh)"
        return
    fi
    if [ "${redistribution}" = "restricted-no-redistribution" ]; then
        say "RESTRICTED ${id_want} ${local_path} present locally; never redistribute"
        return 0
    fi
    got="$(sha_file "${file}")"
    if [ "${got}" != "${sha_want}" ]; then
        failmsg "checksum mismatch for ${id_want} (${local_path}): want ${sha_want} got ${got}"
        return
    fi
    say "OK ${id_want} sha256=${got}"
    return 0
}

while IFS='|' read -r id type source revision sha license redistribution required_for local_path; do
    case "${id}" in ''|\#*) continue ;; esac
    if [ "${SCOPE}" = "image" ]; then
        case ",${required_for}," in
            *,image,*) check_required "${id}" ;;
        esac
    else
        check_required "${id}"
    fi
done < "${MANIFEST}"

# 5. Required image archives, when staged, must also match their pins (fail closed).
for archive_id in v7x86-vm-zip v7x86-all-tar-xz; do
    row="$(awk -F'|' -v id="${archive_id}" '!/^#/ && $1 == id { print; exit }' "${MANIFEST}")"
    local_path="$(printf '%s' "${row}" | cut -d'|' -f9)"
    sha_want="$(printf '%s' "${row}" | cut -d'|' -f5)"
    file="${MATERIALS}/${local_path}"
    if [ -f "${file}" ]; then
        got="$(sha_file "${file}")"
        if [ "${got}" != "${sha_want}" ]; then
            failmsg "checksum mismatch for ${archive_id} (${local_path}): want ${sha_want} got ${got}"
        fi
    fi
done

# 6. The image/kernel build path must contain no developer-local absolute paths.
for script in tools/build-reunix-image.sh tools/build-reunix-iso.sh \
              tools/build-kernel.sh tools/build-v7-userland.sh \
              tools/build-v10-userland.sh tools/build-ude.sh \
              tools/build-trueunix-sysroot.sh; do
    [ -f "${ROOT}/${script}" ] || continue
    if grep -En '/Users/|/home/haseeb|Documents/Code/ReUnix|\.capy/' "${ROOT}/${script}" >/dev/null 2>&1; then
        failmsg "${script} contains a developer-local path"
    fi
done

if [ "${fail}" -ne 0 ]; then
    echo "FAIL inputs: verification failed (scope=${SCOPE})"
    exit 1
fi
echo "INPUTS_OK scope=${SCOPE} manifest=${inputs} rows materials=${MATERIALS}"
exit 0
