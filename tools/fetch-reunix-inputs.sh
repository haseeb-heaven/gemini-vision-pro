#!/bin/sh
# ReUnix project code; not part of original AT&T / Bell Labs Unix.
# Fetch, verify and stage pinned external inputs (issue #572).
#
# Only inputs marked permitted-with-notices with an immutable https URL, a
# pinned revision and a 64-hex SHA-256 are downloaded.  Restricted inputs
# (AT&T/USL System V source and licensed System V media) are never downloaded
# or redistributed.  Every download is verified before it is moved into place;
# a mismatch or missing pin fails closed.
#
# Usage:
#   sh tools/fetch-reunix-inputs.sh [--materials DIR] [--manifest FILE]
#                                   [--cache DIR] [--scope image|all]
#                                   [--check] [--refresh]
#
# Environment:
#   REUNIX_MATERIALS     materials root (default: <repo>/reunix-materials)
#   REUNIX_INPUT_CACHE   optional local cache of already verified archives
set -u

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
MANIFEST="${ROOT}/tools/inputs.manifest"
MATERIALS="${REUNIX_MATERIALS:-${ROOT}/reunix-materials}"
CACHE="${REUNIX_INPUT_CACHE:-}"
SCOPE="image"
CHECK_ONLY=0
REFRESH=0

while [ "$#" -gt 0 ]; do
    case "$1" in
        --materials)
            shift; [ "$#" -gt 0 ] || { echo "fetch-inputs: --materials needs a value" >&2; exit 2; }
            MATERIALS="$1" ;;
        --manifest)
            shift; [ "$#" -gt 0 ] || { echo "fetch-inputs: --manifest needs a value" >&2; exit 2; }
            MANIFEST="$1" ;;
        --cache)
            shift; [ "$#" -gt 0 ] || { echo "fetch-inputs: --cache needs a value" >&2; exit 2; }
            CACHE="$1" ;;
        --scope)
            shift; [ "$#" -gt 0 ] || { echo "fetch-inputs: --scope needs a value" >&2; exit 2; }
            SCOPE="$1" ;;
        --check) CHECK_ONLY=1 ;;
        --refresh) REFRESH=1 ;;
        -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
        *) echo "fetch-inputs: unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

[ -r "${MANIFEST}" ] || { echo "FAIL fetch-inputs: cannot read manifest ${MANIFEST}" >&2; exit 1; }
case "${SCOPE}" in image|all) ;; *) echo "FAIL fetch-inputs: invalid scope ${SCOPE}" >&2; exit 1 ;; esac

sha_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        shasum -a 256 "$1" | awk '{print $1}'
    fi
}

is_sha256() {
    printf '%s' "$1" | grep -Eq '^[0-9a-f]{64}$'
}

fail() {
    echo "FAIL fetch-inputs: $1" >&2
    exit 1
}

row_for() {
    awk -F'|' -v id="$1" '!/^#/ && $1 == id { print; exit }' "${MANIFEST}"
}

field() {
    printf '%s' "$1" | cut -d'|' -f"$2"
}

file_matches() {
    file="$1"; want="$2"
    [ -f "${file}" ] || return 1
    [ "$(sha_file "${file}")" = "${want}" ]
}

stage_archive() {
    id="$1"; url="$2"; want="$3"; dest="$4"
    if file_matches "${dest}" "${want}"; then
        echo "OK ${id} staged"
        return 0
    fi
    [ "${CHECK_ONLY}" -eq 0 ] || fail "missing or invalid ${id} at ${dest} (check mode)"
    command -v curl >/dev/null 2>&1 || fail "curl is required for downloads"
    mkdir -p "$(dirname "${dest}")"
    if [ -n "${CACHE}" ] && file_matches "${CACHE}/${id}" "${want}"; then
        cp "${CACHE}/${id}" "${dest}.part"
    elif [ -n "${CACHE}" ] && file_matches "${CACHE}/${dest##*/}" "${want}"; then
        cp "${CACHE}/${dest##*/}" "${dest}.part"
    else
        if [ "${REFRESH}" -eq 1 ] && [ -f "${dest}" ]; then
            rm -f "${dest}"
        fi
        [ ! -f "${dest}" ] || {
            got="$(sha_file "${dest}")"
            fail "existing ${id} at ${dest} does not match pinned sha256 ${want} (got ${got}); remove it or pass --refresh"
        }
        echo "fetching ${id} from ${url}"
        curl --proto '=https' --tlsv1.2 -fLsS --retry 2 --output "${dest}.part" "${url}" || {
            rm -f "${dest}.part"
            fail "download failed for ${id}: ${url}"
        }
    fi
    got="$(sha_file "${dest}.part")"
    if [ "${got}" != "${want}" ]; then
        rm -f "${dest}.part"
        fail "checksum mismatch for ${id}: want ${want} got ${got}"
    fi
    mv -f "${dest}.part" "${dest}"
    echo "OK ${id} sha256=${got}"
    return 0
}

extract_member() {
    archive="$1"; spec="$2"; out="$3"
    case "${spec}" in
        *\!*)
            outer="${spec%%!*}"
            inner="${spec#*!}"
            tmp="$(mktemp)"
            if ! tar -xJf "${archive}" -O "${outer}" > "${tmp}" 2>/dev/null; then
                rm -f "${tmp}"
                return 1
            fi
            tar -xjf "${tmp}" -O "${inner}" > "${out}" 2>/dev/null
            rc=$?
            rm -f "${tmp}"
            return "${rc}"
            ;;
        *)
            unzip -p "${archive}" "${spec}" > "${out}" 2>/dev/null
            return $?
            ;;
    esac
}

# Stage each archive that is needed by the selected scope.
need_id() {
    row="$(row_for "$1")"
    [ -n "${row}" ] || fail "unknown input id $1"
    required_for="$(field "${row}" 8)"
    case "${SCOPE}" in
        image) case ",${required_for}," in *,image,*|*,boot,*) return 0 ;; *) return 1 ;; esac ;;
        all) return 0 ;;
    esac
}

stage_row() {
    row="$1"
    id="$(field "${row}" 1)"
    type="$(field "${row}" 2)"
    source="$(field "${row}" 3)"
    revision="$(field "${row}" 4)"
    sha="$(field "${row}" 5)"
    redistribution="$(field "${row}" 7)"
    required_for="$(field "${row}" 8)"
    local_path="$(field "${row}" 9)"
    case "${SCOPE}" in
        image) case ",${required_for}," in *,image,*|*,boot,*) ;; *) return 0 ;; esac ;;
    esac
    if [ "${redistribution}" = "restricted-no-redistribution" ] || [ "${redistribution}" = "reference-only" ]; then
        echo "RESTRICTED ${id} (${local_path}): not fetched automatically; supply separately only if you have rights"
        return 0
    fi
    [ "${redistribution}" = "permitted-with-notices" ] || fail "${id}: unsupported redistribution class ${redistribution}"
    is_sha256 "${sha}" || fail "${id}: missing pinned sha256"
    dest="${MATERIALS}/${local_path}"
    case "${type}" in
        archive)
            case "${source}" in https://*) ;; *) fail "${id}: non-https archive URL" ;; esac
            [ -n "${revision}" ] || fail "${id}: missing revision pin"
            stage_archive "${id}" "${source}" "${sha}" "${dest}" || exit 1
            ;;
        derived)
            if file_matches "${dest}" "${sha}"; then
                echo "OK ${id} staged"
                return 0
            fi
            [ "${CHECK_ONLY}" -eq 0 ] || fail "missing or invalid derived input ${id} at ${dest} (check mode)"
            spec="${source#extract:}"
            parent_id="${spec%%:*}"
            member="${spec#*:}"
            parent_row="$(row_for "${parent_id}")"
            [ -n "${parent_row}" ] || fail "${id}: extract source ${parent_id} not in manifest"
            parent_path="$(field "${parent_row}" 9)"
            parent_file="${MATERIALS}/${parent_path}"
            parent_sha="$(field "${parent_row}" 5)"
            save_id="${id}"; save_sha="${sha}"; save_dest="${dest}"; save_member="${member}"
            stage_row "${parent_row}" || exit 1
            id="${save_id}"; sha="${save_sha}"; dest="${save_dest}"; member="${save_member}"
            file_matches "${parent_file}" "${parent_sha}" || fail "${id}: parent archive ${parent_id} not verified"
            mkdir -p "$(dirname "${dest}")"
            extract_member "${parent_file}" "${member}" "${dest}.part" || {
                rm -f "${dest}.part"
                fail "cannot extract ${member} from ${parent_file}"
            }
            got="$(sha_file "${dest}.part")"
            if [ "${got}" != "${sha}" ]; then
                rm -f "${dest}.part"
                fail "extracted ${id} checksum mismatch: want ${sha} got ${got}"
            fi
            mv -f "${dest}.part" "${dest}"
            echo "OK ${id} extracted sha256=${got}"
            ;;
        git|toolchain)
            echo "NOTED ${id} (${type} ${source} @ ${revision}): not fetched by this script"
            ;;
        *)
            fail "${id}: unknown type ${type}"
            ;;
    esac
}

while IFS='|' read -r id type source revision sha license redistribution required_for local_path; do
    case "${id}" in ''|\#*) continue ;; esac
    row="${id}|${type}|${source}|${revision}|${sha}|${license}|${redistribution}|${required_for}|${local_path}"
    stage_row "${row}"
done < "${MANIFEST}"

if [ "${CHECK_ONLY}" -eq 1 ]; then
    sh "${ROOT}/tools/verify-inputs.sh" --manifest "${MANIFEST}" --materials "${MATERIALS}" --scope "${SCOPE}" --quiet || exit 1
    echo "INPUTS_CHECK_OK scope=${SCOPE} materials=${MATERIALS}"
    exit 0
fi

sh "${ROOT}/tools/verify-inputs.sh" --manifest "${MANIFEST}" --materials "${MATERIALS}" --scope "${SCOPE}" --quiet || exit 1
echo "INPUTS_READY scope=${SCOPE} materials=${MATERIALS}"
exit 0
