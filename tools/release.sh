#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Build and verify a ReUnix V7/x86 release, stage dist/ artifacts with
# SHA256SUMS, and create or update the GitHub release.
#
# A release is published only when every verify-all step passes; otherwise a
# draft release is created so the failure is visible without shipping broken
# artifacts as a release.

set -eu

ROOT_DIR="$(cd -- "$(dirname -- "$0")/.." && pwd)"
VERSION_STR="$(tr -d '[:space:]' < "${ROOT_DIR}/VERSION")"
VERSION_NUM="$(printf '%s' "${VERSION_STR}" | sed -n '1s/-[^-]*$//p')"
ARTIFACT_ID="${VERSION_NUM}"
case "${VERSION_STR}" in
    *-v[0-9]*) ARTIFACT_ID="${VERSION_STR##*-}-${VERSION_NUM}" ;;
    *) ;;
esac
TAG="v${VERSION_STR}"
REPO="${REUNIX_REPO:-haseeb-heaven/reunix}"
TITLE="${REUNIX_RELEASE_TITLE:-ReUnix ${VERSION_STR}}"
DIST="${ROOT_DIR}/dist"
BUILD_X86="${ROOT_DIR}/build-x86"
IMG_NAME="reunix-${ARTIFACT_ID}-x86.img"
ISO_NAME="reunix-${ARTIFACT_ID}-x86.iso"
IMG_PATH="${BUILD_X86}/${IMG_NAME}"
ISO_PATH="${BUILD_X86}/${ISO_NAME}"
DIST_IMG="${DIST}/${IMG_NAME}"
DIST_ISO="${DIST}/${ISO_NAME}"
BOOT_LOG="${DIST}/boot-test-${ARTIFACT_ID}.log"
ISO_IMG_TEST="${DIST}/.iso-boot.img"

SKIP_BUILD=0
NO_GITHUB=0
FORCE_DRAFT=0

usage() {
    cat <<EOF
usage: tools/release.sh [options]

Builds the V7/x86 kernel, disk image and ISO, runs the verify-all gate,
stages artifacts with SHA256SUMS in dist/, and creates or updates the
GitHub release ${TAG}. The release is a draft unless every check passes.

  --version VERSION   override the release version (default: VERSION file)
  --tag TAG           override the release tag (default: v<VERSION>)
  --title TITLE       override the release title
  --skip-build        skip the host build/CTest steps (reuse existing outputs)
  --no-github         build dist/ and checksums only; do not touch GitHub
  --force-draft       always create a draft release
  -h, --help          show this help

Environment:
  REUNIX_MATERIALS    path to the local V7/x86 materials kit
  REUNIX_REPO         GitHub repository (default: haseeb-heaven/reunix)
  GH_TOKEN            token used by gh (for example: gh auth token --user haseeb-heaven)
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --version)
            VERSION_STR="$2"
            VERSION_NUM="$(printf '%s' "$VERSION_STR" | sed -n '1s/-[^-]*$//p')"
            ARTIFACT_ID="${VERSION_NUM}"
            case "${VERSION_STR}" in
                *-v[0-9]*) ARTIFACT_ID="${VERSION_STR##*-}-${VERSION_NUM}" ;;
                *) ;;
            esac
            TAG="v${VERSION_STR}"
            TITLE="${REUNIX_RELEASE_TITLE:-ReUnix ${VERSION_STR}}"
            IMG_NAME="reunix-${ARTIFACT_ID}-x86.img"
            ISO_NAME="reunix-${ARTIFACT_ID}-x86.iso"
            IMG_PATH="${BUILD_X86}/${IMG_NAME}"
            ISO_PATH="${BUILD_X86}/${ISO_NAME}"
            DIST_IMG="${DIST}/${IMG_NAME}"
            DIST_ISO="${DIST}/${ISO_NAME}"
            BOOT_LOG="${DIST}/boot-test-${ARTIFACT_ID}.log"
            shift 2 ;;
        --tag) TAG="$2"; shift 2 ;;
        --title) TITLE="$2"; shift 2 ;;
        --skip-build) SKIP_BUILD=1; shift ;;
        --no-github) NO_GITHUB=1; shift ;;
        --force-draft) FORCE_DRAFT=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [ -z "${REUNIX_MATERIALS:-}" ] && [ -d "${ROOT_DIR}/reunix-materials" ]; then
    REUNIX_MATERIALS="${ROOT_DIR}/reunix-materials"
    export REUNIX_MATERIALS
fi

rm -rf "${DIST}"
mkdir -p "${DIST}/logs"
SUMMARY="${DIST}/VERIFY_ALL.txt"
: > "${SUMMARY}"
VERIFY_OK=1

step() {
    label="$1"
    shift
    printf '==> %s\n' "${label}"
    rc=0
    "$@" > "${DIST}/logs/${label}.log" 2>&1 || rc=$?
    if [ "${rc}" -eq 0 ]; then
        printf 'PASS %s\n' "${label}" | tee -a "${SUMMARY}"
    else
        printf 'FAIL %s (exit %s; see %s)\n' "${label}" "${rc}" "${DIST}/logs/${label}.log" >&2
        printf 'FAIL %s (exit %s)\n' "${label}" "${rc}" >> "${SUMMARY}"
        VERIFY_OK=0
    fi
    return "${rc}"
}

boot_step() {
    label="$1"
    shift
    printf '==> %s\n' "${label}"
    rc=0
    "${ROOT_DIR}/tools/test-boot.sh" "$@" > "${DIST}/logs/${label}.log" 2>&1 || rc=$?
    if [ "${rc}" -eq 0 ] && grep -q '^PASS test-boot:' "${DIST}/logs/${label}.log"; then
        printf 'PASS %s\n' "${label}" | tee -a "${SUMMARY}"
    else
        printf 'FAIL %s (exit %s; see %s)\n' "${label}" "${rc}" "${DIST}/logs/${label}.log" >&2
        printf 'FAIL %s (exit %s)\n' "${label}" "${rc}" >> "${SUMMARY}"
        VERIFY_OK=0
    fi
}

echo "ReUnix release ${VERSION_STR} (tag ${TAG})"
mkdir -p "${BUILD_X86}"

if [ "${SKIP_BUILD}" -eq 0 ]; then
    step cmake-configure cmake -S "${ROOT_DIR}" -B "${ROOT_DIR}/build" || true
    step cmake-build cmake --build "${ROOT_DIR}/build" --parallel || true
    step ctest ctest --test-dir "${ROOT_DIR}/build" --output-on-failure || true
fi

step verify-provenance "${ROOT_DIR}/tools/verify-provenance.sh" || true
step verify-materials "${ROOT_DIR}/tools/verify-materials.sh" || true
step build-kernel "${ROOT_DIR}/tools/build-kernel.sh" || true
step build-image "${ROOT_DIR}/tools/build-reunix-image.sh" || true
step build-iso "${ROOT_DIR}/tools/build-reunix-iso.sh" || true

rm -f "${DIST}/logs/boot-test-serial.log"
boot_step boot-test-image --image "${IMG_PATH}" --log "${DIST}/logs/boot-test-serial.log"

if [ -f "${ISO_PATH}" ]; then
    if step extract-iso-image xorriso -osirrox on -indev "${ISO_PATH}" \
        -extract "/${IMG_NAME}" "${ISO_IMG_TEST}"; then
        rm -f "${DIST}/logs/boot-test-iso-serial.log"
        boot_step boot-test-iso-image --image "${ISO_IMG_TEST}" \
            --log "${DIST}/logs/boot-test-iso-serial.log"
        rm -f "${ISO_IMG_TEST}"
    else
        printf 'FAIL extract-iso-image: cannot extract disk image from ISO\n' >&2
    fi
else
    printf 'FAIL extract-iso-image: ISO missing\n' >&2
    printf 'FAIL extract-iso-image (ISO missing)\n' >> "${SUMMARY}"
    VERIFY_OK=0
fi

if [ ! -f "${IMG_PATH}" ] || [ ! -f "${ISO_PATH}" ]; then
    echo "error: release artifacts missing (${IMG_PATH}, ${ISO_PATH}); cannot stage dist/" >&2
    if [ "${VERIFY_OK}" -eq 1 ]; then
        VERIFY_OK=0
    fi
    printf 'FAIL artifacts-present\n' >> "${SUMMARY}"
else
    cp "${IMG_PATH}" "${DIST_IMG}"
    cp "${ISO_PATH}" "${DIST_ISO}"
    cp "${ROOT_DIR}/CHANGELOG.md" "${DIST}/CHANGELOG.md"
    if [ -f "${DIST}/logs/boot-test-serial.log" ]; then
        cp "${DIST}/logs/boot-test-serial.log" "${BOOT_LOG}"
    fi
fi

if [ "${VERIFY_OK}" -eq 1 ]; then
    printf 'VERIFY_ALL=PASS\n' >> "${SUMMARY}"
else
    printf 'VERIFY_ALL=FAIL\n' >> "${SUMMARY}"
fi

awk -v ver="${VERSION_STR}" '
    index($0, "## [" ver "]") == 1 { printing = 1 }
    printing && /^## \[/ && index($0, "## [" ver "]") != 1 { exit }
    printing { print }
' "${ROOT_DIR}/CHANGELOG.md" > "${DIST}/RELEASE_NOTES.md"

cat >> "${DIST}/RELEASE_NOTES.md" << EOF

---

### Release verification

Built from commit \`$(git -C "${ROOT_DIR}" rev-parse HEAD)\" with \`tools/release.sh\` (CMake build and CTest, provenance and materials, kernel, V10 userland, UDE, disk image, ISO, headless boot tests of the image and of the image extracted from the ISO).

\`\`\`text
$(cat "${SUMMARY}")
\`\`\`

Artifacts are attached as \`${IMG_NAME}\`, \`${ISO_NAME}\` and \`SHA256SUMS\`.
Verify downloads with \`shasum -a 256 -c SHA256SUMS\` (macOS) or
\`sha256sum -c SHA256SUMS\` (Linux). The disk image is the boot artifact; the
ISO packages the same image.
EOF

if [ -f "${DIST_IMG}" ] && [ -f "${DIST_ISO}" ]; then
    if command -v sha256sum >/dev/null 2>&1; then
        (cd "${DIST}" && sha256sum "${IMG_NAME}" "${ISO_NAME}" > SHA256SUMS)
    else
        (cd "${DIST}" && shasum -a 256 "${IMG_NAME}" "${ISO_NAME}" > SHA256SUMS)
    fi
    echo "dist/${IMG_NAME} $(wc -c < "${DIST_IMG}" | tr -d ' ') bytes"
    echo "dist/${ISO_NAME} $(wc -c < "${DIST_ISO}" | tr -d ' ') bytes"
    echo "--- dist/SHA256SUMS ---"
    cat "${DIST}/SHA256SUMS"
else
    echo "error: artifacts missing; dist/SHA256SUMS not written" >&2
    exit 1
fi

if [ "${NO_GITHUB}" -eq 1 ]; then
    echo "GitHub release skipped (--no-github): ${TAG}"
    [ "${VERIFY_OK}" -eq 1 ] && exit 0 || exit 1
fi

if ! command -v gh >/dev/null 2>&1; then
    echo "error: gh not found; cannot create GitHub release" >&2
    exit 1
fi

DRAFT=0
if [ "${VERIFY_OK}" -ne 1 ] || [ "${FORCE_DRAFT}" -eq 1 ]; then
    DRAFT=1
fi
PRERELEASE=0
case "${VERSION_STR}" in
    *alpha*|*beta*|*rc*) PRERELEASE=1 ;;
    *) ;;
esac

if gh release view "${TAG}" --repo "${REPO}" >/dev/null 2>&1; then
    echo "Updating existing GitHub release ${TAG}"
    if [ "${DRAFT}" -eq 1 ]; then
        gh release edit "${TAG}" --repo "${REPO}" --title "${TITLE}" \
            --notes-file "${DIST}/RELEASE_NOTES.md" --draft
    else
        gh release edit "${TAG}" --repo "${REPO}" --title "${TITLE}" \
            --notes-file "${DIST}/RELEASE_NOTES.md" --draft=false
    fi
    if [ "${PRERELEASE}" -eq 1 ]; then
        gh release edit "${TAG}" --repo "${REPO}" --prerelease
    fi
    for asset in "${DIST_IMG}" "${DIST_ISO}" "${DIST}/SHA256SUMS"; do
        gh release upload "${TAG}" --repo "${REPO}" --clobber "${asset}"
    done
else
    echo "Creating GitHub release ${TAG} (draft=${DRAFT}, prerelease=${PRERELEASE})"
    set -- release create "${TAG}" --repo "${REPO}" \
        --target "$(git -C "${ROOT_DIR}" rev-parse HEAD)" \
        --title "${TITLE}" --notes-file "${DIST}/RELEASE_NOTES.md"
    if [ "${DRAFT}" -eq 1 ]; then
        set -- "$@" --draft
    fi
    if [ "${PRERELEASE}" -eq 1 ]; then
        set -- "$@" --prerelease
    fi
    set -- "$@" "${DIST_IMG}" "${DIST_ISO}" "${DIST}/SHA256SUMS"
    gh "$@"
fi

URL="$(gh release view "${TAG}" --repo "${REPO}" --json url --jq .url)"
echo "Release URL: ${URL}"
echo "Verify-all: $([ "${VERIFY_OK}" -eq 1 ] && echo PASS || echo FAIL), draft: ${DRAFT}"
