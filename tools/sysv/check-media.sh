#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Report whether the out-of-tree System V track media is present locally.
# Exit 0 = media present, 2 = BLOCKED (media missing). Never claims a boot.
set -u

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)"
WORKDIR="${REUNIX_SYSV_WORKDIR:-$HOME/.capy/work/sysv}"
TARGET="${1:-unixware10}"

case "${TARGET}" in
    unixware10)
        img="${WORKDIR}/unixware10/unixware10x86-lemu/unixware10.qcow2"
        if [ ! -f "${img}" ]; then
            echo "BLOCKED sysv-unixware-media: missing ${img} (unpack unixware10x86-lemu.tar.lz)"
            exit 2
        fi
        case "$(uname -s)-$(uname -m)" in
            Darwin-arm64) qemu="${WORKDIR}/unixware10/unixware10x86-lemu/bin/macos-arm64/qemu-system-i386" ;;
            Linux-x86_64) qemu="${WORKDIR}/unixware10/unixware10x86-lemu/bin/linux-x86_64/qemu-system-i386" ;;
            Linux-aarch64) qemu="${WORKDIR}/unixware10/unixware10x86-lemu/bin/linux-aarch64/qemu-system-i386" ;;
            *) qemu="" ;;
        esac
        if [ -z "${qemu}" ] || [ ! -x "${qemu}" ]; then
            echo "BLOCKED sysv-unixware-media: LEMU qemu binary not present for $(uname -sm)"
            exit 2
        fi
        sha="$(shasum -a 256 "${img}" 2>/dev/null | awk '{print $1}')"
        echo "SYSV_UNIXWARE_MEDIA_OK image=${img} sha256=${sha}"
        ;;
    svr4v21)
        disk="${WORKDIR}/vm/svr4.qcow2"
        if [ ! -f "${disk}" ]; then
            echo "BLOCKED sysv-svr4v21-media: missing ${disk} (installed from AT&T SVR4.0 v2.1 base floppies)"
            exit 2
        fi
        sha="$(shasum -a 256 "${disk}" 2>/dev/null | awk '{print $1}')"
        echo "SYSV_SVR4V21_MEDIA_OK disk=${disk} sha256=${sha}"
        ;;
    kde112)
        img="${REUNIX_SYSV_E2E_KDE_IMAGE:-${REUNIX_KDE_IMAGE:-${WORKDIR}/kde112/unixware10.qcow2}}"
        if [ ! -f "${img}" ]; then
            echo "BLOCKED sysv-e2e-kde: missing ${img} (out-of-tree KDE 1.1.2 Stage 4 image; set REUNIX_SYSV_E2E_KDE_IMAGE)"
            exit 2
        fi
        sha="$(shasum -a 256 "${img}" 2>/dev/null | awk '{print $1}')"
        echo "SYSV_KDE_MEDIA_OK image=${img} sha256=${sha}"
        ;;
    *)
        echo "check-media: unknown target: ${TARGET}" >&2
        exit 2
        ;;
esac
