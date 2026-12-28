#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Build and run the ReUnix POSIX/SUS conformance probe suite inside the
# actual ReUnix IA-32 guest (QEMU), then emit JSON/Markdown/HTML reports.
#
# Usage: tests/conformance/runner/run-conformance.sh [--output DIR] [--baseline FILE] [--no-build]
set -eu

ROOT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd)
cd "$ROOT_DIR"

VERSION_STR=$(tr -d '[:space:]' < VERSION)
VERSION_NUM=$(printf '%s' "$VERSION_STR" | sed -n '1s/-[^-]*$//p')
ARTIFACT_ID="$VERSION_NUM"
case "$VERSION_STR" in
    *-v[0-9]*) ARTIFACT_ID="${VERSION_STR##*-}-${VERSION_NUM}" ;;
esac
IMAGE="${REUNIX_IMAGE:-$ROOT_DIR/build-x86/reunix-${ARTIFACT_ID}-x86.img}"
OUT_DIR="${CONF_OUT:-$ROOT_DIR/build-x86/conformance}"
BASELINE=""
NO_BUILD=0

while [ $# -gt 0 ]; do
    case "$1" in
        --output) OUT_DIR="$2"; shift 2 ;;
        --baseline) BASELINE="$2"; shift 2 ;;
        --no-build) NO_BUILD=1; shift ;;
        -h|--help)
            echo "usage: $0 [--output DIR] [--baseline results.json] [--no-build]"
            exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

V7FS="$ROOT_DIR/build/v7fs_tool"
SYSROOT_CC="$ROOT_DIR/build-x86/sysroot/bin/i386-trueunix-cc"
JOURNAL="$OUT_DIR/journal.log"
BUILD_LOG="$OUT_DIR/build.log"
TSV="$OUT_DIR/results.tsv"
WORK="$OUT_DIR/work"
QBIN="${QEMU:-qemu-system-i386}"
RUN_TIMEOUT="${CONF_QEMU_TIMEOUT:-240}"

if [ "$NO_BUILD" -eq 0 ]; then
    if [ ! -x "$V7FS" ] || [ ! -f "$ROOT_DIR/build/elf2aout" ]; then
        cmake -S . -B build
        cmake --build build --parallel
    fi
    if [ ! -f "$IMAGE" ]; then
        REUNIX_MATERIALS="${REUNIX_MATERIALS:-/Users/haseeb-mir/Documents/Code/ReUnix/reunix-materials}" \
            "$ROOT_DIR/tools/build-reunix-image.sh"
    fi
    if [ ! -x "$SYSROOT_CC" ]; then
        "$ROOT_DIR/tools/build-trueunix-sysroot.sh"
    fi
fi

for needed in "$V7FS" "$SYSROOT_CC" "$IMAGE"; do
    if [ ! -e "$needed" ]; then
        echo "missing required artifact: $needed" >&2
        exit 2
    fi
done
if ! command -v "$QBIN" >/dev/null 2>&1; then
    echo "missing QEMU binary: $QBIN" >&2
    exit 2
fi

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR/bin" "$WORK"
: > "$TSV"
: > "$BUILD_LOG"
: > "$WORK/compiled.txt"
: > "$WORK/guest_cmds.txt"

# Compile each probe as an independent C11 program. Build failures are
# classified UNSUPPORTED (interface not provided by the target sysroot).
idx=0
for src in $(find tests/conformance/cases -name '*.c' ! -name 'conf_test.h' | sort); do
    idx=$((idx + 1))
    rel=${src#tests/conformance/cases/}
    id=$(printf '%s' "$rel" | sed 's/\.c$//; s#/#.#g')
    cat=${rel%%/*}
    bin=$(printf 'cf%02d' "$idx")
    logfile="$WORK/compile_${bin}.log"
    printf '=== compile %s (%s) ===\n' "$id" "$src" >> "$BUILD_LOG"
    if "$SYSROOT_CC" -std=c11 -Wall -Wextra -Werror=implicit-function-declaration \
        -o "$OUT_DIR/bin/$bin" "$src" -lpthread -ldl >> "$logfile" 2>&1; then
        cp "$OUT_DIR/bin/$bin" "$WORK/$bin"
        cat "$logfile" >> "$BUILD_LOG"
        printf '%s\t%s\t%s\n' "$bin" "$id" "$cat" >> "$WORK/compiled.txt"
        {
            printf 'echo "CONF_BEGIN %s"\n' "$id"
            printf '/usr/bin/%s\n' "$bin"
            printf 'echo "CONF_END %s $?"\n' "$id"
        } >> "$WORK/guest_cmds.txt"
    else
        cat "$logfile" >> "$BUILD_LOG"
        detail=$(grep -m1 -E 'error:|undefined symbol|No such file' "$logfile" | tr '\t' ' ' | cut -c1-200)
        if [ -z "$detail" ]; then
            detail=$(head -1 "$logfile" | tr '\t' ' ' | cut -c1-200)
        fi
        printf '%s\t%s\tUNSUPPORTED\t%s\n' "$id" "$cat" "$detail" >> "$TSV"
    fi
done

# Assemble the guest-side driver and scripts.
{
    echo 'PATH=/usr/bin:/bin'
    echo 'export PATH'
    echo 'echo "===CONF_GUEST_BEGIN==="'
    cat "$WORK/guest_cmds.txt"
    echo '/bin/sh /cgsh.sh'
    echo '/bin/sh /cgsh2.sh'
    echo '/bin/sh /cgut.sh'
    echo '/bin/sh /cgut2.sh'
    echo '/bin/sh /cghi.sh'
    echo 'echo "===CONF_GUEST_END==="'
} > "$WORK/cg.sh"

cat > "$WORK/profile" <<'PROF'
PATH=/usr/bin:/bin
export PATH
HOME=/
export HOME
/etc/mount /dev/hd0e /usr >/dev/null 2>&1
exec /bin/sh /cg.sh < /dev/sr0 > /dev/sr0 2>&1
PROF

IMGCOPY="$WORK/test.img"
cp "$IMAGE" "$IMGCOPY"
while read -r bin id cat; do
    "$V7FS" put "$IMGCOPY" e "$WORK/$bin" "/bin/$bin" 0755 >/dev/null
done < "$WORK/compiled.txt"
"$V7FS" put "$IMGCOPY" a "$WORK/cg.sh" /cg.sh 0755 >/dev/null
"$V7FS" put "$IMGCOPY" a tests/conformance/guest/shell_posix.sh /cgsh.sh 0755 >/dev/null
"$V7FS" put "$IMGCOPY" a tests/conformance/guest/shell_posix_more.sh /cgsh2.sh 0755 >/dev/null
"$V7FS" put "$IMGCOPY" a tests/conformance/guest/utilities.sh /cgut.sh 0755 >/dev/null
"$V7FS" put "$IMGCOPY" a tests/conformance/guest/utilities_more.sh /cgut2.sh 0755 >/dev/null
"$V7FS" put "$IMGCOPY" a tests/conformance/guest/historical.sh /cghi.sh 0755 >/dev/null
"$V7FS" put "$IMGCOPY" a "$WORK/profile" /.profile 0755 >/dev/null
"$V7FS" mknod "$IMGCOPY" a /dev/sr0 020666 3 0 >/dev/null

"$QBIN" -M pc -m 1024 -rtc base=utc \
    -drive "file=$IMGCOPY,format=raw,media=disk" \
    -nic none -vga std -display none -serial stdio -monitor none \
    > "$JOURNAL" 2>&1 &
QPID=$!
waited=0
while [ "$waited" -lt "$RUN_TIMEOUT" ]; do
    if grep -q '===CONF_GUEST_END===' "$JOURNAL" 2>/dev/null; then
        break
    fi
    if ! kill -0 "$QPID" 2>/dev/null; then
        break
    fi
    sleep 1
    waited=$((waited + 1))
done
kill "$QPID" 2>/dev/null || true
wait "$QPID" 2>/dev/null || true

tr -d '\000' < "$JOURNAL" | tr -d '\r' > "$WORK/clean.log"

# Parse guest markers.
awk '
/^CONF_BEGIN / { cur = substr($0, 12); buf = ""; started = 1; next }
/^CONF_END / {
    if (started) {
        rest = substr($0, 10);
        code = rest;
        sub(/^[^ ]+ /, "", code);
        print "END\t" cur "\t" code "\t" buf;
        cur = ""; started = 0;
    }
    next
}
/^CONF_RESULT / {
    id = $2; st = $3;
    detail = $0;
    sub(/^CONF_RESULT [^ ]+ [^ ]+ ?/, "", detail);
    print "RES\t" id "\t" st "\t" detail;
    next
}
{ if (started && buf == "" && $0 ~ /^FAIL /) buf = $0 }
' "$WORK/clean.log" > "$WORK/parsed.tsv"

if ! grep -q '===CONF_GUEST_END===' "$WORK/clean.log"; then
    echo "warning: guest test script did not reach CONF_GUEST_END" >&2
fi

while read -r bin id cat; do
    line=$(awk -F '\t' -v id="$id" '$1=="END" && $2==id {print $3 "\t" $4; exit}' "$WORK/parsed.tsv")
    if [ -n "$line" ]; then
        code=${line%%	*}
        detail=${line#*	}
        if [ "$code" = "0" ]; then
            printf '%s\t%s\tPASS\tbinary exit 0\n' "$id" "$cat" >> "$TSV"
        else
            if [ -z "$detail" ]; then detail="binary exit $code"; fi
            printf '%s\t%s\tFAIL\t%s\n' "$id" "$cat" "$detail" >> "$TSV"
        fi
    else
        printf '%s\t%s\tFAIL\tno guest result marker (crash or timeout)\n' "$id" "$cat" >> "$TSV"
    fi
done < "$WORK/compiled.txt"

awk -F '\t' '$1=="RES" { split($2, a, "."); printf "%s\t%s\t%s\t%s\n", $2, a[1], $3, $4 }' "$WORK/parsed.tsv" >> "$TSV"

# Shell/utility/historical tests declared in scripts but never executed.
for script in tests/conformance/guest/shell_posix.sh tests/conformance/guest/shell_posix_more.sh tests/conformance/guest/utilities.sh tests/conformance/guest/utilities_more.sh tests/conformance/guest/historical.sh; do
    grep -o 'CONF_RESULT [A-Za-z0-9_.]*' "$script" | awk '{print $2}' | sort -u | while read -r sid; do
        if ! grep -q "^${sid}	" "$TSV"; then
            catname=$(awk -F '\t' -v s="$sid" 'BEGIN{print s}' | cut -d. -f1)
            printf '%s\t%s\tNOT_RUN\tscript did not report a result\n' "$sid" "$catname" >> "$TSV"
        fi
    done
done

IMG_SHA=$(shasum -a 256 "$IMAGE" | awk '{print $1}')
COMMIT=$(git rev-parse HEAD 2>/dev/null || echo unknown)
QVER=$("$QBIN" --version 2>/dev/null | head -1 || echo unknown)
printf '{\n  "commit": "%s",\n  "image": "%s",\n  "image_sha256": "%s",\n  "qemu": "%s",\n  "target": "ReUnix IA-32 V7 guest (QEMU pc, 1024 MiB, headless serial)",\n  "suite": "tests/conformance (reunix-conformance-1)"\n}\n' \
    "$COMMIT" "${IMAGE#$ROOT_DIR/}" "$IMG_SHA" "$QVER" > "$WORK/meta.json"

python3 tests/conformance/runner/report.py \
    --tsv "$TSV" --meta "$WORK/meta.json" --out-dir "$OUT_DIR" \
    ${BASELINE:+--baseline "$BASELINE"}
