#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Application integration tests for the ReUnix clean-room userland utilities.
# Runs the host-built commands as real applications would: regex filtering,
# text transforms, printf formatting and multi-stage pipelines.

set -eu

BIN_DIR="${1:-.}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

fail() {
    echo "FAIL apps-userland: $1" >&2
    exit 1
}

# --- grep: GNU/POSIX regex coverage -----------------------------------------
printf 'alpha\nbeta\n\ngamma\n' > "${TMP_DIR}/lines"
[ "$("${BIN_DIR}/grep" '' "${TMP_DIR}/lines" | wc -l | tr -d ' ')" = "4" ] || fail "grep empty pattern"
printf 'a\naa\naaa\naaaa\nb\n' > "${TMP_DIR}/reps"
[ "$("${BIN_DIR}/grep" -E '^a{2,3}$' "${TMP_DIR}/reps" | tr '\n' ',')" = "aa,aaa," ] || fail "grep ERE {m,n}"
[ "$("${BIN_DIR}/grep" '^a\{2\}$' "${TMP_DIR}/reps" | tr '\n' ',')" = "aa," ] || fail "grep BRE \\{m,n\\}"
[ "$("${BIN_DIR}/grep" -E '^a{2,}$' "${TMP_DIR}/reps" | wc -l | tr -d ' ')" = "3" ] || fail "grep ERE {m,}"
printf '9\nx\n_.\n' > "${TMP_DIR}/classes"
[ "$("${BIN_DIR}/grep" '[[:digit:]]' "${TMP_DIR}/classes" | tr '\n' ',')" = "9," ] || fail "grep POSIX class digit"
[ "$("${BIN_DIR}/grep" '[[:alpha:]]' "${TMP_DIR}/classes" | tr '\n' ',')" = "x," ] || fail "grep POSIX class alpha"
[ "$("${BIN_DIR}/grep" '[^[:digit:]]' "${TMP_DIR}/classes" | tr '\n' ',')" = "x,_.," ] || fail "grep negated POSIX class"
printf 'cat\nconcat\ncat_\n' > "${TMP_DIR}/words"
[ "$("${BIN_DIR}/grep" -w cat "${TMP_DIR}/words" | tr '\n' ',')" = "cat," ] || fail "grep -w"
[ "$("${BIN_DIR}/grep" -x cat "${TMP_DIR}/words" | tr '\n' ',')" = "cat," ] || fail "grep -x"
[ "$("${BIN_DIR}/grep" -F -w cat "${TMP_DIR}/words" | tr '\n' ',')" = "cat," ] || fail "grep -F -w"
[ "$("${BIN_DIR}/grep" -c a "${TMP_DIR}/reps")" = "4" ] || fail "grep -c"
[ "$("${BIN_DIR}/grep" -l a "${TMP_DIR}/reps")" = "${TMP_DIR}/reps" ] || fail "grep -l"
if "${BIN_DIR}/grep" zzz "${TMP_DIR}/reps" >/dev/null 2>&1; then fail "grep status no-match"; fi
if "${BIN_DIR}/grep" -q a "${TMP_DIR}/reps"; then :; else fail "grep -q"; fi

# --- printf: conversions, precision, widths, floats -------------------------
[ "$("${BIN_DIR}/printf" '%s %d\n' hello 42)" = "hello 42" ] || fail "printf basic"
[ "$("${BIN_DIR}/printf" '%05d|%-4s|%x\n' 42 ab 255)" = "00042|ab  |ff" ] || fail "printf flags"
[ "$("${BIN_DIR}/printf" '%.3s\n' abcdef)" = "abc" ] || fail "printf string precision"
[ "$("${BIN_DIR}/printf" '%*d\n' 5 42)" = "   42" ] || fail "printf width star"
[ "$("${BIN_DIR}/printf" '%.*s\n' 3 abcdef)" = "abc" ] || fail "printf precision star"
[ "$("${BIN_DIR}/printf" '%f\n' 2.5)" = "2.500000" ] || fail "printf %f"
[ "$("${BIN_DIR}/printf" '%.2f|%8.2f|%-6.1f|' 3.14159 2.5 7.25)" = "3.14|    2.50|7.2   |" ] || fail "printf float width/precision"
[ "$("${BIN_DIR}/printf" '%e\n' 12345.678)" = "1.234568e+04" ] || fail "printf %e"
[ "$("${BIN_DIR}/printf" '%g\n' 123.4500)" = "123.45" ] || fail "printf %g"
[ "$("${BIN_DIR}/printf" '%#x %#o\n' 255 8)" = "0xff 010" ] || fail "printf alternate form"
[ "$("${BIN_DIR}/printf" '%d\n' 0x10)" = "16" ] || fail "printf hex input"

# --- seq: two-operand range does not auto-decrement -------------------------
[ -z "$("${BIN_DIR}/seq" 5 1)" ] || fail "seq descending default increment"
[ "$("${BIN_DIR}/seq" 1 3 | tr '\n' ',')" = "1,2,3," ] || fail "seq ascending"
[ "$("${BIN_DIR}/seq" 5 -2 1 | tr '\n' ',')" = "5,3,1," ] || fail "seq explicit negative increment"

# --- tail: long lines are not truncated to the ring capacity ----------------
long_line="$(printf '%40000s' ' ' | tr ' ' 'x')"
[ "$(printf '%s\n' "${long_line}" | "${BIN_DIR}/tail" -n 1 | wc -c | tr -d ' ')" = "40001" ] || fail "tail long line"
printf 'first\nlast\n' > "${TMP_DIR}/tl"
[ "$("${BIN_DIR}/tail" -n 1 "${TMP_DIR}/tl")" = "last" ] || fail "tail -n 1"

# --- getconf: path query returns the configured value -----------------------
[ "$("${BIN_DIR}/getconf" PATH_MAX /)" = "256" ] || fail "getconf PATH_MAX path"
[ "$("${BIN_DIR}/getconf" _POSIX_PATH_MAX)" = "256" ] || fail "getconf _POSIX_PATH_MAX"

# --- strings: a printable run crossing a fread chunk boundary ---------------
{ printf '%4080s' 'A' | tr ' ' 'A'; printf 'BOUNDARY\000'; } > "${TMP_DIR}/strchunk.bin"
"${BIN_DIR}/strings" -n 4 "${TMP_DIR}/strchunk.bin" | grep -q 'ABOUNDARY$' || fail "strings chunk boundary"

# --- od: -c and -x modes render valid input ---------------------------------
printf 'AB\n' > "${TMP_DIR}/od"
"${BIN_DIR}/od" -x "${TMP_DIR}/od" | grep -q '41 42 0a' || fail "od -x"

# --- application pipeline: word frequency report ----------------------------
cat > "${TMP_DIR}/access.log" <<'EOF'
GET /index.html 200
GET /about.html 200
POST /login 302
GET /index.html 200
GET /missing 404
GET /index.html 200
EOF
freq="$("${BIN_DIR}/grep" -E '^(GET|POST) ' "${TMP_DIR}/access.log" \
    | "${BIN_DIR}/cut" -d' ' -f2 \
    | sort | uniq -c | sort -rn \
    | "${BIN_DIR}/head" -n 1 \
    | "${BIN_DIR}/expand" | sed 's/^ *//')"
[ "${freq}" = "3 /index.html" ] || fail "pipeline word frequency: [${freq}]"

printf 'one two\nthree four\n' > "${TMP_DIR}/in"
"${BIN_DIR}/xargs" -n 2 "${BIN_DIR}/printf" '<%s %s>\n' < "${TMP_DIR}/in" > "${TMP_DIR}/out"
[ "$(cat "${TMP_DIR}/out" | tr '\n' ' ')" = "<one two> <three four> " ] || fail "xargs + printf application"

echo "PASS apps-userland"
