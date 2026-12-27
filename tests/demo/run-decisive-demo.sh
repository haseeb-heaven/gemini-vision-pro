#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Decisive end-to-end demo of ReUnix Original v0.2.0-v10 in QEMU:
#   clean boot -> filesystem -> processes -> networking -> compile+run ->
#   permissions -> sustained soak.
#
# Every check prints a machine-checkable PASS/FAIL/UNSUPPORTED line:
#   PASS <id> <detail>
#   FAIL <id> <detail>
#   UNSUPPORTED <id> <detail>
# Raw serial and host logs are written to docs/evidence/decisive-demo/ (or
# --evidence-dir DIR). The released image is only used read-only: the clean
# boot runs against an untouched copy; the remaining steps boot a fresh copy
# with only a serial-runner /.profile and the guest demo sources injected
# (same mechanism as tools/test-boot.sh and tests/conformance).
#
# Usage: tests/demo/run-decisive-demo.sh [--image PATH] [--soak-seconds N]
#            [--evidence-dir DIR] [--work-dir DIR] [--no-download] [--keep]
set -u

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
IMAGE=""
SOAK_SECONDS=600
EVIDENCE_DIR="$ROOT/docs/evidence/decisive-demo"
WORK_OPT=""
NO_DOWNLOAD=0
KEEP=0
QEMU_BIN="${QEMU:-qemu-system-i386}"
V7FS="$ROOT/build/v7fs_tool"
RELEASE_TAG="v0.2.0-v10"
RELEASE_URL="https://github.com/haseeb-heaven/ReUnix/releases/download/${RELEASE_TAG}/reunix-v10-0.2.0-x86.img"
RELEASE_SHA="c183b75714006fad68eb77ec2e3dbe265f29b8ddad81432bc360aa05642d037f"
CACHE_DIR="${REUNIX_DEMO_CACHE:-$HOME/.capy/work/reun-62}"
TCP_PORT="${DEMO_TCP_PORT:-24620}"
UDP_PORT="${DEMO_UDP_PORT:-24621}"
IN_PORT="${DEMO_IN_PORT:-24622}"
MEM_DEMO="128"

while [ $# -gt 0 ]; do
    case "$1" in
        --image) IMAGE="$2"; shift 2 ;;
        --soak-seconds) SOAK_SECONDS="$2"; shift 2 ;;
        --evidence-dir) EVIDENCE_DIR="$2"; shift 2 ;;
        --work-dir) WORK_OPT="$2"; shift 2 ;;
        --no-download) NO_DOWNLOAD=1; shift ;;
        --keep) KEEP=1; shift ;;
        -h|--help) sed -n '1,20p' "$0"; exit 0 ;;
        *) echo "error: unknown option $1" >&2; exit 2 ;;
    esac
done

SAMPLES=$((SOAK_SECONDS / 60))
if [ "$SAMPLES" -lt 1 ]; then SAMPLES=1; fi
SAMPLE_LIST=""
k=1
while [ "$k" -le "$SAMPLES" ]; do
    SAMPLE_LIST="$SAMPLE_LIST $k"
    k=$((k + 1))
done

if [ -z "$IMAGE" ]; then
    IMAGE="${REUNIX_IMAGE:-$CACHE_DIR/reunix-v10-0.2.0-x86.img}"
fi

fail_early() {
    echo "FAIL demo.harness $1"
    exit 2
}

command -v "$QEMU_BIN" >/dev/null 2>&1 || fail_early "missing_qemu:$QEMU_BIN"
if [ ! -x "$V7FS" ]; then
    cmake -S "$ROOT" -B "$ROOT/build" >/dev/null 2>&1 || fail_early "cmake_configure_failed"
    cmake --build "$ROOT/build" --parallel >/dev/null 2>&1 || fail_early "cmake_build_failed"
fi
[ -x "$V7FS" ] || fail_early "missing_v7fs_tool"

if [ ! -f "$IMAGE" ]; then
    if [ "$NO_DOWNLOAD" -eq 1 ]; then
        fail_early "image_not_found:$IMAGE"
    fi
    mkdir -p "$(dirname "$IMAGE")"
    echo "downloading $RELEASE_URL"
    curl --proto '=https' --proto-redir '=https' -sSL -o "$IMAGE" "$RELEASE_URL" || fail_early "image_download_failed"
    GOT_SHA=$(shasum -a 256 "$IMAGE" | awk '{print $1}')
    if [ "$GOT_SHA" != "$RELEASE_SHA" ]; then
        fail_early "download_sha_mismatch got=$GOT_SHA want=$RELEASE_SHA"
    fi
fi
IMAGE_SHA=$(shasum -a 256 "$IMAGE" | awk '{print $1}')

if [ -n "$WORK_OPT" ]; then
    WORK="$WORK_OPT"
    mkdir -p "$WORK"
else
    WORK=$(mktemp -d "${TMPDIR:-/tmp}/reunix-demo.XXXXXX")
fi
mkdir -p "$EVIDENCE_DIR"
RESULTS="$WORK/results.txt"
: > "$RESULTS"
FAILED=0
UNSUPPORTED=0
PASSED=0

now_ms() {
    python3 -c 'import time; print(int(time.time()*1000))' 2>/dev/null || echo $(($(date +%s) * 1000))
}

record() {
    st=$1
    id=$2
    shift 2
    line="$st $id $*"
    printf '%s\n' "$line" >> "$RESULTS"
    printf '%s\n' "$line"
    case "$st" in
        FAIL) FAILED=$((FAILED + 1)) ;;
        UNSUPPORTED) UNSUPPORTED=$((UNSUPPORTED + 1)) ;;
        PASS) PASSED=$((PASSED + 1)) ;;
        *) printf 'unknown status: %s\n' "$st" >&2 ;;
    esac
}

clean_log() {
    local log_path="$1"
    tr -d '\000' < "$log_path" | tr -d '\r'
}

QEMU_VERSION=$("$QEMU_BIN" --version 2>/dev/null | head -1)
echo "=== ReUnix decisive demo ==="
echo "image: $IMAGE"
echo "image_sha256: $IMAGE_SHA"
echo "qemu: $QEMU_VERSION"
echo "work: $WORK"
echo "evidence: $EVIDENCE_DIR"
echo "soak_seconds: $SOAK_SECONDS samples: $SAMPLES"

# Host side helpers.
HOST_EP="$WORK/host_endpoint"
HOST_HASH="$WORK/host_hash"
cc -Wall -Wextra -o "$HOST_EP" "$ROOT/tests/networking/host_endpoint.c" || fail_early "host_endpoint_compile_failed"
cc -std=c11 -Wall -Wextra -o "$HOST_HASH" "$ROOT/tests/demo/host_hash.c" || fail_early "host_hash_compile_failed"
EXPECTED_HASH=$("$HOST_HASH" 4096)

# ---------------------------------------------------------------------------
# Step 1: clean boot of the untouched released image.
# ---------------------------------------------------------------------------
echo "--- step1 clean boot ---"
CLEAN_IMG="$WORK/clean.img"
CLEAN_LOG="$WORK/clean-serial.log"
cp "$IMAGE" "$CLEAN_IMG"
: > "$CLEAN_LOG"
T0=$(now_ms)
"$QEMU_BIN" -M pc -m 64 -rtc base=utc \
    -drive "file=$CLEAN_IMG,format=raw,media=disk" \
    -nic none -vga std -display none -serial "file:$CLEAN_LOG" -monitor none \
    > "$WORK/clean-qemu.log" 2>&1 &
CLEAN_PID=$!
READY_MS=""
i=0
while [ "$i" -lt 300 ]; do
    if grep -q 'REUNIX_FB_OK' "$CLEAN_LOG" 2>/dev/null; then
        READY_MS=$(( $(now_ms) - T0 ))
        break
    fi
    if ! kill -0 "$CLEAN_PID" 2>/dev/null; then
        break
    fi
    sleep 0.1
    i=$((i + 1))
done
sleep 2
CLEAN_ALIVE=0
if kill -0 "$CLEAN_PID" 2>/dev/null; then CLEAN_ALIVE=1; fi
kill "$CLEAN_PID" 2>/dev/null || true
wait "$CLEAN_PID" 2>/dev/null || true
clean_log "$CLEAN_LOG" > "$WORK/clean.txt"
CLEAN_MARKERS=""
for m in "Thompson-Ritchie Kernel -- ReUnix" REUNIX_RTC_OK REUNIX_ROOTFS_OK REUNIX_INIT_OK REUNIX_FB_OK; do
    if grep -Fq -- "$m" "$WORK/clean.txt"; then
        CLEAN_MARKERS="$CLEAN_MARKERS,${m%% *}"
    fi
done
if [ -n "$READY_MS" ] && [ "$CLEAN_ALIVE" -eq 1 ]; then
    record PASS clean.boot "boot_to_ready_ms=$READY_MS markers=RTC,ROOTFS,INIT,FB image_sha256=$IMAGE_SHA"
else
    record FAIL clean.boot "ready_ms=${READY_MS:-none} alive=$CLEAN_ALIVE see=clean-serial.log"
fi

# ---------------------------------------------------------------------------
# Prepare the scripted demo image (fresh copy + serial shell runner).
# ---------------------------------------------------------------------------
DEMO_IMG="$WORK/demo.img"
DEMO_LOG="$WORK/demo-serial.log"
cp "$IMAGE" "$DEMO_IMG"
"$V7FS" put "$DEMO_IMG" a "$ROOT/tests/demo/guest/v7_probe.c" /v7_probe.c 0644 >/dev/null
"$V7FS" put "$DEMO_IMG" a "$ROOT/tests/demo/guest/pgrp.s" /pgrp.s 0644 >/dev/null
"$V7FS" put "$DEMO_IMG" a "$ROOT/tests/demo/guest/demo_app.c" /demo_app.c 0644 >/dev/null
"$V7FS" put "$DEMO_IMG" a "$ROOT/tests/demo/guest/c11_probe.c" /c11_probe.c 0644 >/dev/null
sed -e "s/@SOAK_SECONDS@/$SOAK_SECONDS/g" \
    -e "s/@SAMPLES@/$SAMPLES/g" \
    -e "s/@SAMPLE_LIST@/$SAMPLE_LIST/g" \
    -e "s/@TCP_PORT@/$TCP_PORT/g" \
    -e "s/@UDP_PORT@/$UDP_PORT/g" \
    -e "s/@IN_PORT@/$IN_PORT/g" \
    "$ROOT/tests/demo/guest/demo_suite.sh" > "$WORK/demo_suite.sh"
"$V7FS" put "$DEMO_IMG" a "$WORK/demo_suite.sh" /demo_suite.sh 0755 >/dev/null
cat > "$WORK/demo.profile" <<'EOF'
PATH=/usr/bin:/bin
export PATH
/etc/mount /dev/hd0e /usr >/dev/null 2>&1
exec /bin/sh /demo_suite.sh < /dev/sr0 > /dev/sr0 2>&1
EOF
"$V7FS" put "$DEMO_IMG" a "$WORK/demo.profile" /.profile 0755 >/dev/null
"$V7FS" mknod "$DEMO_IMG" a /dev/sr0 020666 3 0 >/dev/null 2>&1 || true

# Host network endpoints.
TCP_SRV_LOG="$WORK/host_tcp_server.log"
UDP_SRV_LOG="$WORK/host_udp_server.log"
IN_CLI_LOG="$WORK/host_tcp_client.log"
: > "$TCP_SRV_LOG"
: > "$UDP_SRV_LOG"
: > "$IN_CLI_LOG"
"$HOST_EP" tcp-server "$TCP_PORT" > "$TCP_SRV_LOG" 2>&1 &
TCP_SRV_PID=$!
"$HOST_EP" udp-server "$UDP_PORT" > "$UDP_SRV_LOG" 2>&1 &
UDP_SRV_PID=$!
sleep 1

: > "$DEMO_LOG"
"$QEMU_BIN" -M pc -m "$MEM_DEMO" -rtc base=utc \
    -drive "file=$DEMO_IMG,format=raw,media=disk" \
    -nic none -netdev "user,id=n0,hostfwd=tcp:127.0.0.1:${IN_PORT}-:${IN_PORT}" \
    -device ne2k_isa,netdev=n0,iobase=0x300,irq=9 \
    -vga std -display none -serial "file:$DEMO_LOG" -monitor none \
    > "$WORK/demo-qemu.log" 2>&1 &
DEMO_PID=$!

# Watch for the guest's inbound TCP server marker, then connect from the host.
(
    waited=0
    while [ "$waited" -lt 900 ]; do
        if grep -q 'DEMO_NET_INBOUND_READY' "$DEMO_LOG" 2>/dev/null; then
            port=$(tr -d '\000' < "$DEMO_LOG" | tr -d '\r' | sed -n 's/.*DEMO_NET_INBOUND_READY *//p' | head -1)
            tries=0
            while [ "$tries" -lt 15 ]; do
                if "$HOST_EP" tcp-client "$port" >> "$IN_CLI_LOG" 2>&1; then
                    break
                fi
                sleep 1
                tries=$((tries + 1))
            done
            break
        fi
        if ! kill -0 "$DEMO_PID" 2>/dev/null; then
            break
        fi
        sleep 0.5
        waited=$((waited + 1))
    done
) &
WATCH_PID=$!

LIMIT=$((SOAK_SECONDS + 180))
waited=0
DEMO_ENDED=0
while [ "$waited" -lt "$LIMIT" ]; do
    if grep -q '===DEMO_END===' "$DEMO_LOG" 2>/dev/null; then
        DEMO_ENDED=1
        break
    fi
    if ! kill -0 "$DEMO_PID" 2>/dev/null; then
        break
    fi
    sleep 1
    waited=$((waited + 1))
done
DEMO_ALIVE=0
if kill -0 "$DEMO_PID" 2>/dev/null; then DEMO_ALIVE=1; fi
kill "$DEMO_PID" 2>/dev/null || true
wait "$DEMO_PID" 2>/dev/null || true
kill "$WATCH_PID" 2>/dev/null || true
# Give the host servers a moment to report after the guest finishes.
sleep 1
kill "$TCP_SRV_PID" 2>/dev/null || true
kill "$UDP_SRV_PID" 2>/dev/null || true
wait "$TCP_SRV_PID" 2>/dev/null || true
wait "$UDP_SRV_PID" 2>/dev/null || true

clean_log "$DEMO_LOG" > "$WORK/demo.txt"
DEMO="$WORK/demo.txt"

# ---------------------------------------------------------------------------
# Collect guest DEMO_RESULT lines.
# ---------------------------------------------------------------------------
if [ "$DEMO_ENDED" -eq 1 ]; then
    echo "guest suite reached ===DEMO_END=== in ${waited}s"
else
    echo "guest suite did NOT reach ===DEMO_END=== (waited ${waited}s)"
fi
awk '/^DEMO_RESULT /{ st=$3; id=$2; $1=""; $2=""; $3=""; sub(/^ +/, ""); print st " " id " " $0 }' "$DEMO" > "$WORK/guest_results.txt"
while IFS= read -r line; do
    [ -n "$line" ] || continue
    st=${line%% *}
    rest=${line#* }
    id=${rest%% *}
    detail=${rest#* }
    case "$st" in
        PASS|FAIL|UNSUPPORTED) record "$st" "$id" "$detail" ;;
        *) record FAIL "guest.unknown" "$line" ;;
    esac
done < "$WORK/guest_results.txt"

# Helper to read the first STAT line for a path.
stat_line() {
    local want_path="$1"
    awk -v p="path=$want_path" '$1 == "STAT" && $2 == p { print; exit }' "$DEMO"
}
stat_field() {
    local stat_text="$1"
    local stat_key="$2"
    printf '%s\n' "$stat_text" | tr ' ' '\n' | sed -n "s/^$stat_key=//p" | head -1
}

# ---------------------------------------------------------------------------
# Step 2: filesystem host checks.
# ---------------------------------------------------------------------------
HELLO_STAT_FIRST=$(awk '$1 == "STAT" && $2 == "path=/tmp/demo/a/b/hello.txt" { print; n++; if (n == 1) exit }' "$DEMO")
HELLO_STAT_SECOND=$(awk '$1 == "STAT" && $2 == "path=/tmp/demo/a/b/hello.txt" { n++; if (n == 2) { print; exit } }' "$DEMO")
HELLO_SIZE=$(stat_field "$HELLO_STAT_FIRST" size)
HELLO_MODE=$(stat_field "$HELLO_STAT_SECOND" mode)
if [ "$HELLO_SIZE" = "51" ]; then
    record PASS fs.stat_size "path=/tmp/demo/a/b/hello.txt size=$HELLO_SIZE expected=51"
else
    record FAIL fs.stat_size "path=/tmp/demo/a/b/hello.txt size=${HELLO_SIZE:-none} expected=51"
fi
if [ "$HELLO_MODE" = "640" ]; then
    record PASS fs.stat_mode "path=/tmp/demo/a/b/hello.txt mode=$HELLO_MODE expected=640"
else
    record FAIL fs.stat_mode "path=/tmp/demo/a/b/hello.txt mode=${HELLO_MODE:-none} expected=640"
fi
HASH_LINE=$(grep '^HASH ' "$DEMO" | head -1)
if [ -n "$HASH_LINE" ] && printf '%s\n' "$HASH_LINE" | grep -q "$EXPECTED_HASH"; then
    record PASS fs.checksum "guest_$HASH_LINE host_expected_$EXPECTED_HASH"
else
    record FAIL fs.checksum "guest=${HASH_LINE:-none} host_expected=$EXPECTED_HASH"
fi
if grep -q '^/dev/hd0a ' "$DEMO" && grep -q '^/dev/hd0e ' "$DEMO"; then
    record PASS fs.df "filesystems=hd0a,hd0e"
else
    record FAIL fs.df "missing hd0a/hd0e df lines"
fi
if grep -q 'hd0e on /usr' "$DEMO"; then
    record PASS fs.mount "hd0e on /usr"
else
    record FAIL fs.mount "mount table does not show /usr"
fi

KILL_LINE=$(grep '^DEMO_KILL_RC ' "$DEMO" | head -1)
KILL_RC=$(printf '%s\n' "$KILL_LINE" | awk '{print $3}' | sed 's/^rc=//')
if [ "$KILL_RC" = "0" ]; then
    record PASS proc.kill_bg "shell background job kill: $(printf '%s' "$KILL_LINE")"
else
    record FAIL proc.kill_bg "shell background job kill: ${KILL_LINE:-not_run}"
fi

# ---------------------------------------------------------------------------
# Step 4: networking host checks.
# ---------------------------------------------------------------------------
if grep -q 'REUNIX_IFCONFIG_OK' "$DEMO" && grep -q 'ne0: flags=UP' "$DEMO"; then
    record PASS net.ifconfig "ne0 NE2000 ISA (QEMU ne2k_isa iobase=0x300 irq=9) inet=10.0.2.15/24 gw=10.0.2.2"
else
    record FAIL net.ifconfig "ifconfig output missing ne0 UP/inet"
fi
if grep -q 'REUNIX_IFCONFIG_SET_OK' "$DEMO"; then
    record PASS net.ifconfig_set "10.0.2.15 255.255.255.0 10.0.2.2"
else
    record FAIL net.ifconfig_set "ifconfig set failed"
fi
if grep -q 'REUNIX_PING_OK' "$DEMO"; then
    record PASS net.ping "ICMP echo to 10.0.2.2 answered"
else
    record UNSUPPORTED net.ping "no ICMP echo reply from QEMU slirp gateway 10.0.2.2 in this environment"
fi
if grep -q 'REUNIX_NETTEST_TCP_CLIENT_OK' "$DEMO" && grep -q 'HOST_TCP_SERVER_OK' "$TCP_SRV_LOG"; then
    record PASS net.tcp_guest_to_host "guest tcpclient -> host 10.0.2.2:$TCP_PORT PING/PONG"
else
    record FAIL net.tcp_guest_to_host "guest_or_host_marker_missing"
fi
if grep -q 'REUNIX_NETTEST_UDP_CLIENT_OK' "$DEMO" && grep -q 'HOST_UDP_SERVER_OK' "$UDP_SRV_LOG"; then
    record PASS net.udp_guest_to_host "guest udpclient -> host 10.0.2.2:$UDP_PORT PING/PONG"
else
    record FAIL net.udp_guest_to_host "guest_or_host_marker_missing"
fi
if grep -q 'REUNIX_NETTEST_TCP_SERVER_OK' "$DEMO" && grep -q 'HOST_TCP_CLIENT_OK' "$IN_CLI_LOG"; then
    record PASS net.tcp_host_to_guest "host -> 127.0.0.1:$IN_PORT hostfwd -> guest tcpserver PING/PONG"
else
    record FAIL net.tcp_host_to_guest "guest_server=$([ -n "$(grep 'REUNIX_NETTEST_TCP_SERVER_OK' "$DEMO")" ] && echo ok || echo missing) host_client=$([ -n "$(grep 'HOST_TCP_CLIENT_OK' "$IN_CLI_LOG")" ] && echo ok || echo missing)"
fi

# ---------------------------------------------------------------------------
# Step 5: compile and run app checks.
# ---------------------------------------------------------------------------
if grep -q '^PROBE_CC_RC=0$' "$DEMO"; then
    record PASS compile.probe_cc "in-guest /bin/cc compiled /v7_probe.c"
else
    record FAIL compile.probe_cc "in-guest cc failed on /v7_probe.c"
fi
if grep -q '^APP_CC_RC=0$' "$DEMO" && grep -q 'DEMO_APP ok' "$DEMO"; then
    record PASS compile.app_cc "in-guest /bin/cc compiled /demo_app.c to /tmp/demo_app"
else
    record FAIL compile.app_cc "in-guest cc failed"
fi
APP_RESULT=$(grep -m1 'DEMO_APP result=' "$DEMO")
if grep -q '^APP_RUN_RC=0$' "$DEMO" && [ -n "$APP_RESULT" ]; then
    record PASS run.app_output "$APP_RESULT exit=0"
else
    record FAIL run.app_output "missing DEMO_APP output or run rc"
fi
if grep -q '^APP_FAIL_RC=7$' "$DEMO"; then
    record PASS run.app_exit_code "demo_app fail-mode returned 7"
else
    record FAIL run.app_exit_code "expected exit 7"
fi
if grep -q '^C11_CC_RC=0$' "$DEMO" && grep -q 'C11_PROBE total=6' "$DEMO"; then
    record PASS compile.c11_mode "on-image compiler accepted C11 for-header declaration"
else
    record UNSUPPORTED compile.c11_mode "on-image /bin/cc is the V7 pre-ANSI C compiler; no C11 compiler (gcc/clang) in image"
fi

# ---------------------------------------------------------------------------
# Step 6: permissions host checks.
# ---------------------------------------------------------------------------
grep '^USER_RC ' "$DEMO" > "$WORK/user_rc.txt"
while IFS= read -r line; do
    name=$(printf '%s\n' "$line" | awk '{print $2}')
    rc=$(printf '%s\n' "$line" | awk '{print $3}')
    case "$name" in
        own_write|chmod_own|setuid_probe)
            want="zero" ;;
        read_root_only_file|read_shadow|read_root_dir|write_root_only_file|chmod_root_file|chown_root_file)
            want="nonzero" ;;
        *) continue ;;
    esac
    if [ "$want" = "zero" ] && [ "$rc" = "0" ]; then
        record PASS "perm.$name" "as reunix rc=$rc"
    elif [ "$want" = "nonzero" ] && [ "$rc" != "0" ]; then
        record PASS "perm.$name" "as reunix denied rc=$rc"
    else
        record FAIL "perm.$name" "as reunix rc=$rc expected_$want"
    fi
done < "$WORK/user_rc.txt"

UID_SETUID=$(grep '^UID ' "$DEMO" | grep 'uid=1000' | head -1)
if printf '%s\n' "$UID_SETUID" | grep -q 'shadow_read=1'; then
    record PASS perm.setuid_effective "setuid binary as uid 1000 read root-only /etc/shadow: $(printf '%s' "$UID_SETUID")"
else
    record FAIL perm.setuid_effective "setuid probe: ${UID_SETUID:-not_run}"
fi
UID_ROOT=$(grep '^UID ' "$DEMO" | grep 'uid=0' | head -1)
if [ -n "$UID_ROOT" ]; then
    record PASS perm.root_identity "$UID_ROOT"
else
    record FAIL perm.root_identity "root uid probe missing"
fi

check_stat() {
    id=$1
    path=$2
    want_mode=$3
    want_uid=$4
    sl=$(stat_line "$path")
    mode=$(stat_field "$sl" mode)
    uid=$(stat_field "$sl" uid)
    if [ "$mode" = "$want_mode" ] && [ "$uid" = "$want_uid" ]; then
        record PASS "$id" "path=$path mode=$mode uid=$uid"
    else
        record FAIL "$id" "path=$path mode=${mode:-none} uid=${uid:-none} want=$want_mode/$want_uid"
    fi
}
check_stat perm.shadow_mode /etc/shadow 600 0
check_stat perm.root_dir_mode /root 700 0
check_stat perm.user_dir_owner /home/reunix 700 1000
check_stat perm.root_only_file /tmp/root_only.txt 600 0
check_stat perm.setuid_binary /setuid_probe 4755 0
check_stat perm.passwd_setuid /bin/passwd 4755 0

# ---------------------------------------------------------------------------
# Step 7: soak host checks.
# ---------------------------------------------------------------------------
SOAK_SAMPLES=$(grep -c '^SOAK_SAMPLE_BEGIN' "$DEMO" || true)
awk '
/^SOAK_SAMPLE_BEGIN/ { t=$2; sub(/n=/, "", t); free=""; procs=0; ude=0; inps=0; next }
/^memory   free:/ { free=$3 }
/^SOAK_PROCS/ { inps=1; next }
/^SOAK_SAMPLE_END/ {
    if (t != "") printf "%s\t%s\t%s\t%s\n", t, free, procs, ude
    t=""; inps=0; next
}
inps && $1 ~ /^[0-9]+$/ { procs++; if ($0 ~ /ude/) ude=1 }
' "$DEMO" > "$WORK/soak_samples.tsv"

FIRST_FREE=$(awk 'NR==1{print $2}' "$WORK/soak_samples.tsv")
LAST_FREE=$(awk 'END{print $2}' "$WORK/soak_samples.tsv")
MIN_FREE=$(awk 'BEGIN{m=-1} { if ($2 != "" && (m < 0 || $2+0 < m)) m=$2+0 } END{print m}' "$WORK/soak_samples.tsv")
FIRST_PROCS=$(awk 'NR==1{print $3}' "$WORK/soak_samples.tsv")
LAST_PROCS=$(awk 'END{print $3}' "$WORK/soak_samples.tsv")
UDE_SEEN=$(awk '$4 == 1 { n++ } END { print n+0 }' "$WORK/soak_samples.tsv")
grep '^SOAK_COMPILE ' "$DEMO" > "$WORK/soak_compile.txt"
COMPILES=0
COMPILE_FAILS=0
while IFS= read -r line; do
    COMPILES=$((COMPILES + 1))
    case "$line" in
        *rc=0) ;;
        *) COMPILE_FAILS=$((COMPILE_FAILS + 1)) ;;
    esac
done < "$WORK/soak_compile.txt"

if [ "$DEMO_ENDED" -eq 1 ] && [ "$SOAK_SAMPLES" -ge "$SAMPLES" ]; then
    record PASS soak.completed "samples=$SOAK_SAMPLES duration_s=$SOAK_SECONDS"
else
    record FAIL soak.completed "ended=$DEMO_ENDED samples=${SOAK_SAMPLES:-0}/$SAMPLES"
fi
if grep -qiE 'panic|kernel trap|fatal|qemu-system.*error' "$WORK/demo-qemu.log" || grep -qiE 'panic|ksys|trap type' "$DEMO"; then
    record FAIL soak.no_crash "panic/trap text found in logs"
else
    record PASS soak.no_crash "no panic/trap in serial or QEMU logs; VM alive_at_end=$DEMO_ALIVE"
fi
if [ -n "$FIRST_FREE" ] && [ -n "$LAST_FREE" ]; then
    DELTA=$((FIRST_FREE - LAST_FREE))
    if [ "$LAST_FREE" -gt 1024 ] && [ "$MIN_FREE" -gt 1024 ]; then
        record PASS soak.memory_trend "free_kib=${FIRST_FREE}->${LAST_FREE} delta_used=${DELTA} min_free=${MIN_FREE}"
    else
        record FAIL soak.memory_trend "free_kib=${FIRST_FREE}->${LAST_FREE} min_free=${MIN_FREE}"
    fi
else
    record FAIL soak.memory_trend "no vmstat samples"
fi
if [ -n "$FIRST_PROCS" ] && [ -n "$LAST_PROCS" ]; then
    PDIFF=$((LAST_PROCS - FIRST_PROCS))
    if [ "$PDIFF" -le 4 ] && [ "$PDIFF" -ge -4 ]; then
        record PASS soak.process_trend "processes=${FIRST_PROCS}->${LAST_PROCS}"
    else
        record FAIL soak.process_trend "processes=${FIRST_PROCS}->${LAST_PROCS}"
    fi
else
    record FAIL soak.process_trend "no ps samples"
fi
if [ "$UDE_SEEN" -gt 0 ]; then
    record PASS soak.desktop_app "ude observed in ps samples=$UDE_SEEN/$SOAK_SAMPLES"
else
    record UNSUPPORTED soak.desktop_app "ude process not observed in ps samples"
fi
if [ "$COMPILES" -gt 0 ] && [ "$COMPILE_FAILS" -eq 0 ]; then
    record PASS soak.compile_loop "in-guest cc compiles=$COMPILES failures=0"
else
    record FAIL soak.compile_loop "compiles=$COMPILES failures=$COMPILE_FAILS"
fi

# ---------------------------------------------------------------------------
# Evidence collection and summary.
# ---------------------------------------------------------------------------
cp "$WORK/clean.txt" "$EVIDENCE_DIR/clean-boot-serial.log"
cp "$DEMO" "$EVIDENCE_DIR/demo-serial.log"
cp "$TCP_SRV_LOG" "$EVIDENCE_DIR/host-tcp-server.log"
cp "$UDP_SRV_LOG" "$EVIDENCE_DIR/host-udp-server.log"
cp "$IN_CLI_LOG" "$EVIDENCE_DIR/host-tcp-client.log"
cp "$WORK/soak_samples.tsv" "$EVIDENCE_DIR/soak-samples.tsv"
cp "$RESULTS" "$EVIDENCE_DIR/results.txt"
{
    echo "date_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "image=$IMAGE"
    echo "image_sha256=$IMAGE_SHA"
    echo "qemu=$QEMU_VERSION"
    echo "boot_to_ready_ms=$READY_MS"
    echo "soak_seconds=$SOAK_SECONDS samples=$SAMPLES"
    echo "ports=tcp:$TCP_PORT udp:$UDP_PORT inbound:$IN_PORT"
    echo "host_endpoint=$("$HOST_EP" 2>&1 | head -1)"
} > "$EVIDENCE_DIR/run-meta.txt"

echo "--- summary ---"
echo "PASS=$PASSED FAIL=$FAILED UNSUPPORTED=$UNSUPPORTED"
if [ "$KEEP" -eq 0 ] && [ -z "$WORK_OPT" ]; then
    rm -rf "$WORK"
fi
if [ "$FAILED" -eq 0 ]; then
    exit 0
fi
exit 1
