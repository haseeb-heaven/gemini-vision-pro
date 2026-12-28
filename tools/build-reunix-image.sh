#!/bin/sh
# ReUnix project code; not part of original AT&T / Bell Labs Unix.
# Assemble the bootable IA-32 ReUnix AT&T True Unix disk image -> build-x86/reunix-<version>-x86.img.

set -eu

LC_ALL=C
TZ=UTC
export LC_ALL TZ

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VERSION_STR="$(tr -d '[:space:]' < "${ROOT_DIR}/VERSION")"
VERSION_NUM="$(printf '%s' "${VERSION_STR}" | sed -n '1s/-[^-]*$//p')"
ARTIFACT_ID="${VERSION_NUM}"
case "${VERSION_STR}" in
    *-v[0-9]*) ARTIFACT_ID="${VERSION_STR##*-}-${VERSION_NUM}" ;;
    *) ;;
esac
OUT_DIR="${ROOT_DIR}/build-x86"
MATERIALS_DIR="${REUNIX_MATERIALS:-${ROOT_DIR}/reunix-materials}"
BASE_IMG="${MATERIALS_DIR}/extracted/v7x86-vm/v7x86-0.8a-vm/hd0.img"
BOOT_SRC="${MATERIALS_DIR}/extracted/v7x86-source/source-tree/boot"
OUT_IMG="${OUT_DIR}/reunix-${ARTIFACT_ID}-x86.img"
V7FS_TOOL="${ROOT_DIR}/build/v7fs_tool"

if ! sh "${ROOT_DIR}/tools/verify-inputs.sh" --materials "${MATERIALS_DIR}" --scope image --quiet; then
    echo "Pinned build inputs are missing or do not match tools/inputs.manifest." >&2
    echo "Fetch and stage them with:" >&2
    echo "  sh tools/fetch-reunix-inputs.sh --materials \"${MATERIALS_DIR}\"" >&2
    exit 1
fi

if [ ! -f "${ROOT_DIR}/build/CMakeCache.txt" ]; then
    cmake -S "${ROOT_DIR}" -B "${ROOT_DIR}/build"
fi
cmake --build "${ROOT_DIR}/build" --parallel
"${ROOT_DIR}/tools/build-kernel.sh"
"${ROOT_DIR}/tools/build-v7-userland.sh"
"${ROOT_DIR}/tools/build-v10-userland.sh"
"${ROOT_DIR}/tools/build-ude.sh"

mkdir -p "${OUT_DIR}"
cp "${BASE_IMG}" "${OUT_IMG}"

# Keep the untouched historical Research Unix V7 Bourne shell as /bin/sh.
# Install the ReUnix POSIX shell as separate commands.
"${V7FS_TOOL}" put "${OUT_IMG}" a "${OUT_DIR}/posixsh" /bin/posixsh 0755
"${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/posixsh" /bin/posix-sh 0755

# Install C11-modernized ReUnix AT&T True Unix kernel and auto-booting /boot loader.
"${V7FS_TOOL}" put "${OUT_IMG}" a "${OUT_DIR}/unix" /unix 0755
rm -f "${OUT_DIR}/boot"
cp "${BOOT_SRC}" "${OUT_DIR}/boot"
chmod 644 "${OUT_DIR}/boot"
# Replace getchar()'s int 0x16 wait at 0x31 with mov $0x000a,%ax; ret for hands-free boot.
printf '\270\012\000\303' | dd of="${OUT_DIR}/boot" bs=1 seek=49 conv=notrunc 2>/dev/null
"${V7FS_TOOL}" put "${OUT_IMG}" a "${OUT_DIR}/boot" /boot 0444

# Create character device nodes for framebuffer, mouse, and keyboard.
"${V7FS_TOOL}" mknod "${OUT_IMG}" a /dev/fb0 020600 8 0
"${V7FS_TOOL}" mknod "${OUT_IMG}" a /dev/mouse 020600 9 0
"${V7FS_TOOL}" mknod "${OUT_IMG}" a /dev/kbd 020600 10 0
"${V7FS_TOOL}" mknod "${OUT_IMG}" a /dev/null 020666 1 2
"${V7FS_TOOL}" mknod "${OUT_IMG}" a /dev/ptym0 020666 11 0
"${V7FS_TOOL}" mknod "${OUT_IMG}" a /dev/ptym1 020666 11 1
"${V7FS_TOOL}" mknod "${OUT_IMG}" a /dev/ptym2 020666 11 2
"${V7FS_TOOL}" mknod "${OUT_IMG}" a /dev/ptym3 020666 11 3
"${V7FS_TOOL}" mknod "${OUT_IMG}" a /dev/ptys0 020666 11 4
"${V7FS_TOOL}" mknod "${OUT_IMG}" a /dev/ptys1 020666 11 5
"${V7FS_TOOL}" mknod "${OUT_IMG}" a /dev/ptys2 020666 11 6
"${V7FS_TOOL}" mknod "${OUT_IMG}" a /dev/ptys3 020666 11 7
"${V7FS_TOOL}" mknod "${OUT_IMG}" a /dev/pcaudio 020666 12 0
"${V7FS_TOOL}" mknod "${OUT_IMG}" a /dev/lp 020666 13 0

# Install userland utilities on partition e (/usr/bin/*).
"${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/ude" /bin/ude 0755
"${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/clear" /bin/clear 0755
"${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/uname" /bin/uname 0755
"${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/elfhello" /bin/elfhello 0755
"${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/mmaptest" /bin/mmaptest 0755
"${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/socktest" /bin/socktest 0755
"${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/polltest" /bin/polltest 0755
"${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/ptytest" /bin/ptytest 0755
"${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/dltest" /bin/dltest 0755
"${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/threadtest" /bin/threadtest 0755
"${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/dbus-daemon" /bin/dbus-daemon 0755
"${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/dbustest" /bin/dbustest 0755
"${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/upkg" /bin/upkg 0755
"${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/usvc" /bin/usvc 0755
for cmd in ulimit audioctl w5probe devmgr poweroff lpr lpq lprm lpd syslogd logger mountmgr netcfg ntpdate svctest; do
    "${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/${cmd}" "/bin/${cmd}" 0755
done
"${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/dyntest" /bin/dyntest 0755
"${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/Xorg" /bin/Xorg 0755
"${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/xwatch" /bin/xwatch 0755
if [ -x "${OUT_DIR}/sysroot/bin/i386-trueunix-cc" ]; then
    "${OUT_DIR}/sysroot/bin/i386-trueunix-cc" -Wall -o "${OUT_DIR}/x11wire" \
        "${ROOT_DIR}/os/user/cmd_x11wire.c"
    "${OUT_DIR}/sysroot/bin/i386-trueunix-cc" -Wall -o "${OUT_DIR}/x11test" \
        "${ROOT_DIR}/os/user/cmd_x11test.c" \
        $("${OUT_DIR}/sysroot/bin/i386-trueunix-pkg-config" --cflags --libs x11)
    "${OUT_DIR}/sysroot/bin/i386-trueunix-cc" -Wall -o "${OUT_DIR}/x11demo" \
        "${ROOT_DIR}/os/user/cmd_x11demo.c" \
        $("${OUT_DIR}/sysroot/bin/i386-trueunix-pkg-config" --cflags --libs x11)
    "${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/x11wire" /bin/x11wire 0755
    "${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/x11test" /bin/x11test 0755
    "${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/x11demo" /bin/x11demo 0755
fi
"${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/ld.so.1" /lib/ld.so.1 0755
"${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/libutest.so" /lib/libutest.so 0755
# Research Unix V10 userland commands built from the vendored upstream sources.
for v10cmd in "${OUT_DIR}"/v10-bin/*; do
    [ -f "${v10cmd}" ] || continue
    "${V7FS_TOOL}" put "${OUT_IMG}" e "${v10cmd}" "/bin/$(basename "${v10cmd}")" 0755
done

# ReUnix C11 utilities override V10 duplicates (POSIX options such as head -n).
for cmd in cut paste head tail fold expand unexpand fmt xargs dirname printenv strings seq printf id groups vmstat renice tput ps mk useradd userdel hoc cpio compress rmdir cat cp mv mkdir touch; do
    "${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/${cmd}" "/bin/${cmd}" 0755
done
for cmd in env locale getconf mkfifo grep od; do
    if [ -f "${OUT_DIR}/${cmd}" ]; then
        "${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/${cmd}" "/bin/${cmd}" 0755
    fi
done
# Authenticated login stack (C11 ReUnix userland): login, getty, passwd.
"${V7FS_TOOL}" put "${OUT_IMG}" a "${OUT_DIR}/login" /bin/login 0755
"${V7FS_TOOL}" put "${OUT_IMG}" a "${OUT_DIR}/getty" /bin/getty 0755
"${V7FS_TOOL}" put "${OUT_IMG}" a "${OUT_DIR}/getty" /etc/getty 0755
"${V7FS_TOOL}" put "${OUT_IMG}" a "${OUT_DIR}/passwd" /bin/passwd 04755
"${V7FS_TOOL}" put "${OUT_IMG}" a "${OUT_DIR}/logout" /bin/logout 0755
"${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/login" /bin/login 0755
"${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/getty" /bin/getty 0755
"${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/passwd" /bin/passwd 04755
"${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/logout" /bin/logout 0755

# Signed boot integrity manifest for kernel and protected login binaries.
# The manifest digest is published beside the image so a caller can compare
# the kernel's boot-time REUNIX_INTEGRITY_DIGEST line against the release.
INTEGRITY_TMP="${OUT_DIR}/integrity.tmp"
"${ROOT_DIR}/build/reunix-integrity" \
    "/unix=${OUT_DIR}/unix" \
    "/boot=${OUT_DIR}/boot" \
    "/bin/login=${OUT_DIR}/login" \
    "/bin/passwd=${OUT_DIR}/passwd" \
    "/bin/getty=${OUT_DIR}/getty" \
    "/bin/logout=${OUT_DIR}/logout" > "${INTEGRITY_TMP}" \
    2> "${OUT_DIR}/integrity-digest.txt"
"${V7FS_TOOL}" put "${OUT_IMG}" a "${INTEGRITY_TMP}" /etc/integrity 0644
rm -f "${INTEGRITY_TMP}"

for tool in ifconfig ping netstat arp route nettest nslookup dhclient; do
    if [ -x "${OUT_DIR}/${tool}" ]; then
        "${V7FS_TOOL}" put "${OUT_IMG}" e "${OUT_DIR}/${tool}" "/bin/${tool}" 0755
    fi
done

# Write ReUnix /etc/motd, /.profile (auto-launch UDE on single-user boot), and /etc/rc.
MOTD_TMP="${OUT_DIR}/motd.tmp"
PROFILE_TMP="${OUT_DIR}/profile.tmp"
RC_TMP="${OUT_DIR}/rc.tmp"

cat > "${MOTD_TMP}" << EOF
ReUnix ${VERSION_NUM} (AT&T / Bell Labs True Unix Lineage — IA-32)
Strictly AT&T / Bell Labs Unix (Research Unix V1-V10, System III, System V) — not Linux.
Primary Desktop: UDE (Unix Desktop Environment, native C11).
EOF

cat > "${PROFILE_TMP}" << 'EOF'
PATH=/usr/bin:/bin
export PATH
/etc/mount /dev/hd0e /usr >/dev/null 2>&1
chmod 0600 /etc/shadow >/dev/null 2>&1
mkdir /root >/dev/null 2>&1
chmod 0700 /root >/dev/null 2>&1
mkdir /home >/dev/null 2>&1
chmod 0755 /home >/dev/null 2>&1
mkdir /home/reunix >/dev/null 2>&1
chown reunix /home/reunix >/dev/null 2>&1
chmod 0700 /home/reunix >/dev/null 2>&1
mkdir /home/guest >/dev/null 2>&1
chown guest /home/guest >/dev/null 2>&1
chmod 0700 /home/guest >/dev/null 2>&1
/etc/update
sync
/usr/bin/ude </dev/console >/dev/console 2>&1
exec /etc/getty console
EOF

cat > "${RC_TMP}" << 'EOF'
PATH=/usr/bin:/bin
echo "Refer to the file COPYRIGHT either in the root directory
or at www.nordier.com/v7x86 for the copyright status of
the components of this distribution." >/dev/console
rm -f /etc/mtab
cat /dev/null >/etc/utmp
/etc/mount /dev/hd0e /usr >/dev/null 2>&1
chmod 0600 /etc/shadow >/dev/null 2>&1
mkdir /root >/dev/null 2>&1
chmod 0700 /root >/dev/null 2>&1
mkdir /home >/dev/null 2>&1
chmod 0755 /home >/dev/null 2>&1
mkdir /home/reunix >/dev/null 2>&1
/etc/chown reunix /home/reunix >/dev/null 2>&1
chown reunix /home/reunix >/dev/null 2>&1
chmod 0700 /home/reunix >/dev/null 2>&1
mkdir /home/guest >/dev/null 2>&1
/etc/chown guest /home/guest >/dev/null 2>&1
chown guest /home/guest >/dev/null 2>&1
chmod 0700 /home/guest >/dev/null 2>&1
rm -f /usr/spool/lpd/lock
: /etc/accton /usr/adm/acct
rm -f /usr/tmp/*
rm -f /tmp/*
/etc/update
date >/dev/console
/etc/cron
EOF

password_hash() {
    pass="$1"
    salt_hex="$2"
    "${ROOT_DIR}/build/reunix-pwhash" "${pass}" "${salt_hex}"
}

PASSWD_TMP="${OUT_DIR}/passwd.tmp"
GROUP_TMP="${OUT_DIR}/group.tmp"
SHADOW_TMP="${OUT_DIR}/shadow.tmp"

cat > "${PASSWD_TMP}" << 'EOF'
root:x:0:0:System Administrator:/root:/bin/sh
reunix:x:1000:1000:ReUnix Desktop:/home/reunix:/bin/sh
guest:x:1001:1001:Guest User:/home/guest:/bin/sh
EOF

cat > "${GROUP_TMP}" << 'EOF'
wheel:*:0:root
reunix:*:1000:reunix
guest:*:1001:guest
EOF

ROOT_HASH=$(password_hash "root" "000102030405060708090a0b")
REUNIX_HASH=$(password_hash "reunix" "101112131415161718191a1b")
GUEST_HASH=$(password_hash "guest" "202122232425262728292a2b")
cat > "${SHADOW_TMP}" << EOF
root:${ROOT_HASH}:0:0:99999:7:::
reunix:${REUNIX_HASH}:0:0:99999:7:::
guest:${GUEST_HASH}:0:0:99999:7:::
EOF

"${V7FS_TOOL}" put "${OUT_IMG}" a "${MOTD_TMP}" /etc/motd 0644
"${V7FS_TOOL}" put "${OUT_IMG}" a "${PROFILE_TMP}" /.profile 0644
"${V7FS_TOOL}" put "${OUT_IMG}" a "${RC_TMP}" /etc/rc 0644
"${V7FS_TOOL}" put "${OUT_IMG}" a "${PASSWD_TMP}" /etc/passwd 0644
"${V7FS_TOOL}" put "${OUT_IMG}" a "${GROUP_TMP}" /etc/group 0644
"${V7FS_TOOL}" put "${OUT_IMG}" a "${SHADOW_TMP}" /etc/shadow 0600
FSTAB_TMP="${OUT_DIR}/fstab.tmp"
printf '/dev/hd0e /usr rw\n' > "${FSTAB_TMP}"
"${V7FS_TOOL}" put "${OUT_IMG}" a "${FSTAB_TMP}" /etc/fstab 0644
rm -f "${FSTAB_TMP}"

USVC_TMP="${OUT_DIR}/usvc.conf.tmp"
cat > "${USVC_TMP}" << 'EOF'
# ReUnix service definitions (usvc). One service per line.
service syslogd type=daemon restart=always max=3 delay=500 cmd=/usr/bin/syslogd
service devmgr type=oneshot restart=never after=syslogd cmd=/usr/bin/devmgr sync
service netcfg type=oneshot restart=on-failure max=2 after=devmgr cmd=/usr/bin/netcfg apply
EOF
"${V7FS_TOOL}" put "${OUT_IMG}" a "${USVC_TMP}" /etc/usvc.conf 0644
rm -f "${USVC_TMP}"

NET_TMP="${OUT_DIR}/net.conf.tmp"
cat > "${NET_TMP}" << 'EOF'
# ReUnix static network configuration (QEMU user-mode defaults).
address 10.0.2.15
netmask 255.255.255.0
gateway 10.0.2.2
nameserver 10.0.2.3
hostname reunix
EOF
"${V7FS_TOOL}" put "${OUT_IMG}" a "${NET_TMP}" /etc/net.conf 0644
rm -f "${NET_TMP}"

RESOLV_TMP="${OUT_DIR}/resolv.conf.tmp"
cat > "${RESOLV_TMP}" << 'EOF'
nameserver 10.0.2.3
EOF
"${V7FS_TOOL}" put "${OUT_IMG}" a "${RESOLV_TMP}" /etc/resolv.conf 0644
rm -f "${RESOLV_TMP}"

printf 'lp=/dev/lp\n' > "${OUT_DIR}/printcap.tmp"
"${V7FS_TOOL}" put "${OUT_IMG}" a "${OUT_DIR}/printcap.tmp" /etc/printcap 0644
rm -f "${OUT_DIR}/printcap.tmp"
rm -f "${PASSWD_TMP}" "${GROUP_TMP}" "${SHADOW_TMP}"
TZ_TMP=$(mktemp)
printf "0\n" > "${TZ_TMP}"
"${V7FS_TOOL}" put "${OUT_IMG}" a "${TZ_TMP}" /etc/reunix_tz 0644
rm -f "${MOTD_TMP}" "${PROFILE_TMP}" "${RC_TMP}" "${TZ_TMP}"

verify_file() {
    img="$1"
    part="$2"
    dir="$3"
    name="$4"
    if ! "${V7FS_TOOL}" ls "${img}" "${part}" "${dir}" 2>/dev/null | awk -v n="${name}" '$NF == n { found = 1 } END { exit found ? 0 : 1 }'; then
        echo "Image verification failed: missing ${dir%/}/${name}" >&2
        exit 1
    fi
}

verify_file "${OUT_IMG}" a / unix
verify_file "${OUT_IMG}" a / boot
verify_file "${OUT_IMG}" a /dev console
verify_file "${OUT_IMG}" a /bin sh
verify_file "${OUT_IMG}" e /bin uname
verify_file "${OUT_IMG}" a /bin login
verify_file "${OUT_IMG}" a /etc getty
verify_file "${OUT_IMG}" a /bin passwd

if [ "${VERSION_NUM}" != "${ARTIFACT_ID}" ]; then
    ln -sf "reunix-${ARTIFACT_ID}-x86.img" "${OUT_DIR}/reunix-${VERSION_NUM}-x86.img"
fi
if command -v sha256sum >/dev/null 2>&1; then
    SHA=$(sha256sum "${OUT_IMG}" | awk '{print $1}')
else
    SHA=$(shasum -a 256 "${OUT_IMG}" | awk '{print $1}')
fi

echo "Built bootable image: ${OUT_IMG}"
ls -lh "${OUT_IMG}"
echo "sha256 ${OUT_IMG} ${SHA}"
