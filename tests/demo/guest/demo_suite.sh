PATH=/usr/bin:/bin
export PATH

echo "===DEMO_START==="
uname -a
cc -o /tmp/v7_probe /v7_probe.c /pgrp.s
echo "PROBE_CC_RC=$?"
/tmp/v7_probe uid
df
/etc/mount

echo "===DEMO_STEP step2_filesystem==="
mkdir /tmp/demo
if test -d /tmp/demo; then echo "DEMO_RESULT fs.mkdir PASS path=/tmp/demo"; else echo "DEMO_RESULT fs.mkdir FAIL path=/tmp/demo"; fi
mkdir /tmp/demo/a
mkdir /tmp/demo/a/b
if test -d /tmp/demo/a/b; then echo "DEMO_RESULT fs.mkdir_tree PASS path=/tmp/demo/a/b"; else echo "DEMO_RESULT fs.mkdir_tree FAIL path=/tmp/demo/a/b"; fi
echo "reunix decisive demo line one" > /tmp/demo/a/b/hello.txt
echo "second line appended" >> /tmp/demo/a/b/hello.txt
if test -s /tmp/demo/a/b/hello.txt; then echo "DEMO_RESULT fs.write PASS bytes_gt_0"; else echo "DEMO_RESULT fs.write FAIL"; fi
cat /tmp/demo/a/b/hello.txt
/tmp/v7_probe stat /tmp/demo/a/b/hello.txt
chmod 640 /tmp/demo/a/b/hello.txt
/tmp/v7_probe stat /tmp/demo/a/b/hello.txt
cp /tmp/demo/a/b/hello.txt /tmp/demo/a/b/copy.txt
if cmp /tmp/demo/a/b/hello.txt /tmp/demo/a/b/copy.txt > /dev/null 2>&1; then echo "DEMO_RESULT fs.copy_readback PASS cmp_equal"; else echo "DEMO_RESULT fs.copy_readback FAIL"; fi
rm /tmp/demo/a/b/hello.txt
if test -f /tmp/demo/a/b/hello.txt; then echo "DEMO_RESULT fs.delete FAIL still_exists"; else echo "DEMO_RESULT fs.delete PASS removed"; fi
rm /tmp/demo/a/b/copy.txt

echo "===DEMO_STEP step2_fill_checksum==="
/tmp/v7_probe write /tmp/demo/pattern.bin 4096
/tmp/v7_probe hash /tmp/demo/pattern.bin
ls -l /tmp/demo/pattern.bin
df

echo "===DEMO_STEP step3_processes==="
ps
sleep 120 &
BGPID=$!
echo "BG_START pid=$BGPID"
sleep 1
if ps | grep "^ *$BGPID " > /dev/null 2>&1; then echo "DEMO_RESULT proc.start_bg PASS pid=$BGPID"; else echo "DEMO_RESULT proc.start_bg FAIL pid=$BGPID"; fi
ps
kill $BGPID
KRC=$?
sleep 1
echo "DEMO_KILL_RC pid=$BGPID rc=$KRC"
/tmp/v7_probe procs

echo "===DEMO_STEP step4_networking==="
/usr/bin/ifconfig
/usr/bin/ifconfig 10.0.2.15 255.255.255.0 10.0.2.2
/usr/bin/ping 10.0.2.2 2
echo "PING_RC=$?"
/usr/bin/nettest tcpclient 10.0.2.2 @TCP_PORT@
echo "TCPCLIENT_RC=$?"
/usr/bin/nettest udpclient 10.0.2.2 @UDP_PORT@
echo "UDPCLIENT_RC=$?"
/usr/bin/arp
/usr/bin/route
/usr/bin/netstat
echo "DEMO_NET_INBOUND_READY @IN_PORT@"
/usr/bin/nettest tcpserver 10.0.2.15 @IN_PORT@ &
SRV=$!
sleep 8
kill $SRV 2>/dev/null

echo "===DEMO_STEP step5_compile_app==="
ls -l /bin/cc /bin/as /bin/ld
cc -o /tmp/demo_app /demo_app.c
echo "APP_CC_RC=$?"
/tmp/demo_app
echo "APP_RUN_RC=$?"
/tmp/demo_app fail
echo "APP_FAIL_RC=$?"
cc -o /tmp/c11_probe /c11_probe.c
echo "C11_CC_RC=$?"
if test -f /tmp/c11_probe; then /tmp/c11_probe; echo "C11_RUN_RC=$?"; fi

echo "===DEMO_STEP step6_permissions==="
mkdir /root 2>/dev/null
chmod 700 /root
mkdir /home 2>/dev/null
chmod 755 /home
mkdir /home/reunix 2>/dev/null
chown reunix /home/reunix
chmod 700 /home/reunix
echo "root secret" > /root/secret.txt
chmod 600 /root/secret.txt
echo "root data" > /tmp/root_only.txt
chmod 600 /tmp/root_only.txt
cp /tmp/v7_probe /setuid_probe
chown root /setuid_probe
chmod 755 /setuid_probe
chmod u+s /setuid_probe
ls -ld /root /home/reunix
ls -l /root/secret.txt /tmp/root_only.txt /etc/shadow /bin/passwd /setuid_probe
/tmp/v7_probe stat /etc/shadow
/tmp/v7_probe stat /root
/tmp/v7_probe stat /home/reunix
/tmp/v7_probe stat /tmp/root_only.txt
/tmp/v7_probe stat /setuid_probe
/tmp/v7_probe stat /bin/passwd
cat > /tmp/perm_user.sh <<'UEOF'
PATH=/usr/bin:/bin
export PATH
id
echo "user file" > /home/reunix/user.txt
echo "USER_RC own_write $?"
chmod 600 /home/reunix/user.txt
echo "USER_RC chmod_own $?"
cat /tmp/root_only.txt > /dev/null 2>&1
echo "USER_RC read_root_only_file $?"
cat /etc/shadow > /dev/null 2>&1
echo "USER_RC read_shadow $?"
cat /root/secret.txt > /dev/null 2>&1
echo "USER_RC read_root_dir $?"
echo "overwrite" >> /tmp/root_only.txt 2>/dev/null
echo "USER_RC write_root_only_file $?"
chmod 600 /tmp/root_only.txt 2>/dev/null
echo "USER_RC chmod_root_file $?"
chown reunix /tmp/root_only.txt 2>/dev/null
echo "USER_RC chown_root_file $?"
/setuid_probe uid
echo "USER_RC setuid_probe $?"
ls -l /home/reunix/user.txt
UEOF
su reunix < /tmp/perm_user.sh
echo "SU_RC=$?"

echo "===DEMO_STEP step7_soak==="
mkdir /tmp/soak 2>/dev/null
/usr/bin/ude </dev/console >/dev/console 2>&1 &
UDEPID=$!
echo "SOAK_UDE_PID=$UDEPID"
( while true; do sleep 5; done ) &
SHELLPID=$!
echo "SOAK_SHELL_PID=$SHELLPID"
sleep 2
ps
for n in @SAMPLE_LIST@
do
    cc -o /tmp/soak_app /demo_app.c
    echo "SOAK_COMPILE iter=$n rc=$?"
    sleep 30
    cc -o /tmp/soak_app /demo_app.c
    echo "SOAK_COMPILE iter=$n rc=$?"
    sleep 30
    echo "SOAK_SAMPLE_BEGIN n=$n"
    date
    vmstat
    echo "SOAK_PROCS"
    ps
    echo "SOAK_SAMPLE_END n=$n"
done
kill $UDEPID 2>/dev/null
kill $SHELLPID 2>/dev/null
echo "===SOAK_FINAL==="
vmstat
ps
echo "DEMO_RESULT soak.completed PASS duration_s=@SOAK_SECONDS@ samples=@SAMPLES@"
echo "===DEMO_END==="
