/* ReUnix project code; not part of original Research Unix V7.
 * Guest-side acceptance suite for issue #574: supplementary groups,
 * privilege dropping, setuid/setgid exec, IPC authorization, malformed
 * ELF/filesystem names, syscall argument bounds and parser fuzzing.
 * Built for IA-32 ReUnix and run from the real V7 shell in QEMU. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <v7_sys.h>
#include "reunix/v7_devices.h"
#include "reunix/w5_services.h"

long raw_syscall4(long num, long a0, long a1, long a2, long a3);

#define K_EPERM 1
#define K_ENOENT 2
#define K_ENOEXEC 8
#define K_EBADF 9
#define K_EACCES 13
#define K_EFAULT 14
#define K_EEXIST 17
#define K_ENOTDIR 20
#define K_EINVAL 22
#define K_ENOTTY 25
#define K_ELOOP 40

#define GRP_FILE "/tmp/s574_grpfile"
#define GRP_DEV "/tmp/s574_grpdev"
#define GRP_GID 1200
#define TEST_UID 1050
#define TEST_UID2 1051

static int failures;

static void pass(const char *label)
{
    printf("PASS %s\n", label);
}

static void fail(const char *label, int rc, int err)
{
    printf("FAIL %s rc=%d errno=%d\n", label, rc, err);
    failures++;
}

static void expect_true(int condition, const char *label)
{
    if (condition) {
        pass(label);
    } else {
        fail(label, -1, v7_errno);
    }
}

static void expect_errno(int rc, int error, const char *label)
{
    if (rc == -1 && v7_errno == error) {
        pass(label);
    } else {
        fail(label, rc, v7_errno);
    }
}

static int write_bytes(const char *path, const void *data, int length, int mode)
{
    int fd = v7_creat(path, mode);
    int written;

    if (fd < 0) {
        return -1;
    }
    written = v7_write(fd, data, (size_t)length);
    v7_close(fd);
    return written == length ? 0 : -1;
}

static int write_text(const char *path, const char *text, int mode)
{
    return write_bytes(path, text, (int)strlen(text), mode);
}

static void create_group_fixtures(void)
{
    (void)v7_unlink(GRP_FILE);
    (void)v7_unlink(GRP_DEV);
    (void)write_text(GRP_FILE, "GROUPOK", 0640);
    (void)v7_chown(GRP_FILE, 0, GRP_GID);
    (void)v7_chmod(GRP_FILE, 0640);
    (void)v7_mknod(GRP_DEV, 0020640, (1 << 8) | 2);
    (void)v7_chown(GRP_DEV, 0, GRP_GID);
    (void)v7_chmod(GRP_DEV, 0020640);
}

static int run_child(void (*fn)(void))
{
    int status = 0;
    int pid = v7_fork();

    if (pid == 0) {
        failures = 0;
        fn();
        v7_exit(failures == 0 ? 0 : 1);
    }
    if (pid < 0) {
        return -1;
    }
    (void)v7_wait(&status);
    return (status >> 8) & 0xff;
}

/* ---- supplementary groups ---- */

static void child_group_member(void)
{
    int gids[1];
    int got[4];
    char buffer[16];
    int fd;
    int n;

    gids[0] = GRP_GID;
    expect_true(v7_setgroups(1, gids) == 0, "group: setgroups as root");
    expect_true(v7_setgid(TEST_UID) == 0 && v7_getgid() == TEST_UID,
                "group: setgid drop");
    expect_true(v7_setuid(TEST_UID) == 0 && v7_getuid() == TEST_UID,
                "group: setuid drop");
    expect_true(v7_getgroups(4, got) == 1 && got[0] == GRP_GID,
                "group: getgroups returns supplementary gid");

    fd = v7_open(GRP_FILE, V7_O_RDONLY);
    n = fd >= 0 ? v7_read(fd, buffer, sizeof(buffer)) : -1;
    if (fd >= 0) {
        v7_close(fd);
    }
    expect_true(fd >= 0 && n == 7 && memcmp(buffer, "GROUPOK", 7) == 0,
                "group: supplementary group reads 0640 file");
    fd = v7_open(GRP_DEV, V7_O_RDONLY);
    expect_true(fd >= 0, "group: supplementary group reads 0640 device node");
    if (fd >= 0) {
        v7_close(fd);
    }
}

static void child_group_nonmember(void)
{
    int fd;

    expect_true(v7_setgroups(0, NULL) == 0, "group: clear groups as root");
    expect_true(v7_setgid(TEST_UID2) == 0 && v7_setuid(TEST_UID2) == 0,
                "group: drop to nonmember");
    fd = v7_open(GRP_FILE, V7_O_RDONLY);
    if (fd >= 0) {
        v7_close(fd);
    }
    expect_errno(fd, K_EACCES, "group: nonmember denied 0640 file");
    fd = v7_open(GRP_DEV, V7_O_RDONLY);
    if (fd >= 0) {
        v7_close(fd);
    }
    expect_errno(fd, K_EACCES, "group: nonmember denied 0640 device node");
}

static void test_groups(void)
{
    int bad[17];
    int gids[2];
    int got[2];
    int i;

    create_group_fixtures();
    for (i = 0; i < 17; i++) {
        bad[i] = GRP_GID;
    }
    expect_errno(v7_setgroups(-1, bad), K_EINVAL, "group: negative setgroups size");
    expect_errno(v7_setgroups(17, bad), K_EINVAL, "group: oversized setgroups");
    expect_errno(v7_setgroups(1, NULL), K_EFAULT, "group: setgroups null list");
    gids[0] = GRP_GID;
    gids[1] = GRP_GID;
    expect_true(v7_setgroups(2, gids) == 0, "group: set two groups");
    expect_errno(v7_getgroups(1, got), K_EINVAL, "group: getgroups short buffer");
    expect_true(v7_getgroups(2, got) == 2, "group: getgroups count");
    expect_true(v7_setgroups(0, NULL) == 0, "group: clear groups");
    expect_true(v7_getgroups(0, NULL) == 0, "group: getgroups zero size");

    expect_true(run_child(child_group_member) == 0, "group: member child");
    expect_true(run_child(child_group_nonmember) == 0, "group: nonmember child");
}

/* ---- privilege dropping and setuid/setgid semantics ---- */

static void child_drop_privileges(void)
{
    int gids[1];
    int fd;

    gids[0] = GRP_GID;
    expect_true(v7_setgroups(1, gids) == 0, "drop: setgroups");
    expect_true(v7_setgid(TEST_UID) == 0, "drop: setgid");
    expect_true(v7_setuid(TEST_UID) == 0, "drop: setuid");

    (void)v7_setuid(0);
    expect_true(v7_getuid() == TEST_UID, "drop: setuid(0) cannot regain root");
    (void)v7_setgid(0);
    expect_true(v7_getgid() == TEST_UID, "drop: setgid(0) cannot regain root gid");
    expect_errno(v7_setgroups(1, gids), K_EPERM, "drop: setgroups denied after drop");

    fd = v7_open("/etc/shadow", V7_O_RDONLY);
    if (fd >= 0) {
        v7_close(fd);
    }
    expect_errno(fd, K_EACCES, "drop: /etc/shadow denied");
    fd = v7_creat("/etc/passwd", 0644);
    if (fd >= 0) {
        v7_close(fd);
    }
    expect_true(fd == -1, "drop: /etc/passwd not writable");
    fd = v7_open("/dev/fb0", V7_O_RDWR);
    if (fd >= 0) {
        v7_close(fd);
    }
    expect_errno(fd, K_EACCES, "drop: /dev/fb0 restricted to root/greeter");

    fd = v7_open(GRP_FILE, V7_O_RDONLY);
    expect_true(fd >= 0, "drop: supplementary group kept after setuid");
    if (fd >= 0) {
        v7_close(fd);
    }
}

static int exec_probe_expect(int expect_uid, int expect_gid)
{
    int status = 0;
    int pid = v7_fork();

    if (pid == 0) {
        int gids[1];
        char uid_text[16];
        char gid_text[16];
        char *args[5];

        gids[0] = GRP_GID;
        (void)v7_setgroups(0, NULL);
        (void)v7_setgid(TEST_UID);
        (void)v7_setuid(TEST_UID);
        snprintf(uid_text, sizeof(uid_text), "%d", expect_uid);
        snprintf(gid_text, sizeof(gid_text), "%d", expect_gid);
        args[0] = "sec_probe";
        args[1] = "ids";
        args[2] = uid_text;
        args[3] = gid_text;
        args[4] = NULL;
        (void)v7_execve("/bin/sec_probe", args, NULL);
        v7_exit(99);
    }
    if (pid < 0) {
        return -1;
    }
    (void)v7_wait(&status);
    return (status >> 8) & 0xff;
}

static void test_setuid_exec(void)
{
    (void)v7_chown("/bin/sec_probe", 0, GRP_GID);
    expect_true(v7_chmod("/bin/sec_probe", 04755) == 0, "exec: chmod setuid file");
    expect_true(exec_probe_expect(0, TEST_UID) == 0, "exec: setuid root grants euid 0");
    (void)v7_chmod("/bin/sec_probe", 02755);
    expect_true(exec_probe_expect(TEST_UID, GRP_GID) == 0, "exec: setgid grants egid");
    (void)v7_chmod("/bin/sec_probe", 06755);
    expect_true(exec_probe_expect(0, GRP_GID) == 0, "exec: setuid+setgid grants both");
    (void)v7_chmod("/bin/sec_probe", 0755);
    (void)v7_chown("/bin/sec_probe", 0, 0);
    expect_true(exec_probe_expect(TEST_UID, TEST_UID) == 0, "exec: plain file keeps ids");
}

/* ---- SysV IPC authorization ---- */

#define IPC_SHMGET 1
#define IPC_SHMAT 2
#define IPC_SHMDT 3
#define IPC_SHMCTL 4
#define IPC_MSGGET 5
#define IPC_MSGSND 6
#define IPC_MSGRCV 7
#define IPC_MSGCTL 8
#define IPC_SEMGET 9
#define IPC_SEMOP 10
#define IPC_SEMCTL 11
#define IPC_CREAT 01000

static int ipc_call(int op, int a0, int a1, int a2, int a3, void *buf, int *out)
{
    struct v7_ipc_req req;
    int rc;

    memset(&req, 0, sizeof(req));
    req.op = op;
    req.a0 = a0;
    req.a1 = a1;
    req.a2 = a2;
    req.a3 = a3;
    req.buf = buf;
    rc = v7_ipccall(&req);
    if (out != NULL) {
        *out = req.out[0];
    }
    return rc;
}

#define IPC_KEY_MSG 0x5741
#define IPC_KEY_SEM 0x5742
#define IPC_KEY_SHM 0x5743
static int ipc_msgid = -1;
static int ipc_semid = -1;
static int ipc_shmid = -1;

static void child_ipc_creator(void)
{
    int msgdata[2];
    int id = -1;
    struct {
        short sem_num;
        short sem_op;
        short sem_flg;
    } semop;

    expect_true(ipc_call(IPC_MSGGET, IPC_KEY_MSG, IPC_CREAT | 0600, 0, 0, NULL,
                         &id) == 0 && id > 0, "ipc: create message queue as user");
    msgdata[0] = 1;
    memcpy((char *)msgdata + 4, "hello", 5);
    expect_true(ipc_call(IPC_MSGSND, id, 0, 5, 0, msgdata, NULL) == 0,
                "ipc: owner sends message");

    expect_true(ipc_call(IPC_SEMGET, IPC_KEY_SEM, 1, IPC_CREAT | 0600, 0, NULL,
                         &id) == 0 && id > 0, "ipc: create semaphore as user");
    ipc_semid = id;
    semop.sem_num = 0;
    semop.sem_op = 1;
    semop.sem_flg = 0;
    expect_true(ipc_call(IPC_SEMOP, id, (int)&semop, 1, 0, NULL, NULL) == 0,
                "ipc: owner semop");
    expect_true(ipc_call(IPC_SEMCTL, id, 0, 16, 4, NULL, NULL) == 0,
                "ipc: owner SETVAL");
    expect_true(ipc_call(IPC_SHMGET, IPC_KEY_SHM, 4096, IPC_CREAT | 0600, 0, NULL,
                         &id) == 0 && id > 0, "ipc: create shared memory as user");
}

static void child_ipc_owner2(void)
{
    int msgdata[2];
    int out = -1;
    int semval = -1;
    int outaddr = 0;

    expect_true(ipc_call(IPC_MSGGET, IPC_KEY_MSG, 0, 0, 0, NULL, &out) == 0 &&
                out == ipc_msgid, "ipc: owner get existing queue");
    msgdata[0] = 2;
    memcpy((char *)msgdata + 4, "again", 5);
    expect_true(ipc_call(IPC_MSGSND, ipc_msgid, 0, 5, 0, msgdata, NULL) == 0,
                "ipc: owner send allowed");
    expect_true(ipc_call(IPC_MSGRCV, ipc_msgid, 0, 16, 0, msgdata, &out) == 0 &&
                out == 5, "ipc: owner receive allowed");

    expect_true(ipc_call(IPC_SEMGET, IPC_KEY_SEM, 1, 0, 0, NULL, &out) == 0 &&
                out == ipc_semid, "ipc: owner get existing semaphore");
    expect_true(ipc_call(IPC_SEMCTL, ipc_semid, 0, 12, 0, NULL, &semval) == 0 &&
                semval == 4, "ipc: owner GETVAL allowed");
    expect_true(ipc_call(IPC_SHMGET, IPC_KEY_SHM, 4096, IPC_CREAT | 0600, 0, NULL,
                         &out) == 0 && out == ipc_shmid, "ipc: owner get shared memory");
    expect_true(ipc_call(IPC_SHMAT, ipc_shmid, 0, 0, 0, NULL, &outaddr) == 0 &&
                outaddr > 0, "ipc: owner shmat allowed");
    if (outaddr > 0) {
        expect_true(ipc_call(IPC_SHMDT, outaddr, 0, 0, 0, NULL, NULL) == 0,
                    "ipc: owner shmdt");
    }
}

static void child_ipc_other(void)
{
    int msgdata[2];
    int shaddr = 0;
    int out = 0;

    msgdata[0] = 3;
    memcpy((char *)msgdata + 4, "deny", 4);
    expect_errno(ipc_call(IPC_MSGSND, ipc_msgid, 0, 4, 0, msgdata, NULL),
                 K_EACCES, "ipc: other user msgsnd denied");
    expect_errno(ipc_call(IPC_MSGRCV, ipc_msgid, 0, 16, 0, msgdata, &out),
                 K_EACCES, "ipc: other user msgrcv denied");
    expect_errno(ipc_call(IPC_MSGCTL, ipc_msgid, 0, 0, 0, NULL, NULL),
                 K_EPERM, "ipc: other user msgctl RMID denied");
    expect_errno(ipc_call(IPC_SEMOP, ipc_semid, 0, 1, 0, NULL, NULL),
                 K_EACCES, "ipc: other user semop denied");
    expect_errno(ipc_call(IPC_SEMCTL, ipc_semid, 0, 16, 9, NULL, NULL),
                 K_EACCES, "ipc: other user SETVAL denied");
    expect_errno(ipc_call(IPC_SEMCTL, ipc_semid, 0, 0, 0, NULL, NULL),
                 K_EPERM, "ipc: other user semctl RMID denied");
    expect_errno(ipc_call(IPC_SHMGET, IPC_KEY_SHM, 4096, 0, 0, NULL, &out),
                 K_EACCES, "ipc: other user shmget denied");
    expect_errno(ipc_call(IPC_SHMAT, ipc_shmid, 0, 0, 0, NULL, &shaddr),
                 K_EACCES, "ipc: other user shmat denied");
    expect_errno(ipc_call(IPC_SHMCTL, ipc_shmid, 0, 0, 0, NULL, NULL),
                 K_EPERM, "ipc: other user shmctl RMID denied");
}

static void child_drop_uid(int uid)
{
    (void)v7_setgroups(0, NULL);
    (void)v7_setgid(uid);
    (void)v7_setuid(uid);
}

static int run_child_with_uid(void (*fn)(void), int uid)
{
    int status = 0;
    int pid = v7_fork();

    if (pid == 0) {
        failures = 0;
        child_drop_uid(uid);
        fn();
        v7_exit(failures == 0 ? 0 : 1);
    }
    if (pid < 0) {
        return -1;
    }
    (void)v7_wait(&status);
    return (status >> 8) & 0xff;
}

static void test_ipc(void)
{
    int id = -1;
    int msgdata[2];
    int out = 0;
    int badptr = 0x7ffffff0;

    expect_true(run_child_with_uid(child_ipc_creator, TEST_UID) == 0,
                "ipc: creator child");
    expect_true(ipc_call(IPC_MSGGET, IPC_KEY_MSG, 0, 0, 0, NULL, &id) == 0 &&
                id > 0, "ipc: root resolves message queue");
    ipc_msgid = id;
    expect_true(ipc_call(IPC_SEMGET, IPC_KEY_SEM, 0, 0, 0, NULL, &id) == 0 &&
                id > 0, "ipc: root resolves semaphore");
    ipc_semid = id;
    expect_true(ipc_call(IPC_SHMGET, IPC_KEY_SHM, 4096, 0, 0, NULL, &id) == 0 &&
                id > 0, "ipc: root resolves shared memory");
    ipc_shmid = id;

    expect_errno(ipc_call(IPC_MSGRCV, ipc_msgid, 0, -1, 0, msgdata, &out),
                 K_EINVAL, "ipc: negative msgsz rejected");
    expect_true(run_child_with_uid(child_ipc_owner2, TEST_UID) == 0,
                "ipc: owner operations child");
    expect_true(run_child_with_uid(child_ipc_other, TEST_UID2) == 0,
                "ipc: other-user denial child");

    expect_true(ipc_call(IPC_MSGCTL, ipc_msgid, 0, 0, 0, NULL, NULL) == 0,
                "ipc: root removes message queue");
    expect_true(ipc_call(IPC_SEMCTL, ipc_semid, 0, 0, 0, NULL, NULL) == 0,
                "ipc: root removes semaphore");
    expect_true(ipc_call(IPC_SHMCTL, ipc_shmid, 0, 0, 0, NULL, NULL) == 0,
                "ipc: root removes shared memory");
    expect_errno(v7_ipccall((struct v7_ipc_req *)badptr), K_EFAULT,
                 "ipc: bad request pointer rejected");
    expect_errno(ipc_call(999, 0, 0, 0, 0, NULL, NULL), K_EINVAL,
                 "ipc: unknown operation rejected");
}

/* ---- malformed ELF inputs ---- */

static void put16(unsigned char *p, unsigned int v)
{
    p[0] = (unsigned char)(v & 0xff);
    p[1] = (unsigned char)((v >> 8) & 0xff);
}

static void put32(unsigned char *p, unsigned int v)
{
    p[0] = (unsigned char)(v & 0xff);
    p[1] = (unsigned char)((v >> 8) & 0xff);
    p[2] = (unsigned char)((v >> 16) & 0xff);
    p[3] = (unsigned char)((v >> 24) & 0xff);
}

static void build_elf(unsigned char *buf, int phnum, unsigned int ptype,
                      unsigned int filesz, unsigned int memsz,
                      unsigned int vaddr, unsigned int entry,
                      unsigned int interp_offset)
{
    int i;

    memset(buf, 0, 52 + 32);
    buf[0] = 0x7f;
    buf[1] = 'E';
    buf[2] = 'L';
    buf[3] = 'F';
    buf[4] = 1;
    buf[5] = 1;
    buf[6] = 1;
    put16(buf + 16, 2);
    put16(buf + 18, 3);
    put32(buf + 20, 1);
    put32(buf + 24, entry);
    put32(buf + 28, 52);
    put16(buf + 40, 52);
    put16(buf + 42, 32);
    put16(buf + 44, (unsigned int)phnum);
    put32(buf + 52, ptype);
    put32(buf + 56, interp_offset);
    put32(buf + 60, vaddr);
    put32(buf + 64, vaddr);
    put32(buf + 68, filesz);
    put32(buf + 72, memsz);
    put32(buf + 76, 5);
    put32(buf + 80, 4096);
    for (i = 0; i < 6; i++) {
        buf[84 + i] = 0;
    }
}

static void child_expect_enonexec(const char *path)
{
    char *args[2];
    args[0] = "badelf";
    args[1] = NULL;
    (void)v7_execve(path, args, NULL);
    if (v7_errno == K_ENOEXEC) {
        v7_exit(0);
    }
    v7_exit(1);
}

static void try_bad_elf(const char *label, const unsigned char *data, int length)
{
    const char *path = "/tmp/s574_badelf";
    int status = 0;
    int pid;

    (void)v7_unlink(path);
    if (write_bytes(path, data, length, 0755) != 0) {
        fail(label, -1, v7_errno);
        return;
    }
    pid = v7_fork();
    if (pid == 0) {
        child_expect_enonexec(path);
    }
    if (pid < 0) {
        fail(label, -1, v7_errno);
        return;
    }
    (void)v7_wait(&status);
    if (((status >> 8) & 0xff) == 0) {
        pass(label);
    } else {
        printf("FAIL %s status=%d\n", label, (status >> 8) & 0xff);
        failures++;
    }
    (void)v7_unlink(path);
}

static void test_elf(void)
{
    unsigned char blob[140];
    unsigned char header[52];

    memset(header, 0, sizeof(header));
    try_bad_elf("elf: empty file", header, 0);
    memcpy(header, "\177ELF", 4);
    header[4] = 1;
    header[5] = 1;
    header[6] = 1;
    try_bad_elf("elf: truncated header", header, 24);

    build_elf(blob, 0, 1, 0, 0, 0, 0, 0);
    try_bad_elf("elf: zero program headers", blob, 84);
    build_elf(blob, 17, 1, 0, 0, 0, 0, 0);
    try_bad_elf("elf: too many program headers", blob, 84);
    build_elf(blob, 1, 1, 4096, 0, 0x1000, 0x1000, 0);
    try_bad_elf("elf: filesz greater than memsz", blob, 84);
    build_elf(blob, 1, 1, 16, 16, 0xfffffff0U, 0xfffffff0U, 0);
    try_bad_elf("elf: overflowing segment vaddr", blob, 84);
    build_elf(blob, 1, 1, 16, 16, 0x1000, 0xdeadbeefU, 0);
    try_bad_elf("elf: entry outside segments", blob, 84);
    build_elf(blob, 1, 3, 20, 20, 0x1000, 0x1000, 4096);
    try_bad_elf("elf: missing interpreter", blob, 84);
}

/* ---- filesystem name adversarial inputs ---- */

static void test_fs_names(void)
{
    char longname[64];
    char deep[320];
    int fd;
    int i;
    struct v7_stat st;

    (void)v7_unlink("/tmp/s574_reg");
    expect_true(write_text("/tmp/s574_reg", "x", 0644) == 0, "fs: create file");
    fd = v7_open("/tmp/s574_reg/", V7_O_RDONLY);
    expect_errno(fd, K_ENOTDIR, "fs: trailing slash on regular file");
    if (fd >= 0) {
        v7_close(fd);
    }
    fd = v7_creat("/tmp/s574_reg/", 0644);
    expect_errno(fd, K_ENOTDIR, "fs: create through trailing slash");
    if (fd >= 0) {
        v7_close(fd);
    }

    (void)v7_unlink("/tmp/s574_loop");
    expect_true(v7_symlink("/tmp/s574_loop", "/tmp/s574_loop") == 0,
                "fs: create symlink loop");
    fd = v7_open("/tmp/s574_loop", V7_O_RDONLY);
    expect_errno(fd, K_ELOOP, "fs: symlink loop returns ELOOP");
    if (fd >= 0) {
        v7_close(fd);
    }
    (void)v7_unlink("/tmp/s574_loop");

    memset(longname, 0, sizeof(longname));
    strcpy(longname, "/tmp/");
    for (i = 0; i < 20; i++) {
        longname[5 + i] = (char)('a' + (i % 26));
    }
    fd = v7_creat(longname, 0644);
    expect_true(fd >= 0, "fs: overlong component does not crash");
    if (fd >= 0) {
        v7_close(fd);
    }
    (void)v7_unlink(longname);
    for (i = 0; i < 14; i++) {
        longname[5 + i] = (char)('a' + (i % 26));
    }
    longname[19] = '\0';
    (void)v7_unlink(longname);

    strcpy(deep, "/tmp");
    for (i = 0; i < 30; i++) {
        strcat(deep, "/.");
    }
    strcat(deep, "/s574_reg");
    expect_true(v7_stat(deep, &st) == 0, "fs: deep dot components resolve");

    expect_true(v7_stat("/../../../etc/passwd", &st) == 0,
                "fs: .. above root resolves to real root");
    expect_errno(v7_open((const char *)0x7ffffff0, V7_O_RDONLY), K_EFAULT,
                 "fs: bad path pointer rejected");
    expect_errno(v7_stat((const char *)0x7ffffff0, &st), K_EFAULT,
                 "fs: bad stat path pointer rejected");
    (void)v7_unlink("/tmp/s574_reg");
}

/* ---- privileged syscalls, symlink chroot escape, ioctl validation ---- */

static void child_privileged_syscalls(void)
{
    struct w5_req wreq;
    int ts[2];

    ts[0] = 0;
    ts[1] = 0;
    expect_true(v7_setgid(TEST_UID) == 0 && v7_setuid(TEST_UID) == 0,
                "priv: drop to test uid");
    expect_errno(v7_chroot("/tmp"), K_EPERM, "priv: chroot denied");
    expect_errno(v7_mount("/dev/hd0e", "/tmp", 0), K_EPERM,
                 "priv: mount denied");
    expect_errno(v7_umount("/dev/hd0e"), K_EPERM, "priv: umount denied");
    expect_errno(v7_stime(0), K_EPERM, "priv: stime denied");
    expect_errno(v7_mknod("/tmp/s574_mknod", 0020644, (1 << 8) | 2), K_EPERM,
                 "priv: mknod denied");
    expect_errno(raw_syscall4(52, 0, 0, 0, 0), K_EPERM,
                 "priv: sysphys denied");
    expect_errno(raw_syscall4(53, 1, 0, 0, 0), K_EPERM,
                 "priv: syslock denied");
    expect_errno(v7_rtcall(2, 0, (int)(long)ts, 0, 0, 0), K_EPERM,
                 "priv: clock_settime denied");
    memset(&wreq, 0, sizeof(wreq));
    wreq.op = W5_OP_POWER;
    wreq.a0 = W5_POWER_OFF;
    expect_errno(v7_w5sys(&wreq), K_EPERM, "priv: power off denied");
    wreq.op = W5_OP_POWER;
    wreq.a0 = W5_POWER_RESET;
    expect_errno(v7_w5sys(&wreq), K_EPERM, "priv: reset denied");
    expect_errno(v7_link("/tmp/s574_pwlink", "/tmp/s574_pwhard"), K_EPERM,
                 "priv: hardlink via symlink to protected file denied");
    expect_errno(v7_chmod("/tmp/s574_pwlink", 0666), K_EPERM,
                 "priv: chmod via symlink to protected file denied");
    expect_errno(v7_chown("/tmp/s574_pwlink", TEST_UID, TEST_UID), K_EPERM,
                 "priv: chown via symlink denied");
}

static void test_privileged_syscalls(void)
{
    (void)v7_unlink("/tmp/s574_pwlink");
    (void)v7_unlink("/tmp/s574_pwhard");
    (void)v7_unlink("/tmp/s574_mknod");
    expect_true(v7_symlink("/etc/passwd", "/tmp/s574_pwlink") == 0,
                "priv: create symlink to protected file");
    expect_true(run_child(child_privileged_syscalls) == 0,
                "priv: non-root privileged syscalls child");
    (void)v7_unlink("/tmp/s574_pwlink");
    (void)v7_unlink("/tmp/s574_pwhard");
    (void)v7_unlink("/tmp/s574_mknod");
}

static void child_chroot_symlink(void)
{
    char buffer[8];
    int fd;
    int n;

    expect_true(v7_chroot("/tmp/s574jail") == 0, "jail: chroot");
    expect_true(v7_chdir("/") == 0, "jail: chdir to jail root");
    fd = v7_open("/abs", V7_O_RDONLY);
    expect_errno(fd, K_ENOENT, "jail: absolute symlink cannot escape chroot");
    if (fd >= 0) {
        v7_close(fd);
    }
    fd = v7_open("/rel", V7_O_RDONLY);
    expect_errno(fd, K_ENOENT, "jail: relative symlink cannot escape chroot");
    if (fd >= 0) {
        v7_close(fd);
    }
    fd = v7_open("/good", V7_O_RDONLY);
    n = fd >= 0 ? v7_read(fd, buffer, sizeof(buffer)) : -1;
    if (fd >= 0) {
        v7_close(fd);
    }
    expect_true(n == 6 && memcmp(buffer, "JAILOK", 6) == 0,
                "jail: in-jail absolute symlink resolves");
}

static void test_chroot_symlink(void)
{
    (void)v7_unlink("/tmp/s574jail/abs");
    (void)v7_unlink("/tmp/s574jail/rel");
    (void)v7_unlink("/tmp/s574jail/good");
    (void)v7_unlink("/tmp/s574jail/inner");
    if (v7_mknod("/tmp/s574jail", V7_S_IFDIR | 0755, 0) < 0) {
        expect_true(v7_errno == K_EEXIST, "jail: create jail directory");
    }
    expect_true(write_text("/tmp/s574jail/inner", "JAILOK", 0644) == 0,
                "jail: create inner file");
    expect_true(v7_symlink("/etc/passwd", "/tmp/s574jail/abs") == 0,
                "jail: create absolute escape symlink");
    expect_true(v7_symlink("../../etc/passwd", "/tmp/s574jail/rel") == 0,
                "jail: create relative escape symlink");
    expect_true(v7_symlink("/inner", "/tmp/s574jail/good") == 0,
                "jail: create in-jail symlink");
    expect_true(run_child(child_chroot_symlink) == 0,
                "jail: chroot symlink confinement child");
}

static void test_kernel_attack_surface(void)
{
    int scratch[16];
    int bad_gid[1];
    int fd;
    struct reunix_fb_info info;
    struct reunix_fb_blit blit;

    /* profil: the clock handler increments slots in kernel mode, so the
     * buffer must stay inside the 64 MiB user window. */
    expect_errno(raw_syscall4(44, 0x80000000L, 4096, 0, 1), K_EINVAL,
                 "profil: kernel buffer rejected");
    expect_errno(raw_syscall4(44, 0x3fffff0L, 32, 0, 1), K_EINVAL,
                 "profil: buffer crossing user window rejected");
    expect_errno(raw_syscall4(44, 8, 0, 0, 1), K_EINVAL,
                 "profil: zero size with scale rejected");
    expect_true(raw_syscall4(44, (long)scratch, 64, 0, 0x10000L) == 0,
                "profil: valid user buffer accepted");
    (void)raw_syscall4(44, 0, 0, 0, 0);

    /* Syscall argument range checks for 16-bit kernel credentials. */
    bad_gid[0] = 70000;
    expect_errno(v7_setgroups(1, bad_gid), K_EINVAL,
                 "groups: gid above 16-bit range rejected");
    expect_errno(v7_setuid(-1), K_EINVAL, "setuid: negative uid rejected");
    expect_errno(v7_setgid(70000), K_EINVAL,
                 "setgid: gid above 16-bit range rejected");

    /* Device ioctl argument validation. */
    fd = v7_open("/dev/ptym0", V7_O_RDWR);
    if (fd < 0) {
        fail("ioctl: open pty master", fd, v7_errno);
    } else {
        expect_errno(v7_ioctl(fd, V7_TIOCGWINSZ, (void *)0xdeadbeefU),
                     K_EFAULT, "pty: GETWINSZ bad pointer EFAULT");
        expect_errno(v7_ioctl(fd, 0x7fff, NULL), K_ENOTTY,
                     "pty: unknown ioctl ENOTTY");
        v7_close(fd);
    }
    fd = v7_open("/dev/fb0", V7_O_RDWR);
    if (fd < 0) {
        fail("ioctl: open fb0", fd, v7_errno);
    } else {
        expect_errno(v7_ioctl(fd, REUNIX_FB_IOCTL_GET_PROCS,
                              (void *)0xdeadbeefU),
                     K_EFAULT, "fb: GET_PROCS bad pointer EFAULT");
        expect_errno(v7_ioctl(fd, REUNIX_FB_IOCTL_GET_MOUNTS,
                              (void *)0xdeadbeefU),
                     K_EFAULT, "fb: GET_MOUNTS bad pointer EFAULT");
        expect_errno(v7_ioctl(fd, 0x7fff, NULL), K_ENOTTY,
                     "fb: unknown ioctl ENOTTY");
        memset(&blit, 0, sizeof(blit));
        expect_errno(v7_ioctl(fd, REUNIX_FB_IOCTL_BLIT_RECT, &blit),
                     K_EINVAL, "fb: BLIT_RECT zero dimensions rejected");
        expect_true(v7_ioctl(fd, REUNIX_FB_IOCTL_GET_INFO, &info) == 0 &&
                        info.width > 0 && info.height > 0,
                    "fb: GET_INFO valid");
        v7_close(fd);
    }
}

/* ---- syscall argument fuzz ---- */

static unsigned int fuzz_state = 0x5740f00dU;

static unsigned int next_random(void)
{
    fuzz_state ^= fuzz_state << 13;
    fuzz_state ^= fuzz_state >> 17;
    fuzz_state ^= fuzz_state << 5;
    return fuzz_state;
}

static void test_syscall_fuzz(void)
{
    int devnull = v7_open("/dev/null", V7_O_RDWR);
    int tmpfd = v7_open(GRP_FILE, V7_O_RDONLY);
    unsigned char scratch[64];
    struct v7_pollfd pollbuf[64];
    int i;

    memset(scratch, 0, sizeof(scratch));
    memset(pollbuf, 0, sizeof(pollbuf));

    for (i = 0; i < 1500; i++) {
        unsigned int r = next_random();
        int op = (int)(r % 10);
        int fd_choices[6];
        int fd;
        void *ptr_choices[4];
        void *ptr;
        unsigned int len_choices[5] = { 0, 1, 17, 64, 0x7fffffffU };
        unsigned int len;

        fd_choices[0] = -1;
        fd_choices[1] = devnull;
        fd_choices[2] = tmpfd;
        fd_choices[3] = devnull;
        fd_choices[4] = 99;
        fd_choices[5] = (int)(256 + (next_random() & 0xff));
        fd = fd_choices[(r >> 4) % 6];
        ptr_choices[0] = NULL;
        ptr_choices[1] = (void *)1;
        ptr_choices[2] = (void *)0x7ffffff0;
        ptr_choices[3] = scratch;
        ptr = ptr_choices[(r >> 7) % 4];
        len = len_choices[(r >> 10) % 5];
        if (ptr == scratch && len > sizeof(scratch)) {
            len = sizeof(scratch);
        }
        switch (op) {
        case 0:
            (void)v7_read(fd, ptr, (size_t)len);
            break;
        case 1:
            (void)v7_write(fd, ptr, (size_t)len);
            break;
        case 2:
            (void)v7_lseek(fd, (int32_t)(r & 0xffff), (int)((r >> 12) % 5) - 1);
            break;
        case 3:
            (void)v7_ioctl(fd, (int)(r & 0xffff), ptr);
            break;
        case 4:
            (void)v7_stat((const char *)ptr, (struct v7_stat *)ptr);
            break;
        case 5:
            (void)v7_open((const char *)ptr, (int)(r & 3));
            break;
        case 6:
            (void)v7_fstat(fd, ptr);
            break;
        case 7:
            (void)v7_dup(fd);
            break;
        case 8:
            (void)v7_fcntl(fd, (int)(r & 0xff), (int)r);
            break;
        case 9:
            if (ptr == scratch) {
                (void)v7_poll(pollbuf, r & 0x3f, 0);
            } else {
                (void)v7_poll((struct v7_pollfd *)ptr, 1, 0);
            }
            break;
        }
    }
    /* Explicit zero-length / oversized poll inputs and futex pointer bounds. */
    (void)v7_poll(NULL, 0, 0);
    (void)v7_poll((struct v7_pollfd *)0x7ffffff0, 8, 0);
    (void)v7_poll(pollbuf, 1000, 0);
    (void)v7_futex((uint32_t *)0x7ffffff0, V7_FUTEX_WAKE, 1);
    (void)v7_futex((uint32_t *)scratch, 99, 0);
    (void)v7_mmap_raw((const struct v7_mmap_req *)0x7ffffff0);
    if (devnull >= 0) {
        v7_close(devnull);
    }
    if (tmpfd >= 0) {
        v7_close(tmpfd);
    }
    pass("fuzz: 1500 adversarial syscall argument calls survived");
}

/* ---- network syscall argument fuzz ---- */

static void test_network_fuzz(void)
{
    struct v7_sock_req req;
    int i;

    for (i = 0; i < 400; i++) {
        unsigned int r = next_random();
        memset(&req, 0, sizeof(req));
        req.op = (int)(r % 25) - 2;
        req.a0 = (int)(next_random() % 5);
        req.a1 = (int)next_random();
        req.a2 = (int)(next_random() & 0xffff);
        if ((r & 3) == 1) {
            req.out_fds = (int *)0x7ffffff0;
        }
        if ((r & 7) == 2) {
            req.buf = (void *)0x7ffffff0;
        }
        req.path[0] = (char)(next_random() & 0x7f);
        req.path[1] = (char)(next_random() & 0x7f);
        (void)v7_socketcall(&req);
    }
    expect_errno(v7_socketcall((const struct v7_sock_req *)0x7ffffff0), K_EFAULT,
                 "fuzz: bad socketcall request pointer rejected");
    pass("fuzz: 400 malformed socketcall requests survived");
}

static void stage(const char *text)
{
    v7_write(1, "STAGE ", 6);
    v7_write(1, text, (size_t)strlen(text));
    v7_write(1, "\n", 1);
}

int main(void)
{
    v7_write(1, "ENTER MAIN\n", 11);
    printf("ISSUE574 GUEST SECURITY START\n");
    stage("groups");
    test_groups();
    stage("drop");
    expect_true(run_child(child_drop_privileges) == 0, "drop: privilege drop child");
    stage("setuid-exec");
    test_setuid_exec();
    stage("ipc");
    test_ipc();
    stage("elf");
    test_elf();
    stage("fs-names");
    test_fs_names();
    stage("privileged");
    test_privileged_syscalls();
    stage("chroot-symlink");
    test_chroot_symlink();
    stage("attack-surface");
    test_kernel_attack_surface();
    stage("syscall-fuzz");
    test_syscall_fuzz();
    stage("network-fuzz");
    test_network_fuzz();
    stage("done");

    if (failures == 0) {
        printf("ISSUE574 ACCEPTANCE PASSED\n");
        return 0;
    }
    printf("FAILURES total=%d\n", failures);
    return 1;
}
