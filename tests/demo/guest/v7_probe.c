/* ReUnix project code; not part of original Research Unix V7.
 * Guest-side decisive demo probe compiled inside the guest by /bin/cc.
 * Modes: stat <path>, hash <path>, write <path> <bytes>, procs, uid */

#include <stdio.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <signal.h>

extern int exit();
extern int fork();
extern int wait();
extern int kill();
extern int getpid();
extern int raw_getpgrp();
extern int raw_setpgid();
extern int getuid();
extern int getgid();
extern int creat();
extern int open();
extern int read();
extern int write();
extern int close();
extern int sleep();
extern int chmod();

int parse_int(s)
char *s; /* NOSONAR: V7 cc is pre-ANSI and rejects ANSI prototypes */
{
    int v;

    v = 0;
    while (*s >= '0' && *s <= '9') {
        v = v * 10 + (*s - '0');
        s++;
    }
    return v;
}

int do_stat(path)
char *path; /* NOSONAR: V7 cc is pre-ANSI and rejects ANSI prototypes */
{
    struct stat st;

    if (stat(path, &st) < 0) {
        printf("STAT path=%s error=stat_failed\n", path);
        return 1;
    }
    printf("STAT path=%s mode=%o uid=%d gid=%d size=%d nlink=%d\n",
           path, st.st_mode & 07777, st.st_uid, st.st_gid,
           (int)st.st_size, st.st_nlink);
    return 0;
}

int do_hash(path)
char *path; /* NOSONAR: V7 cc is pre-ANSI and rejects ANSI prototypes */
{
    unsigned int h;
    unsigned char buf[256];
    int fd;
    int n;
    int i;
    int total;

    h = 0x811c9dc5;
    total = 0;
    fd = open(path, 0);
    if (fd < 0) {
        printf("HASH error=open_failed\n");
        return 1;
    }
    for (;;) {
        n = read(fd, buf, 256);
        if (n <= 0)
            break;
        i = 0;
        while (i < n) {
            h = (h ^ buf[i]) * 16777619;
            i++;
        }
        total += n;
    }
    close(fd);
    printf("HASH size=%d fnv=%d\n", total, h);
    return 0;
}

int do_write(path, size)
char *path; /* NOSONAR: V7 cc is pre-ANSI and rejects ANSI prototypes */
int size; /* NOSONAR: V7 cc is pre-ANSI and rejects ANSI prototypes */
{
    int fd;
    int i;
    int ok;
    unsigned char b;

    fd = creat(path, 0666);
    if (fd < 0) {
        printf("WROTE error=create_failed\n");
        return 1;
    }
    ok = 1;
    i = 0;
    while (i < size) {
        b = (unsigned char)(i % 251);
        if (write(fd, &b, 1) != 1) {
            ok = 0;
            break;
        }
        i++;
    }
    close(fd);
    printf("WROTE size=%d ok=%d\n", size, ok);
    return ok ? 0 : 1;
}

int do_procs()
{
    int pid;
    int st;
    int sig;
    int ecode;
    int me;
    int pg;

    me = getpid();
    pg = raw_getpgrp();
    printf("PROC_SELF pid=%d pgrp=%d\n", me, pg);

    pid = fork();
    if (pid == 0) {
        exit(42);
    }
    if (pid < 0) {
        printf("DEMO_RESULT proc.exit_status FAIL fork_failed\n");
        return 1;
    }
    st = 0;
    wait(&st);
    ecode = (st >> 8) & 0377;
    printf("PROC_EXIT raw=%d exit=%d\n", st, ecode);
    if (ecode == 42)
        printf("DEMO_RESULT proc.exit_status PASS exit_code=42\n");
    else
        printf("DEMO_RESULT proc.exit_status FAIL exit_code=%d\n", ecode);

    if (raw_setpgid(0, me) == 0) {
        pg = raw_getpgrp();
        printf("PROC_PGRP pid=%d pgrp=%d\n", me, pg);
        if (pg == me)
            printf("DEMO_RESULT proc.setpgid PASS pgrp=%d\n", pg);
        else
            printf("DEMO_RESULT proc.setpgid FAIL pgrp=%d pid=%d\n", pg, me);
    } else {
        printf("DEMO_RESULT proc.setpgid FAIL setpgid_syscall_error\n");
    }

    pid = fork();
    if (pid == 0) {
        sleep(60);
        exit(0);
    }
    sleep(1);
    kill(pid, 15);
    st = 0;
    wait(&st);
    sig = st & 0177;
    printf("PROC_SIGNAL raw=%d signal=%d\n", st, sig);
    if (sig == 15)
        printf("DEMO_RESULT proc.signal_kill PASS signal=15\n");
    else
        printf("DEMO_RESULT proc.signal_kill FAIL raw=%d\n", st);
    return 0;
}

int do_setsuid(path)
char *path; /* NOSONAR: V7 cc is pre-ANSI and rejects ANSI prototypes */
{
    if (chmod(path, 04755) < 0) { /* NOSONAR: test fixture sets its own setuid-root probe */
        printf("DEMO_RESULT perm.setuid_chmod FAIL path=%s\n", path);
        return 1;
    }
    printf("DEMO_RESULT perm.setuid_chmod PASS path=%s mode=4755\n", path);
    return 0;
}

int do_uid()
{
    int fd;
    int shadow;

    fd = open("/etc/shadow", 0);
    shadow = (fd >= 0);
    if (fd >= 0)
        close(fd);
    printf("UID uid=%d gid=%d shadow_read=%d\n", getuid(), getgid(), shadow);
    return 0;
}

int main(argc, argv)
int argc; /* NOSONAR: V7 cc is pre-ANSI and rejects ANSI prototypes */
char **argv; /* NOSONAR: V7 cc is pre-ANSI and rejects ANSI prototypes */
{
    char mode;

    if (argc < 2) {
        printf("usage: v7_probe stat|hash|write|procs|uid ...\n");
        return 2;
    }
    mode = argv[1][0];
    if (argv[1][1] == 'e')
        return do_setsuid(argv[2]);
    if (mode == 's')
        return do_stat(argv[2]);
    if (mode == 'h')
        return do_hash(argv[2]);
    if (mode == 'w')
        return do_write(argv[2], parse_int(argv[3]));
    if (mode == 'p')
        return do_procs();
    if (mode == 'u')
        return do_uid();
    printf("unknown mode %s\n", argv[1]);
    return 2;
}
