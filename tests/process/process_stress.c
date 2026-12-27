/* ReUnix project code; not part of original Research Unix V7. */
/* Process-model stress and fault tests for issue #577 (Agent A2):
 * fork/exec/exit/reap loops, orphan and zombie reparenting, signal delivery
 * under load, repeated process-table exhaustion and a multi-process
 * fork/exit storm. */

#include "process_util.h"

static volatile int s_hits;

static void s_handler(void)
{
    s_hits++;
}

static void pause_forever(void)
{
    for (;;)
        (void)t_pause();
}

/* Reap one child and require an exit code. */
static void expect_exit(int pid, int want)
{
    int st = 0;
    int rc = v7_wait(&st);

    if (rc != pid)
        t_fail("wait returned wrong pid");
    if (T_WIFSIGNALED(st) || T_WEXIT(st) != want)
        t_fail("child exit status mismatch");
}

/* 1. fork/exec/exit/reap and failed-exec lifecycles, then no slot leak. */
static void test_exec_loop(void)
{
    struct reunix_proc_table before;
    struct reunix_proc_table after;
    int i;

    t_get_procs(&before);
    for (i = 0; i < 120; i++) {
        int pid = v7_fork();
        if (pid < 0)
            t_fail("exec loop fork");
        if (pid == 0) {
            char *const av[] = { "pstexec", "7", NULL };
            char *const ev[] = { NULL };
            v7_execve("/bin/pstexec", av, ev);
            v7_exit(99);
        }
        expect_exit(pid, 7);
    }
    t_get_procs(&after);
    if (after.count != before.count)
        t_fail("exec loop leaked process slots");
    t_write(1, "STRESS exec reap loop ok\n");

    /* A failed exec must leave the calling process alive. */
    for (i = 0; i < 40; i++) {
        int pid = v7_fork();
        if (pid < 0)
            t_fail("failed exec fork");
        if (pid == 0) {
            char *const av[] = { "missing", NULL };
            char *const ev[] = { NULL };
            v7_execve("/bin/no-such-file", av, ev);
            v7_exit(v7_errno == T_ENOENT ? 0 : 1);
        }
        expect_exit(pid, 0);
    }
    t_write(1, "STRESS failed exec lifecycle ok\n");
}

/* 2. Orphaned grandchild is reparented to init (pid 1). */
static void test_orphan(void)
{
    int p[2];
    int pid_a;
    int report[2];
    int st = 0;
    int rc;
    int n;
    struct reunix_proc_table table;
    int tries;

    if (v7_pipe(p) < 0)
        t_fail("orphan pipe");
    pid_a = v7_fork();
    if (pid_a < 0)
        t_fail("orphan fork");
    if (pid_a == 0) {
        int pid_g;
        v7_close(p[0]);
        pid_g = v7_fork();
        if (pid_g < 0)
            v7_exit(50);
        if (pid_g == 0) {
            int mine = v7_getpid();
            int myppid;
            /* Give the parent time to exit and reparent us. */
            t_delay(1);
            myppid = t_getppid();
            v7_write(p[1], &myppid, sizeof(myppid));
            v7_write(p[1], &mine, sizeof(mine));
            v7_exit(9);
        }
        v7_exit(0);
    }
    v7_close(p[1]);
    rc = v7_wait(&st);
    if (rc != pid_a || T_WEXIT(st) != 0)
        t_fail("orphan immediate parent status");
    n = 0;
    while (n < (int)sizeof(report)) {
        int got = (int)v7_read(p[0], (char *)report + n,
            sizeof(report) - (unsigned)n);
        if (got <= 0)
            break;
        n += got;
    }
    v7_close(p[0]);
    if (n != (int)sizeof(report))
        t_fail("orphan did not report ppid");
    if (report[0] != 1)
        t_fail("orphan grandchild was not reparented to pid 1");
    t_write(1, "STRESS orphan reparented to init ok\n");

    /* init (pid 1) must reap the reparented zombie eventually. */
    for (tries = 0; tries < 60; tries++) {
        t_get_procs(&table);
        if (t_find_proc(&table, report[1]) == NULL)
            break;
        t_delay(1);
    }
    if (t_find_proc(&table, report[1]) != NULL)
        t_fail("init did not reap reparented orphan zombie");
    t_write(1, "STRESS orphan reaped by init ok\n");
}

/* 3. A zombie child left behind by an exiting parent is reparented to init
 *    and reaped there as well. */
static void test_zombie_reparent(void)
{
    int p[2];
    int pid_a;
    int gpid = 0;
    int st = 0;
    int rc;
    struct reunix_proc_table table;
    const struct reunix_proc_entry *e;
    int tries;

    if (v7_pipe(p) < 0)
        t_fail("zombie reparent pipe");
    pid_a = v7_fork();
    if (pid_a < 0)
        t_fail("zombie reparent fork");
    if (pid_a == 0) {
        int pid_g;
        v7_close(p[0]);
        pid_g = v7_fork();
        if (pid_g < 0)
            v7_exit(51);
        if (pid_g == 0)
            v7_exit(42);
        /* Wait until the child is a zombie, then exit without reaping it. */
        for (tries = 0; tries < 2000; tries++) {
            t_get_procs(&table);
            e = t_find_proc(&table, pid_g);
            if (e != NULL && e->state == T_PROC_SZOMB)
                break;
        }
        if (e == NULL || e->state != T_PROC_SZOMB)
            v7_exit(52);
        v7_write(p[1], &pid_g, sizeof(pid_g));
        v7_exit(0);
    }
    v7_close(p[1]);
    rc = v7_wait(&st);
    if (rc != pid_a || T_WEXIT(st) != 0)
        t_fail("zombie reparent parent status");
    rc = (int)v7_read(p[0], &gpid, sizeof(gpid));
    v7_close(p[0]);
    if (rc != (int)sizeof(gpid) || gpid <= 0)
        t_fail("zombie reparent did not report grandchild pid");
    for (tries = 0; tries < 60; tries++) {
        t_get_procs(&table);
        if (t_find_proc(&table, gpid) == NULL)
            break;
        t_delay(1);
    }
    if (t_find_proc(&table, gpid) != NULL)
        t_fail("init did not reap reparented zombie child");
    t_write(1, "STRESS zombie reparented and reaped ok\n");
}

/* 4. Signal delivery under load: several children concurrently wait for
 *    handler-delivered SIGINT round after round. */
static void test_signal_storm(void)
{
    enum { NWORK = 8, ROUNDS = 15 };
    int ready[2];
    int pids[10];
    int w;
    int r;
    char byte;
    int st = 0;

    if (v7_pipe(ready) < 0)
        t_fail("signal storm pipe");
    for (w = 0; w < NWORK; w++) {
        int pid = v7_fork();
        if (pid < 0)
            t_fail("signal storm fork");
        if (pid == 0) {
            v7_close(ready[0]);
            for (r = 0; r < ROUNDS; r++) {
                int spins = 0;
                char tag = (char)('A' + w);
                s_hits = 0;
                if (t_signal(T_SIGINT, (int)s_handler) < 0)
                    v7_exit(70);
                if (v7_write(ready[1], &tag, 1) != 1)
                    v7_exit(71);
                while (s_hits == 0 && spins < 5000) {
                    (void)t_pause();
                    spins++;
                }
                if (s_hits != 1)
                    v7_exit(72);
            }
            v7_exit(5);
        }
        pids[w] = pid;
    }
    v7_close(ready[1]);
    for (r = 0; r < ROUNDS; r++) {
        for (w = 0; w < NWORK; w++) {
            int idx;
            if (v7_read(ready[0], &byte, 1) != 1)
                t_fail("signal child did not report ready");
            idx = (int)(byte - 'A');
            if (idx < 0 || idx >= NWORK)
                t_fail("signal ready tag out of range");
            if (v7_kill(pids[idx], T_SIGINT) != 0)
                t_fail("signal storm kill");
        }
    }
    v7_close(ready[0]);
    for (w = 0; w < NWORK; w++) {
        int rc = v7_wait(&st);
        if (rc < 0)
            t_fail("signal storm wait");
        if (T_WIFSIGNALED(st) || T_WEXIT(st) != 5)
            t_fail("signal storm worker status");
    }
    t_write(1, "STRESS signal handlers under load ok\n");

    /* Default-action SIGTERM to a crowd of paused children. */
    for (w = 0; w < 10; w++) {
        int pid = v7_fork();
        if (pid < 0)
            t_fail("term storm fork");
        if (pid == 0)
            pause_forever();
        pids[w] = pid;
    }
    t_delay(1);
    for (w = 0; w < 10; w++)
        if (v7_kill(pids[w], T_SIGTRM) != 0)
            t_fail("term storm kill");
    for (w = 0; w < 10; w++) {
        int st = 0;
        int rc = v7_wait(&st);
        int found = 0;
        int i;
        if (rc < 0)
            t_fail("term storm wait");
        for (i = 0; i < 10; i++)
            if (pids[i] == rc)
                found = 1;
        if (!found)
            t_fail("term storm wait returned unexpected pid");
        if (!T_WIFSIGNALED(st) || T_WTERMSIG(st) != T_SIGTRM)
            t_fail("default signal termination status");
    }
    t_write(1, "STRESS default signal termination under load ok\n");
}

/* 5. Repeated process-table exhaustion and recovery. */
static void test_table_cycles(void)
{
    struct reunix_proc_table base;
    int round;

    t_get_procs(&base);
    for (round = 0; round < 3; round++) {
        int pids[220];
        int n = 0;
        int i;
        int pid;

        for (;;) {
            pid = v7_fork();
            if (pid < 0) {
                if (v7_errno != T_EAGAIN)
                    t_fail("table exhaustion fork must fail EAGAIN");
                break;
            }
            if (pid == 0)
                pause_forever();
            if (n >= (int)(sizeof(pids) / sizeof(pids[0])))
                t_fail("process table larger than expected");
            pids[n++] = pid;
        }
        if (n < 50)
            t_fail("process table capacity unexpectedly small");
        for (i = 0; i < n; i++)
            if (v7_kill(pids[i], T_SIGKIL) < 0 && v7_errno != T_ESRCH)
                t_fail("kill during table exhaustion");
        for (i = 0; i < n; i++) {
            int st = 0;
            int rc = v7_wait(&st);
            if (rc < 0)
                t_fail("reap during table exhaustion");
            if (!T_WIFSIGNALED(st) || T_WTERMSIG(st) != T_SIGKIL)
                t_fail("table exhaustion child signal status");
        }
        {
            struct reunix_proc_table after;
            t_get_procs(&after);
            if (after.count != base.count)
                t_fail("process slot leak after table exhaustion round");
        }
    }
    t_write(1, "STRESS process table exhaustion cycles ok\n");
}

/* 6. Multi-level fork/exit storm: children each manage grandchildren. */
static void test_fork_storm(void)
{
    enum { NC = 12, NG = 4 };
    int pids[NC];
    int c;
    int g;
    int st = 0;

    for (c = 0; c < NC; c++) {
        int pid = v7_fork();
        if (pid < 0)
            t_fail("storm fork");
        if (pid == 0) {
            int gpids[NG];
            int i;
            for (g = 0; g < NG; g++) {
                int gp = v7_fork();
                if (gp < 0)
                    v7_exit(80);
                if (gp == 0)
                    v7_exit(g + 1);
                gpids[g] = gp;
            }
            for (g = 0; g < NG; g++) {
                int gst = 0;
                int rc = v7_wait(&gst);
                int found = 0;
                for (i = 0; i < NG; i++) {
                    if (gpids[i] == rc) {
                        if (T_WIFSIGNALED(gst) || T_WEXIT(gst) != i + 1)
                            v7_exit(81);
                        gpids[i] = -1;
                        found = 1;
                    }
                }
                if (!found)
                    v7_exit(82);
            }
            v7_exit(0);
        }
        pids[c] = pid;
    }
    {
        int reaped = 0;
        while (reaped < NC) {
            int rc = v7_wait(&st);
            if (rc < 0)
                t_fail("storm wait");
            if (T_WIFSIGNALED(st) || T_WEXIT(st) != 0)
                t_fail("storm child status");
            reaped++;
        }
    }
    t_write(1, "STRESS multi-level fork/exit storm ok\n");
}

/* 7. Signal masks: a blocked signal stays pending until unblocked, but
 *    SIGKILL must never be blockable. */
static void test_sigmask(void)
{
    int pid;
    int st = 0;
    int rc;
    struct reunix_proc_table table;
    int tries;

    pid = v7_fork();
    if (pid < 0)
        t_fail("sigmask fork");
    if (pid == 0) {
        unsigned int set = 1U << (T_SIGINT - 1);
        unsigned int zero = 0;
        int i;

        s_hits = 0;
        if (v7_sigprocmask(2, &set, NULL) != 0)
            v7_exit(60);
        if (t_signal(T_SIGINT, (int)s_handler) < 0)
            v7_exit(61);
        if (v7_kill(v7_getpid(), T_SIGINT) != 0)
            v7_exit(62);
        for (i = 0; i < 2000; i++)
            (void)v7_getpid();
        if (s_hits != 0)
            v7_exit(63);
        if (v7_sigprocmask(2, &zero, NULL) != 0)
            v7_exit(64);
        for (i = 0; i < 2000; i++)
            (void)v7_getpid();
        if (s_hits != 1)
            v7_exit(65);
        v7_exit(0);
    }
    rc = v7_wait(&st);
    if (rc != pid || T_WIFSIGNALED(st) || T_WEXIT(st) != 0)
        t_fail("blocked signal delivery semantics");
    t_write(1, "STRESS signal mask blocks and unblocks ok\n");

    /* SIGKILL cannot be blocked by sigprocmask. */
    pid = v7_fork();
    if (pid < 0)
        t_fail("sigkill mask fork");
    if (pid == 0) {
        unsigned int all = 0xFFFFU;
        long start;

        if (v7_sigprocmask(2, &all, NULL) != 0)
            v7_exit(70);
        start = v7_time(NULL);
        while (v7_time(NULL) - start < 3) {
            /* spin in syscalls until killed or the safety limit */
        }
        v7_exit(71);
    }
    t_delay(1);
    if (v7_kill(pid, T_SIGKIL) != 0)
        t_fail("kill masked child SIGKILL");
    for (tries = 0; tries < 3; tries++) {
        const struct reunix_proc_entry *e;
        t_get_procs(&table);
        e = t_find_proc(&table, pid);
        if (e == NULL || e->state == T_PROC_SZOMB)
            break;
        t_delay(1);
    }
    {
        const struct reunix_proc_entry *e;
        t_get_procs(&table);
        e = t_find_proc(&table, pid);
        if (e != NULL && e->state != T_PROC_SZOMB) {
            rc = v7_wait(&st);
            t_fail("SIGKILL was blocked by sigprocmask");
        }
    }
    rc = v7_wait(&st);
    if (rc != pid || !T_WIFSIGNALED(st) || T_WTERMSIG(st) != T_SIGKIL)
        t_fail("SIGKILL status through sigprocmask");
    t_write(1, "STRESS SIGKILL unblockable ok\n");
}

int main(void)
{
    test_exec_loop();
    test_orphan();
    test_zombie_reparent();
    test_signal_storm();
    test_table_cycles();
    test_fork_storm();
    test_sigmask();
    t_ok("REUNIX_PROC_STRESS_OK");
    return 0;
}
