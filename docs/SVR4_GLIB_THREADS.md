# SVR4.2 GLib threads, GPrivate TLS and task completions — diagnosis and fix

- **Target:** AT&T SVR4.2 / UnixWare 1.0, IA-32, 64 MiB guest
- **Scope:** ReUnix user-space pthread layer (`os/user/v7_threads.c`,
  `os/user/v7_posix_extra.c`, `os/user/posix_shim.c`) and the S4 cross compiler
  driver (`tools/w3/i386-reunix-cc`)
- **Test:** `tests/sysv/run-w3-svr4-glib-threads.sh`
- **Prerequisite on develop:** the S4 `sigprocmask` 16-byte signal-set staging
  and the cooperative main-loop `poll()` slicing (PR #636) are already in the
  base; this branch keeps only the thread/TLS delta below.

## What broke in the guest

Small C probes run in the UnixWare 1.0 guest while diagnosing the failure:

| Probe | Result before the fix |
| --- | --- |
| 40 `GPrivate`/`pthread_key_create` keys set from four `g_thread_new` workers | GLib aborts: `Unexpected error from C library during 'pthread_setspecific': Invalid argument` — the TLS slot table held only 16 keys |
| `GThreadPool` / `GTask` with more than a few threads | The thread table held only 8 slots while GLib's GTask pool requests 10 (`G_TASK_POOL_SIZE`) plus the `pool-spawner` and `gmain` worker threads |
| `pthread_cond_timedwait` | Polled with `nanosleep()`, blocking the whole process instead of yielding to the cooperative scheduler |
| `_Thread_local` compiled with native i386 TLS (`%gs`-relative) | `Segmentation Fault` — the guest has no per-thread `%gs` base |
| `pthread_sigmask` / `g_type_class_ref(G_TYPE_TASK)` | `Segmentation Fault` (raw sigprocmask with a 32-bit set); fixed on develop by #636 |
| `g_main_loop_run()` waiting for a GTask completion | blocking `poll()` starved worker threads; fixed on develop by #636 |

## Fixes in this branch

- `os/user/v7_threads.c`
  - 32 thread slots (up from 8) and 128 TLS keys (up from 16).
  - Key allocation reuses freed slots, `pthread_key_create` destructors run on
    thread exit (up to four passes), and `pthread_key_delete` frees the key.
  - Detached threads are reclaimed once finished; thread stacks keep the i386
    ABI 16-byte alignment on entry.
  - Emulated TLS runtime `__emutls_get_address` implements clang's
    `-femulated-tls` ABI per user-space thread (storage copied from the
    variable template on first use and freed when the thread exits).
- `os/user/posix_shim.c`
  - `pthread_key_create` uses the key table with destructors.
- `os/user/v7_posix_extra.c`
  - Cooperative `pthread_cond_timedwait` (yields while multi-threaded, keeps
    the `nanosleep` fallback for a single thread), real `pthread_detach`, and
    `pthread_key_delete` through the shared key table.
- `tools/w3/i386-reunix-cc`
  - Adds `-femulated-tls` when targeting `build-x86/sysroot-s4`, since native
    `%gs` TLS cannot be set up in the UnixWare 1.0 guest.
- `tools/w3/build-svr4-chain.sh`
  - Builds the three guest probes `w3threads`, `w3tlstest`, `w3glibthreads`.
- `os/user/cmd_w3_s4_glib_threads_test.c`,
  `os/user/cmd_w3_s4_tls_test.c`, `os/user/cmd_w3_s4threads_test.c`,
  `tests/sysv/run-w3-svr4-glib-threads.sh` — regression probes and runner.

## Verification

```sh
sh tools/w3/build-svr4-sysroot.sh
sh tools/w3/build-svr4-chain.sh all
sh tools/w3/build-svr4-gtk.sh glib
sh tests/sysv/run-w3-svr4-glib-threads.sh
cmake -S . -B build && cmake --build build && ctest --test-dir build --output-on-failure
```

Host: `ctest` 52/52 passed.

Guest (UnixWare 1.0, 64 MiB):

```
REUNIX_S4_THREADS counter=200 ret1=110 ret2=220 self=1
REUNIX_S4_TIMEDWAIT rc=0
REUNIX_S4_THREADS_OK
REUNIX_S4_TLS main=7 tag=main r1=101 r2=201 errors=0
REUNIX_S4_TLS_OK
REUNIX_GLIB_THREADS sigmask=ok
REUNIX_GLIB_THREADS keys=ok
REUNIX_GLIB_THREADS join r1=11 r2=22 r3=33 r4=44
REUNIX_GLIB_THREADS pool count=8 tls_sum=836
REUNIX_GLIB_THREADS gtask done=1 value=1077
REUNIX_GLIB_THREADS_OK
PASS raw-pthread
PASS emutls-thread-local
PASS glib-threads
PASS guest-exit
```

The native-TLS negative control (same `_Thread_local` test compiled without
`-femulated-tls`) segfaults in the guest, confirming why the S4 driver selects
emulated TLS.
