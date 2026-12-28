# ReUnix conformance test infrastructure

This directory contains the C11 POSIX/SUS probe suite and its runner. Probes
are cross-compiled for IA-32, injected into a copy of the ReUnix V7 disk image,
and executed inside the actual ReUnix guest under QEMU. No host mocks are used.

This is an **engineering measurement**; it is not The Open Group's authorized
VSX-PCTS2016 / VSC-PCTS2016 or Northwood certification campaign and does not
grant POSIX or UNIX certification.

## Layout

```text
tests/conformance/
├── cases/                 C11 probes, compiled and executed independently
│   ├── conf_test.h        shared check macros
│   ├── process/           fork/exec/wait, env, signals, groups
│   ├── filesystem/        file I/O, stat, dirs, links, chmod, locks
│   ├── memory/            mmap, mprotect, shared memory, malloc
│   ├── threads/           pthread mutex/cond/TLS/create/rwlock
│   ├── ipc/               pipes, AF_UNIX, poll, select, SysV IPC
│   ├── networking/        AF_INET loopback, DNS, inet_addr
│   ├── terminal/          PTYs, termios, job control
│   ├── sus/               locale, C99 types, dlopen, realtime, access
│   ├── xsi/               XSI headers/interfaces
│   ├── historical/        (reserved; historical checks live in guest/historical.sh)
│   └── applications/      application-level C11 probe
├── guest/                 shell probes executed by the preserved V7 /bin/sh
│   ├── shell_posix.sh     ReUnix POSIX shell probes (/usr/bin/posix-sh)
│   ├── shell_posix_more.sh  extended POSIX shell semantics probes
│   ├── utilities.sh
│   ├── utilities_more.sh  POSIX utility option probes
│   └── historical.sh      historical V7 /bin/sh and V7 tools
├── runner/
│   ├── run-conformance.sh host driver: build, inject, boot, parse, report
│   └── report.py          results.json / results.md / results.html generator
└── reports/               optional archived report location (generated output defaults to build-x86/conformance)
```

## One-command workflow

From the repository root:

```sh
tests/conformance/runner/run-conformance.sh
```

The runner will:

1. Build host tools, the sysroot, and the ReUnix V7 image if missing
   (`tests/conformance/runner/run-conformance.sh` accepts `--no-build` to skip).
2. Identify the build (`git rev-parse HEAD`), image SHA-256, and QEMU version.
3. Compile each `cases/**/*.c` with
   `build-x86/sysroot/bin/i386-trueunix-cc`; a build failure is recorded as
   `UNSUPPORTED` (with the compiler error) rather than as a skip or pass.
4. Boot a temporary copy of the image with QEMU (`-nic none`, headless serial),
   run every compiled probe and the guest shell scripts, and collect exit status
   and diagnostics.
5. Write `build-x86/conformance/results.json`, `results.md`, `results.html`,
   `journal.log`, `build.log`, and `meta.json`.
6. Print `CONFORMANCE: total=… pass=… fail=… unsupported=… not_run=…`.

Options:

```sh
--output DIR       output directory (default: build-x86/conformance)
--baseline FILE    previous results.json; records PASS -> non-PASS regressions
--no-build         reuse existing image/sysroot/tools
CONF_QEMU_TIMEOUT  seconds to wait for guest completion (default 240)
REUNIX_IMAGE       override image path
```

Result classification:

- `PASS` — probe built and ran, exit status 0.
- `FAIL` — probe built and ran, nonzero exit status or missing guest result.
- `UNSUPPORTED` — probe did not compile against the target sysroot (missing
  header/type/function) or the shell script found the utility missing.
- `NOT_RUN` — expected result was never reached (always reported separately,
  never counted as PASS).

## Regression tracking

Save a baseline and compare future runs:

```sh
cp build-x86/conformance/results.json /tmp/conformance-baseline.json
tests/conformance/runner/run-conformance.sh --baseline /tmp/conformance-baseline.json
```

Any probe that passed in the baseline and now fails or is unsupported is
listed under `regressions` in `results.json` and `results.md`.

## Evidence

The committed evidence from the audited run is in
`docs/evidence/posix-conformance/` (`results.json`, `results.md`,
`results.html`, `journal.log`, `build.log`, `meta.json`). To refresh it:

```sh
tests/conformance/runner/run-conformance.sh --no-build
cp build-x86/conformance/results.json docs/evidence/posix-conformance/
cp build-x86/conformance/results.md docs/evidence/posix-conformance/
cp build-x86/conformance/results.html docs/evidence/posix-conformance/
cp build-x86/conformance/build.log docs/evidence/posix-conformance/
cp build-x86/conformance/work/clean.log docs/evidence/posix-conformance/journal.log
cp build-x86/conformance/work/meta.json docs/evidence/posix-conformance/
```

## Adding a probe

Create `tests/conformance/cases/<category>/<name>.c`; include
`../conf_test.h`, check conditions with `CONF_CHECK`, and return
`conf_finish()`. The runner derives the test id from the path
(`<category>.<name>`), compiles with `-std=c11 -Wall -Wextra
-Werror=implicit-function-declaration`, and classifies build failure as
`UNSUPPORTED`. Use V7-compatible file names of at most 14 characters inside the
guest.

For shell probes, append checks to `guest/utilities.sh` or
`guest/shell_posix.sh` that print
`CONF_RESULT <category>.<name> PASS|FAIL|UNSUPPORTED`. The historical Research
Unix V7 Bourne shell stays `/bin/sh`; the ReUnix POSIX shell is installed as
`/usr/bin/posix-sh` (and `/bin/posixsh`). `guest/shell_posix.sh` invokes that
designated POSIX shell explicitly, while `historical.v7_sh` runs `/bin/sh`.
Keep the outer guest scripts compatible with the historical V7 shell parser
(for example use backticks in the shared utilities probes).

## CI integration

Hosted CI can invoke `tests/conformance/runner/run-conformance.sh` on a runner
with `clang`, `ld.lld`, `cmake`, `python3` and `qemu-system-i386` installed.
The report is suitable as an informational artifact and for baseline
regression gating; it must not be presented as an official POSIX/UNIX
certification result.
