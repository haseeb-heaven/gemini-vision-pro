# True Unix Conformance Scorecard

Assessment date: 2026-12-28. Repository `haseeb-heaven/reunix`, branch
`feature/agent-b-posix-conformance` based on `develop` `9dc44d6f`, with the
expanded POSIX conformance work in this branch. The three scores below are
**independent** and are not combined into a single percentage.

## A. Historical authenticity

Measured by source provenance and checksum verification (detailed in
`ATT_UNIX_AUTHENTICITY_AUDIT.md`):

| Measure | Result |
| --- | --- |
| Historical checksum manifest | 1,265 files verified with `shasum -c`: **1,265 OK, 0 failures** |
| Byte-identical TUHS Research Unix V7 files | 377 / 1,265 (29.8%) |
| V7/x86 0.8a modified files | 824 |
| V7/x86 0.8a new IA-32 files | 70 |
| Total V7 lineage source files on disk | 1,269 source files + 4 NOTICE files; 201,938 lines (excl. NOTICE) |
| Kernel line | `kernel/` 80 source files / 15,306 lines incl. notice |
| Userland line | `userland/` 415 source files; `utils/` 743; `shell/` 31 |
| Original V7 programs verified running in guest | 10/10 historical probes PASS (sh, ed, sort, grep, sed, awk, cc, make, ar, csh) |
| ReUnix-authored modern code (separate) | 387 C/asm files, 71,469 lines carrying the `ReUnix project code` header; plus GUI, tests, tools, docs |
| System V source lineage | USL SVR4.2 submodule pinned `fe51183e…` (18,621 files, proprietary/unresolved rights) |
| Non-AT&T Unix kernel/userland base | None found in V7 track; modern additions are not historical Unix |

**Authenticity verdict:** genuine Research Unix V7 / V7x86 source base with
verifiable provenance in the V7 track; the modern layer and desktop are new
ReUnix/third-party code. The System V track is genuine AT&T SVR4.2-derived
material subject to licensing caveats.

## B. POSIX conformance (engineering measurement, not certification)

Measured by `tests/conformance/` running C11 probes in the actual ReUnix guest
(no host mocks); counts are from `docs/evidence/posix-conformance/results.json`:

| Metric | Value |
| --- | ---: |
| Total probes | 284 |
| PASS | **272** |
| FAIL | **6** |
| UNSUPPORTED | **6** |
| NOT_RUN | **0** (all declared probes produced a result or build classification) |
| Pass rate (PASS / all probes) | 95.77% |
| Pass rate (PASS / (PASS + FAIL)) | 97.84% |

The expanded suite measures 284 probes across POSIX APIs, error semantics,
utility options and edge cases. The 6 FAIL results are kernel interface gaps
(poll POLLHUP on closed writer, AF_UNIX SOCK_DGRAM socketpair, negative-pgid
kill, WNOHANG wait, and PTY termios/job-control ioctls); the 6 UNSUPPORTED
results are historical V10 utility options (`cat -u`, `cp -f`, `mv -f`,
`mkdir -p`, `mkfifo` mode operand, `touch -c`). The designated POSIX shell is
the ReUnix plain-C11 shell at `/usr/bin/posix-sh`; the preserved Research Unix
V7 Bourne shell remains `/bin/sh` and its historical V7 behaviours are tested
directly by `historical.v7_sh`, not counted as failures. The per-probe
classification is in `POSIX_CONFORMANCE_MATRIX.md`.

Per-category PASS / FAIL / UNSUPPORTED:

| Category | PASS | FAIL | UNSUPPORTED |
| --- | ---: | ---: | ---: |
| process | 19 | 2 | 0 |
| filesystem | 25 | 0 | 0 |
| memory | 5 | 0 | 0 |
| threads | 14 | 0 | 0 |
| ipc | 16 | 2 | 0 |
| networking | 4 | 0 | 0 |
| terminal | 5 | 2 | 0 |
| shell | 80 | 0 | 0 |
| utilities | 73 | 0 | 6 |
| sus (selected areas) | 19 | 0 | 0 |
| xsi | 1 | 0 | 0 |
| historical | 10 | 0 | 0 |
| applications | 1 | 0 | 0 |

**Caveats:** this is a project-authored subset, not VSX-PCTS2016/VSC-PCTS2016;
it does not cover every mandatory POSIX interface or error semantics;
UNSUPPORTED and FAIL results are conformance gaps and are not treated as
passes; the guest is a root single-user environment so permission enforcement
and full networking were not exercised. The six kernel gaps and six historical
utility option gaps are explicit and remain open across ownership boundaries.

## C. SUS / UNIX readiness

Measured against the applicable product standard (UNIX V7 / SUSv4 /
POSIX.1-2017 constituent standards, see `CERTIFICATION_TARGET.md`):

| Requirement area | Demonstrated? | Notes |
| --- | --- | --- |
| Internationalised System Calls and Libraries Extended V4 | **Not demonstrated** | Most probed system-interface subsets pass (272/284 overall), but six kernel interface gaps remain (poll POLLHUP, AF_UNIX SOCK_DGRAM socketpair, negative-pgid kill, WNOHANG wait, PTY termios/job-control ioctls), this is a core subset only, many mandatory interfaces and semantics were not exercised, and no authorized suite ran |
| Commands and Utilities V5 | **Not demonstrated** | Utilities probes 73 PASS and 6 UNSUPPORTED historical option gaps (`cat -u`, `cp -f`, `mv -f`, `mkdir -p`, `mkfifo` mode operand, `touch -c`); shell probes 80/80 PASS against the ReUnix POSIX shell `/usr/bin/posix-sh`, while the preserved V7 `/bin/sh` remains historical `/bin/sh` |
| C Language V2 | **No** | Guest has only K&R V7 `/bin/cc` (rejects ISO `const`; no `<stdint.h>`); no validated ISO C compiler or report — see `C_COMPILER_ON_TARGET.md` |
| Internationalised Terminal Interfaces V2 | **Not demonstrated** | Some `posix_openpt` and terminal probes pass, but `terminal.termios_roundtrip` and `terminal.isatty_pty` fail with ENOTTY on the PTY slave (kernel pty termios/job-control ioctl gap); no terminal database or full terminal-interface validation |
| Optional RBAC | Not assessed | Not present |
| Authorized test suite executed | **No** | No VSX-PCTS2016, VSC-PCTS2016, or Northwood run |
| Certification status | **Not certified** | No TMLA, no Conformance Statement, no product registration |

**Areas demonstrated conformant: 0 of 4 mandatory product-standard areas.**
No SUS/UNIX conformance claim is made. Passing project probes is not UNIX
certification.

## Bottom line

| Score | Status |
| --- | --- |
| A. Historical authenticity | Strong, verifiable V7 / V7x86 provenance; modern additions clearly separated |
| B. POSIX conformance | 272/284 probes PASS (95.77%); 6 FAIL; 6 UNSUPPORTED — partial subset, not conformant |
| C. SUS/UNIX readiness | Not conformant; not certified; 0 of 4 mandatory areas demonstrated |
