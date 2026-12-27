# UNIX Certification Roadmap and POSIX.1-2017 Gap Analysis

Assessment date: 2026-12-27. Baseline: ReUnix Original (Research Unix V7/V10)
IA-32 guest, commit `0affae33` plus the realtime/i18n branch; results in
`docs/evidence/posix-conformance/results.json` (131 probes: 120 PASS, 11 FAIL,
0 UNSUPPORTED).

Target selected in `CERTIFICATION_TARGET.md`: **POSIX.1-2017 / SUSv4 / Base
Specifications Issue 7**, **UNIX V7 Product Standard** mode, with The Open
Group Northwood suites (VSX4, VSX5, VSC5, VSTH, VSRT, VSU5, optional VSRBAC).
SUSv5 / POSIX.1-2024 / ISO/IEC/IEEE 9945:2026 has no approved UNIX
certification mode yet and is a later alignment step.

ReUnix is **not certified** and must not claim UNIX certification or POSIX
conformance until an authorized campaign is passed and The Open Group
registers the product.

## 1. Current status of the measured gaps

The original audit (commit `0cba1c3`, 127 probes: 85 PASS / 18 FAIL /
24 UNSUPPORTED) drove Phases 2 and 3. The current 131-probe measurement is:

| Original gap item | Current state |
| --- | --- |
| 1. Functional defects (`dup2`, `opendir(".")`, `/./` and `/../` paths, `poll` timeouts, locale fallback, `grep -E`, `od`) | **Closed** — all corresponding probes PASS |
| 2. Thin userland wrappers (`link`, `rmdir`, `getcwd`, `setenv`/`unsetenv`, `getpgrp`/`setpgid`/`setsid`, `access` error paths) | **Closed** — probes PASS |
| 3. Missing headers/constants (`<termios.h>`, `<sys/select.h>`, `<sys/ipc.h>`, `<sys/msg.h>`, `<sys/sem.h>`, `<sys/shm.h>`, `<netdb.h>`, `<wchar.h>`, `<sys/resource.h>`, `<ulimit.h>`, etc.) | **Closed for the probe set** — 0 UNSUPPORTED; full SUS header/constant audit still not done |
| 4. POSIX shell gap (`$(...)`, arithmetic expansion, `${var:-word}`, `${#var}`, `${var#pat}`, `${var%pat}`, functions, `set --`, `command -v`, `set -C`, pipeline status) | **Remaining (11 FAIL probes)** — all are the preserved Research Unix V7 `/bin/sh`; deliberate authentic V7 behaviour, not ReUnix-code defects. Closing it requires a POSIX-conformant plain C shell alongside the historical V7 shell (or a documented downstream change keeping pristine V7 source). The probes are not weakened |
| 5. Threading (`pthread_t`, `pthread_create`, `pthread_join`, rwlocks) | **Closed** — user-space pthreads, rwlocks, TLS, and tick preemption PASS |
| 6. Filesystem semantics (symlinks, FIFOs, fcntl record locking, directory streams, path handling) | **Closed for the probe set** — probes PASS; POSIX permission edge cases still unprobed (single-user root guest) |
| 7. POSIX signals and process groups/sessions | **Closed for the probe set** — `sigaction`, `sigprocmask`, `raise`, process groups and sessions PASS; full signal edge-case audit remains |
| 8. SysV IPC and `select()` | **Closed** — shm/msg/sem and select probes PASS |
| 9. Terminal (`termios`, `posix_openpt`, `grantpt`/`unlockpt`/`ptsname`, job control) | **Closed for the probe set** — probes PASS over the V7 PTY driver; terminal databases not validated |
| 10. Networking beyond loopback (full TCP/IP stack, NIC drivers, DNS) | **Remaining** — AF_INET is loopback-only and no external network was exercised (`-nic none`) |
| 11. Realtime interfaces (`clock_gettime`, timers) | **Closed for the probe set** — kernel `sys_rtcall` (syscall 75) + userland: `clock_gettime`/`clock_getres`/`nanosleep`/`clock_nanosleep`, POSIX timers with SIGEV_SIGNAL/SIGEV_NONE, 60 Hz tick resolution — `sus.rt_timers` PASS; realtime queued signals/SA_SIGINFO remain unprobed/absent |
| 12. Internationalisation (real locales, wide characters, iconv, `nl_langinfo`) | **Closed for C/POSIX** — real C and POSIX locale records, `setlocale`, `localeconv`, all standard `nl_langinfo` items, locale-driven ctype/case and `strftime`; iconv UTF-8/ASCII/Latin-1/UTF-16 — `sus.locale_data` and `sus.iconv_test` PASS; locale databases beyond C/POSIX remain |
| 13. Utilities and C compiler | **Partially closed** — utilities probes 38/38 PASS (incl. `getconf`, `locale`, `mkfifo`, `env`, `grep -E`, `od`); validated ISO C compiler (C Language V2) on the target remains. Guest check confirms only K&R V7 `/bin/cc` is present (ISO `const` rejected, no `<stdint.h>`); blockers and plain-C options recorded in `C_COMPILER_ON_TARGET.md` |
| 14. Authorized test campaign | **Remaining** — no Open Group suite obtained or run |

## 2. Ordered execution plan

1. **POSIX shell (M–L):** provide a POSIX-conformant plain C shell while keeping
   the historical V7 `/bin/sh` available (range item 4), or document an
   explicit downstream extension of the V7 shell. Re-run the conformance suite
   without weakening any probe.
2. **Authorized test campaign (L + external effort):** obtain the Northwood /
   VSX-PCTS2016 / VSC-PCTS2016 suites and run them against the real target,
   then fix every failure raised by the official suites; the project probes
   are only an engineering subset.
3. **Broaden the untested SUS surface (L):** error semantics, EINTR, FD flags,
   signal edge cases and terminal databases; add targeted probes before
   claiming coverage.
4. **Kernel-dependent remaining work (L):** full TCP/IP stack and NIC drivers
   (item 10), locale databases beyond C/POSIX (item 12), and a validated ISO C
   compiler environment (item 13; on-target blockers in `C_COMPILER_ON_TARGET.md`).
5. **Then consider SUSv5 alignment** once Open Group approves a UNIXV8 mode.

## 3. Formal certification preparation checklist

From the *Guide to UNIX V7 Certification* and the *UNIX V7 Testing Checklist*
(see `CERTIFICATION_TARGET.md` for URLs):

- [ ] **Product description** — name, version, supported hardware
  (IA-32 PC / QEMU configuration), software configuration, documentation set.
- [ ] **Product Standard selection** — UNIX V7 plus constituent Product
  Standards: Internationalised System Calls and Libraries Extended V4,
  Commands and Utilities V5, C Language V2, Internationalised Terminal
  Interfaces V2 (optional RBAC).
- [ ] **Trademark and agreements** — Open Brand Trademark License Agreement
  (TMLA) and royalty agreement; Open Brand fees per the published schedule
  (TMLA US$2,500, annual licence, per-standard registration US$800, annual
  renewal US$400; independent of any laboratory fees).
- [ ] **Test campaign definition** — submit the UNIXV7 test campaign
  definition form before testing.
- [ ] **Test suite selection** — current Northwood suites in UNIX V7 mode:
  VSX4 4.8.1NW, VSX5 5.4.1NW, VSC5 5.4.1NW, VSTH 5.6.1NW, VSRT 5.5.1NW,
  VSU5 5.3.21NW, optional VSRBAC 1.2; validated C compiler suite for C
  Language V2 (CVSA or Plum Hall).
- [ ] **Conformance Statements** — complete the constituent CSQs via the Open
  Group CSQ system.
- [ ] **Test journals and result explanations** — run on the actual ReUnix
  target (not the Linux/macOS host), retain full journals and signed `vrpt`
  summary pages, and explain any failures or waivers.
- [ ] **Certification review and registration** — The Open Group reviews the
  submission, grants certification, and the product is registered; only then
  may the UNIX mark be used.
- [ ] **Renewals/updates** — follow renewal and certified-product-update
  procedures for later releases.

For open-source projects, The Open Group offers a 12-month free licence for
the POSIX test suites via conformance-at-opengroup.org (as stated on the
VSX-PCTS2016 page); a corporate sponsor may be required for the UNIX
certification programme — contact The Open Group first.

## 4. Not done in this change

- No official Open Group test suite was obtained or run.
- The Sortix `os-test` integration requested in the issue comment is a
  follow-up; it is an engineering benchmark and must remain separate from
  formal POSIX/SUS certification.
- No claim of certification, registration, or trademark use is made.
