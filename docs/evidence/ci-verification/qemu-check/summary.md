# ReUnix CI suite report

```text
commit sha:      88db7a037512e9f7d0845e1bd778693539839088
selectors:       boot-test kernel-v10-userland kernel-x11-fb userland-qemu filesystem-suite process-model networking-af-unix drivers-console security-kernel-guard
started:         2026-12-27T19:18:37Z
finished:        2026-12-27T19:29:21Z (644s)
totals:          PASS=8 FAIL=1 SKIP=0 UNSUPPORTED=0 BLOCKED=0 NOT_RUN=0 ENVIRONMENT_BLOCKED=0
environment-blocked: 
runner exit:     1
gate exit:       1
```

| Suite | Facet | Tier | Status | Seconds | Detail |
| --- | --- | --- | --- | --- | --- |
| boot-test | boot | qemu | **PASS** | 20 | ok |
| kernel-x11-fb | desktop | qemu | **PASS** | 97 | ok |
| kernel-v10-userland | userland | qemu | **PASS** | 12 | ok |
| networking-af-unix | networking | qemu | **PASS** | 91 | ok |
| process-model | process | qemu | **PASS** | 43 | ok |
| filesystem-suite | filesystem | qemu | **FAIL** | 219 | exit 1; PASS persisted /usr data intact after crash and fsck  |
| drivers-console | drivers | qemu | **PASS** | 14 | ok |
| security-kernel-guard | security | qemu | **PASS** | 95 | ok |
| userland-qemu | userland | qemu | **PASS** | 48 | ok |

Result: **FAIL** — required suites must be PASS; non-PASS required suites are listed above.
