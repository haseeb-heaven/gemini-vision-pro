# Automated desktop end-to-end validation — tracked defects

Defects found by `tests/e2e/run-all.sh` against the shipped release images.
Every failure stays a FAIL in the report (nothing is skipped).

## KDE 1.1.2 image `v0.1.0-kde112` (sha256 `135dd128…4930`)

- **lock-logout-entries** — the shipped image has no `ORIGINAL Lock Screen (xlock)`
  or `ORIGINAL Log Out (xdm login)` KDE desktop entries under
  `/work/kdehome/Desktop`; its desktop entries only cover the stock KDE apps,
  the hybrid `reunix-*` launchers and the ORIGINAL/hybrid AT&T tools. The
  entries described in `docs/evidence/sysv-lock-logout-launchers.txt` were
  staged after this image was built.
- **logout-hook** — `/work/reunix/bin/reunix-logout.sh` is absent from the
  shipped image (only `/usr/X/bin/xlock` and `/etc/rc2.d/xdm.disabled` are
  present), so Log Out has no xdm hand-back helper in this release.

Both defects belong to the same missing staging step (issue #25 follow-up),
tracked as haseeb-heaven/ReUnix#131; a rebuilt KDE image that runs
`tools/sysv/stage8-kde-session.sh` will satisfy these two checks.

## Verified pass

- `v0.2.0-v10` (ReUnix Research Unix V10 + UDE): 28/28 checks pass.
- `v0.1.2-sysv-desktop` (ReUnix Desktop 1.0 Preview): 8/8 checks pass.
