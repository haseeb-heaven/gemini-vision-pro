# ReUnix MATE Branding Overlay

This directory provides non-invasive freedesktop `.desktop` branding overlays
for official upstream [MATE Desktop](https://github.com/mate-desktop)
applications running on ReUnix (AT&T / Bell Labs True Unix).

## Naming Policy

Upstream executable names, internal namespaces, package identifiers, and
copyright/license notices are preserved untouched. Only the user-visible
application names, descriptions, and desktop menu entries use the ReUnix
`U`-prefix. The exact spelling is U + CamelCase with the app name's first
letter capitalised — `UNote` (not `Unote`), `UDrive`, `UCalculator`,
`UTerminal`, `UFiles`, `UEditor` — for the wrapper binaries, the `.desktop`
filenames (`UFiles.desktop`, …), the menu labels and the acceptance-test
markers.

These upstream MATE components are the MODERN layer, so each menu entry is
labelled `MODERN - <Branded Name>` (the ORIGINAL and HYBRID entries live in
`tools/sysv/mate/apps/desktop/`):

| Upstream MATE Component | Upstream Executable | ReUnix Branded Name |
| --- | --- | --- |
| Caja | `caja` | `UFiles` |
| Pluma | `pluma` | `UEditor` |
| MATE Terminal | `mate-terminal` | `UTerminal` |
| MATE System Monitor | `mate-system-monitor` | `UMonitor` |
| Eye of MATE | `eom` | `UViewer` |
| Atril | `atril` | `UDocumentViewer` |
| Engrampa | `engrampa` | `UArchive` |
| MATE Calculator | `mate-calc` | `UCalculator` |
| MATE Screenshot | `mate-screenshot` | `UScreenshot` |
| MATE Control Center | `mate-control-center` | `USettings` |
| Mozo | `mozo` | `UMenuEditor` |
