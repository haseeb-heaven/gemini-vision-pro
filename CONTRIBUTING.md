# Contributing to ReUnix

ReUnix is a research-oriented pure-C project. Keep changes small, reviewable, and explicit about whether they affect historical behavior.

## Development rules

- Use C11 for new and modernized C code.
- Do not add C++ or another implementation language.
- Preserve historical source and notices; never silently overwrite the only upstream copy.
- Prefer adapters, drivers, and new files before changing historical behavior.
- Add or update tests for every behavior change.
- Run the CMake build and CTest suite before committing.

## Branches

- `main`: default branch and primary working/integration branch.
- `master`: legacy stable branch retained for history.
- `feature/*`: focused work branches.

## Commit messages

Use concise conventional prefixes such as `feat:`, `fix:`, `docs:`, `test:`, and `chore:`.

