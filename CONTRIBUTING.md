# Contributing to BlueCore Health AI

Thanks for your interest in improving BlueCore Health AI! This document
covers the workflow for contributing code, docs, or new detection
modules.

## Getting started

1. Fork the repository and clone your fork.
2. Create a branch using one of these naming conventions:
   - `feat/<short-description>` — new functionality
   - `fix/<issue-id>` — bug fixes
   - `docs/<topic>` — documentation-only changes
3. Install dev dependencies: `make install-dev`

## Commit messages

We follow [Conventional Commits](https://www.conventionalcommits.org/):

- `feat:` — a new feature
- `fix:` — a bug fix
- `docs:` — documentation changes only
- `refactor:` — code change that neither fixes a bug nor adds a feature
- `test:` — adding or correcting tests

Example: `fix: correct BGR color comment in FallDetector`

## Before opening a pull request

Run the full local check suite and make sure both pass:

```bash
make lint
make test
```

CI must pass on your PR before it will be reviewed and merged.

## Code style

- PEP 8, with a maximum line length of 100 characters.
- Type hints on all function and method signatures.
- Google-style docstrings on all classes and public methods.
- No bare `print()` — use `logging.getLogger(__name__)` instead.
- No magic numbers in source files — add new thresholds to
  `config.yaml` instead of hardcoding them.

## Proposing a new detection module

We welcome new detectors (e.g., seizure detection, wheelchair tip-over
detection). To propose one:

1. Open an Issue and label it `new-detector`.
2. Describe the **medical rationale** for the signal you're detecting.
3. Describe what **dataset or reference algorithm** you're basing the
   detector on.
4. Describe the **expected API** — ideally matching the existing
   `process()` / `draw_overlay()` interface used by `FallDetector`,
   `EyeMonitor`, and `StrokeDetector`, so it can plug into `--mode all`
   cleanly.

A maintainer will follow up to discuss threshold validation and testing
strategy before you open a PR.
