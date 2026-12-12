# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-12

First professionalized release. The machine-learning behavior (the notebook and
the trained model) is unchanged; this release restructures the repository and
adds engineering infrastructure around it.

### Added

- `src/urban_detection/` package with the reusable logic extracted from the
  notebook (class/label config, YOLO label I/O, per-image class counting and the
  class-balancing decision rules), with type hints, docstrings and logging.
- `tests/` pytest suite (~97% coverage of the package).
- `pyproject.toml` (PEP 621) with `ml`, `notebook` and `dev` extras; `Makefile`;
  `.python-version`; `.env.example`.
- GitHub Actions CI (ruff + pytest on Python 3.10 / 3.11) and `pre-commit` hooks.
- Documentation: rewritten `README.md`, `LICENSE` (academic), this changelog,
  `SECURITY.md`, `data/README.md`, `notebooks/README.md`, and `docs/AUDIT.md`.

### Changed

- Reorganized into a standard layout (`src/`, `tests/`, `notebooks/`,
  `docs/results/`). Training outputs moved from `runs/` to `docs/results/`.
- Combined `.gitignore` (user-provided baseline + project rules); fixed the
  dataset ignore rule (`tesiComputerVisionDatasetV1-1/`).
- `dataModel.yaml` now uses relative paths instead of absolute ones.
- Corrected the raw confusion-matrix table in the documentation (the
  `pedestrian` row had a copy error).

### Fixed

- Renamed `requiremets.txt` → `requirements.txt` (typo referenced by the README).
