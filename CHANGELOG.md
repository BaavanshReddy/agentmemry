# Changelog

All notable changes to AgentMemry are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- **Breaking:** AgentMemry now requires Python 3.10 or newer. Python 3.9
  reached end of life in October 2025. If you need 3.9, pin `agentmemry==0.1.1`.

### Added

- Continuous integration on GitHub Actions: ruff lint plus the test suite on
  Python 3.10 to 3.13.

## [0.1.1] - 2026-09-23

### Changed

- Renamed the package to `agentmemry` to match the PyPI release.

## [0.1.0] - 2026-05-24

- First release: SQLite storage, local sentence-transformers embeddings,
  semantic search with MMR, per-agent isolation, single-file export.
