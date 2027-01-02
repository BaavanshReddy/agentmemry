# Changelog

All notable changes to AgentMemry are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [0.2.0] - not yet released

Databases written by 0.1.1 are upgraded in place the first time you open them.

### Changed

- **Breaking:** AgentMemry now requires Python 3.10 or newer. Python 3.9
  reached end of life in October 2025. If you need 3.9, pin `agentmemry==0.1.1`.
- `search()` scores all memories in one matrix multiplication and loads the full
  row only for the results it returns. With 100,000 memories this took 0.40
  seconds instead of 1.07 on our test machine. Measure your own with
  `python benchmarks/latency.py`.
- `update()` and `delete()` return `True` if the memory existed and `False` if
  not. Before, they returned nothing.
- Searching a database whose memories were embedded with a different model still
  raises `ValueError`, but the message now says so.

### Added

- Continuous integration on GitHub Actions: ruff lint plus the test suite on
  Python 3.10 to 3.13.
- `Memory.add()` accepts `tags`, `source`, `importance` and `created_at`. See
  [docs/metadata.md](docs/metadata.md).
- Filters for `search()`, `get_all()` and `get_context()`: `tags`,
  `match_all_tags`, `source`, `since`, `until` and `min_importance`.
- Optional recency weighting in `search()` through `recency_weight` and
  `half_life_days`. Results gain a `rank_score` field; `score` is still plain
  similarity. See [docs/search.md](docs/search.md).
- `forget()` deletes memories by filter; `find_duplicates()` and
  `deduplicate()` handle near-identical ones. `update()` can change `tags`,
  `source` and `importance`. See [docs/lifecycle.md](docs/lifecycle.md).
- Benchmark scripts for latency and recall, with results, in
  [benchmarks](benchmarks/README.md).
- Example app: a local diary with an encrypted vault, in
  [examples/diary](examples/diary/README.md). It needs the new optional extra
  `agentmemry[diary]`.
- MCP server, `agentmemry-mcp`, behind the optional extra `agentmemry[mcp]`. See
  [docs/mcp.md](docs/mcp.md).
- `agentmemry` command that saves project notes and keeps a section of
  `AGENTS.md` or `CLAUDE.md` current. See [docs/context.md](docs/context.md).
- The default model can run on ONNX Runtime instead of PyTorch, through the
  optional extra `agentmemry[onnx]`. Existing databases keep working. See
  [docs/onnx.md](docs/onnx.md), also for an install without PyTorch.

### Fixed

- `get_by_id()`, `update()` and `delete()` now only reach the agent's own
  memories. Before, any agent sharing the file could use another agent's ids.
- `search(top_k=0)` returns nothing instead of falling back to the default
  number of results, and a negative `top_k` raises `ValueError`.
- `search(diverse=True)` respects `threshold`. Before, it could return memories
  that had little to do with the query.

## [0.1.1] - 2026-05-25

### Changed

- Renamed the package to `agentmemry` to match the PyPI release.

## [0.1.0] - 2026-05-24

- First release: SQLite storage, local sentence-transformers embeddings,
  semantic search with MMR, per-agent isolation, single-file export.
