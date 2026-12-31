# Contributing to AgentMemry

Bug reports, questions and pull requests are welcome. For anything larger than
a small fix, please open an issue first so we can agree on the approach before
you spend time on it.

## Set up

You need Python 3.10 or newer.

```bash
git clone https://github.com/BaavanshReddy/agentmemry.git
cd agentmemry
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Run the checks

```bash
ruff check .
pytest
```

`tests/test_memory.py` and `tests/test_real_model.py` use the real embedding
model and download it (about 80 MB) the first time. Everything else uses a small
fake embedder and runs offline:

```bash
pytest --ignore tests/test_memory.py --ignore tests/test_real_model.py
```

New tests should use the `fake_embed` fixture from `tests/conftest.py` unless
they are about the real model.

## What makes a change easy to merge

- One logical change per commit, with a message like
  `retrieval: add recency weighting to search`.
- Tests for new behaviour, and for the bug if you are fixing one.
- A short docs update and a line under "Unreleased" in `CHANGELOG.md` when users
  will notice the change.
- No new required dependencies. The core needs only numpy and
  sentence-transformers; anything else goes behind an optional extra.
- Nothing leaves the user's machine unless they turn it on.

## Reporting a security or privacy problem

Please do not open a public issue. Email baavanshreddy@gmail.com instead.
