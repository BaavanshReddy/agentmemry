# AgentMemry

**Local-first memory for AI agents. No cloud. No setup. Just SQLite.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyPI version](https://img.shields.io/pypi/v/agentmemry.svg)](https://pypi.org/project/agentmemry/)

AgentMemry runs entirely on your machine: memories live in one SQLite file and embeddings come from a local sentence-transformers model. There is no server to run and no API key to set.

---

## When to use AgentMemry

AgentMemry fits when you want memory in a Python agent with one `pip install`, one SQLite file you can copy or back up, and no LLM calls when you save a memory.

Other projects do more and may suit you better:

- [Mem0](https://github.com/mem0ai/mem0) uses an LLM to extract and update facts from conversations.
- [Letta](https://github.com/letta-ai/letta) is a full runtime for stateful agents.
- [Graphiti](https://github.com/getzep/graphiti) (from Zep) builds temporal knowledge graphs.

AgentMemry is deliberately smaller than all three: it stores the text you give it, embeds it locally, and searches it.

---

## Installation

AgentMemry is published on PyPI as [`agentmemry`](https://pypi.org/project/agentmemry/):

```bash
pip install agentmemry
```

Or install from source in editable mode:

```bash
git clone https://github.com/BaavanshReddy/agentmemry.git
cd agentmemry
pip install -e .
```

No Docker. No database server. No API keys.

---

## Quickstart

```python
from agentmemry import Memory

mem = Memory()

# Store memories
mem.add("User prefers concise, bullet-point answers")
mem.add("The project uses FastAPI and PostgreSQL")
mem.add("Authentication uses JWT tokens")

# Search
results = mem.search("what database are we using?")
print(results[0]["content"])
# → "The project uses FastAPI and PostgreSQL"

# Inject context directly into a system prompt
context = mem.get_context("how should I format my response?")
print(context)
# → Relevant memory: User prefers concise, bullet-point answers
```

---

## Core API

### `Memory(agent_id, db_path, model, top_k, threshold)`

| Parameter | Default | Description |
|---|---|---|
| `agent_id` | `"default"` | Namespace; different agents sharing one DB stay isolated |
| `db_path` | `"agentmemry.db"` | Path to the SQLite file (created automatically) |
| `model` | `"all-MiniLM-L6-v2"` | sentence-transformers model for local embeddings |
| `top_k` | `5` | Default results returned by `search()` |
| `threshold` | `0.15` | Minimum similarity score (0–1) |

---

### `mem.add(content, metadata=None) → str`

Store a memory. Returns the memory ID.

```python
mem.add("Deadline is Friday", metadata={"type": "task", "priority": "high"})
```

---

### `mem.search(query, top_k=None, threshold=None, diverse=False) → list[dict]`

Semantic search over stored memories.

```python
results = mem.search("when is the deadline?")
for r in results:
    print(r["content"], r["score"])
```

Set `diverse=True` to use **Maximal Marginal Relevance** (MMR), which returns a more varied set of results instead of near-duplicates.

---

### `mem.get_context(query, top_k=None, prefix="Relevant memory: ") → str`

Returns a formatted string ready to inject into any LLM prompt.

```python
system_prompt = f"""
You are a helpful assistant.

{mem.get_context(user_message)}

Answer the user's question below.
"""
```

---

### Other methods

```python
mem.update(memory_id, new_content)   # Re-embed and overwrite
mem.delete(memory_id)                # Remove one memory
mem.clear()                          # Wipe all memories for this agent
mem.get_all()                        # List every memory (newest first)
mem.get_by_id(memory_id)             # Fetch a specific memory
mem.stats()                          # Count, db path, model info
```

---

## Use case: Coding agent with persistent project memory

```python
from agentmemry import Memory

mem = Memory(agent_id="coding_assistant")

# Session 1: onboarding
mem.add("This project uses Python 3.11 and FastAPI")
mem.add("Database is PostgreSQL with SQLAlchemy ORM")
mem.add("We use Alembic for migrations, not raw SQL")
mem.add("Tests are written with pytest, coverage must stay above 80%")

# Session 2: new conversation, agent remembers everything
context = mem.get_context("How should I set up a new migration?")
# → Relevant memory: We use Alembic for migrations, not raw SQL
# → Relevant memory: Database is PostgreSQL with SQLAlchemy ORM
```

---

## Multi-agent support

Multiple agents can share the same database file without interfering:

```python
agent_a = Memory(agent_id="planner",   db_path="agents.db")
agent_b = Memory(agent_id="executor",  db_path="agents.db")
agent_c = Memory(agent_id="reviewer",  db_path="agents.db")
```

Each agent only sees its own memories.

---

## How it works

```
User input
    │
    ▼
sentence-transformers (runs locally)
    │  Converts text → float32 vector
    ▼
SQLite (agentmemry.db)
    │  Stores content + embedding blob + metadata
    ▼
Cosine similarity search (numpy)
    │  Ranks stored memories by relevance
    ▼
Top-K results → injected into LLM prompt
```

No external services. The embedding model (about 80 MB) is downloaded from Hugging Face the first time you use it; after that, everything runs offline.

---

## Running the examples

```bash
# Clone the repo
git clone https://github.com/BaavanshReddy/agentmemry.git
cd agentmemry

# Install dependencies
pip install -e ".[dev]"

# Run quickstart
python examples/basic_usage.py

# Run coding agent example
python examples/coding_agent.py

# Run tests
pytest tests/ -v
```

---

## Requirements

- Python 3.9+
- sentence-transformers
- numpy

---

## Roadmap

- [x] Publish to PyPI
- [ ] v0.2: CI, broader tests, memory metadata (timestamps, tags, importance), recency weighting and filters, deduplication, published benchmark numbers
- [ ] v0.3: a local-first diary example app built on AgentMemry
- [ ] v0.4: keep a repo's AGENTS.md or CLAUDE.md current from commits and notes; an MCP server for AgentMemry

---

## Contributing

Pull requests are welcome. For major changes, open an issue first.

---

## License

MIT, see [LICENSE](LICENSE).

---

## Author

**Baavansh Reddy Gundlapalli**, [GitHub](https://github.com/BaavanshReddy)
