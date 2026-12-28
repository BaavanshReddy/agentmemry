# AgentMemry

AgentMemry stores short notes and their embeddings in a SQLite file. A Python agent can reopen that file in a later session and search for notes related to its current question.

The default sentence transformer downloads its weights on first use unless they are cached. Embedding and ranking run locally. Each search scans the agent’s stored vectors, so this is a simple option for small collections.

## Installation

AgentMemry is published on PyPI as [`agentmemry`](https://pypi.org/project/agentmemry/):

```bash
pip install agentmemry
```

The development checkout requires Python 3.10 or newer. To install it in editable mode, run the following commands.

```bash
git clone https://github.com/BaavanshReddy/agentmemry.git
cd agentmemry
pip install -e .
```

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
if results:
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
| `agent_id` | `"default"` | Filter reads and writes by agent ID |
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

Set `diverse=True` to reduce near-duplicates. In this checkout, both ranking modes apply the similarity threshold before selecting results. A limit of zero returns an empty list.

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

## Reopen a project in another session

```python
from agentmemry import Memory

with Memory(agent_id="coding_assistant", db_path="project.db") as session:
    note_id = session.add("We use Alembic for migrations.")

# A new connection can look up the same note without embedding it again.
with Memory(agent_id="coding_assistant", db_path="project.db") as session:
    note = session.get_by_id(note_id)
    print(note["content"])

```

---

## Multi-agent support

To keep each agent’s queries separate, give it a distinct ID.

```python
agent_a = Memory(agent_id="planner",   db_path="agents.db")
agent_b = Memory(agent_id="executor",  db_path="agents.db")
agent_c = Memory(agent_id="reviewer",  db_path="agents.db")
```

Searches are filtered by agent ID.

---

## Search and testing

Search ranks normalized embeddings by cosine similarity. With `diverse=True`, maximal marginal relevance penalizes results that repeat a stronger match. Use a separate database file when agents need an access boundary. A namespace is only a query filter.

From a checkout, install the development dependencies with `pip install -e ".[dev]"`. Run `python -m pytest tests/test_namespaces.py` for deterministic checks without a model download, or `python -m pytest` to include the model-backed tests. The fixes on this branch apply to the source checkout. Check the package version before assuming a published release contains them.

## License

MIT — see [LICENSE](LICENSE).

---

## Author

**Baavansh Reddy Gundlapalli** — [GitHub](https://github.com/BaavanshReddy)
