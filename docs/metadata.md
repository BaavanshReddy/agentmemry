# Memory metadata

Every memory has a few optional fields besides its text:

```python
from datetime import date
from agentmemry import Memory

mem = Memory()
mem.add(
    "Launch moved to March",
    tags=["work", "deadline"],
    source="slack",
    importance=0.9,
    created_at=date(2026, 12, 1),
)
```

| Field | Default | Notes |
|---|---|---|
| `tags` | none | One string or several. Stored in lowercase, repeats dropped. |
| `source` | none | Free text: where the memory came from. |
| `importance` | `0.5` | From 0.0 to 1.0. It is a label for your own use and does not change search ranking. |
| `created_at` | now | A `datetime`, `date` or Unix timestamp. Values without a timezone are read as local time. |
| `metadata` | `{}` | Any other JSON-friendly data. |

All of these come back on each result from `search()`, `get_all()` and
`get_by_id()`.

## Upgrading a 0.1.x database

Opening a database made by 0.1.x adds the new columns in place. Existing
memories keep their text, metadata and timestamps, and get no tags, no source
and an importance of 0.5. Nothing is re-embedded.
