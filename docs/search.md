# Filtering and ranking search results

## Filters

`search()`, `get_all()` and `get_context()` take the same filters. They
combine with AND, and they run before the cut to `top_k`.

```python
from datetime import date

mem.search("deadlines", tags="work")
mem.search("deadlines", tags=["work", "urgent"], match_all_tags=True)
mem.search("deadlines", source="slack", min_importance=0.7)
mem.get_all(since=date(2026, 11, 1), until=date(2026, 12, 1))
```

`since` is inclusive and `until` is exclusive, so the last line returns all of
November. Both accept a `datetime`, a `date` (read as midnight local time) or a
Unix timestamp.

## Result limits

Omit `top_k` to use the limit set on `Memory`. Passing `top_k=0` skips
embedding the query and returns an empty list from `search()` or an empty
string from `get_context()`. A negative limit raises `ValueError`.
The same limits apply to ordinary and diverse searches.

## Favouring newer memories

By default, search ranks by similarity only. To let age count as well:

```python
mem.search("where does the user work?", recency_weight=0.3, half_life_days=30)
```

The order is then based on:

```
rank_score = (1 - recency_weight) * score + recency_weight * 0.5 ** (age_in_days / half_life_days)
```

Each result keeps `score` (plain similarity) next to `rank_score`. The
similarity threshold still applies, so an unrelated memory is not returned just
because it is new.

With `diverse=True`, recency is part of the relevance side of MMR. The
threshold applies there too: weak matches are dropped before anything is picked.
