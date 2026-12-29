# Updating, forgetting and deduplicating

## Update

```python
mem.update(memory_id, "Launch moved to April", importance=1.0)
```

The text is embedded again. `tags`, `source` and `importance` keep their values
unless you pass new ones. `metadata` works as it did in 0.1.x: it is replaced,
so leaving it out empties it. `update()` and `delete()` return `True` if the
memory existed.

## Forget by filter

```python
from datetime import datetime, timedelta

old = datetime.now() - timedelta(days=90)
mem.forget(until=old, max_importance=0.3, dry_run=True)   # look first
mem.forget(until=old, max_importance=0.3)                 # then delete
```

It takes `tags`, `match_all_tags`, `source`, `since`, `until` and
`max_importance`, and returns the memories it deleted. Calling it with no
filter, an empty list of tags or a `max_importance` outside 0.0 to 1.0 raises an
error instead of deleting more than you meant. To delete everything, use
`clear()`.

## Deduplicate

```python
for group in mem.find_duplicates():
    print([m["content"] for m in group])   # the first one would be kept

mem.deduplicate()
```

From each group of near-identical memories, the most important one stays (the
newest, if tied) and takes on the tags of the others.

Similarity is not the same as meaning. "Likes coffee" and "does not like
coffee" can score close together. The default threshold of 0.97 is strict, and
texts whose digits differ ("at 9" and "at 10", "1.5" and "5.1") are never
merged, but look at `find_duplicates()` first when the data matters. Nothing is
ever deduplicated automatically.
