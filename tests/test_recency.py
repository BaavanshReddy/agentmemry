"""Tests for recency weighting in search."""

import time

import numpy as np
import pytest

from agentmemry import Memory
from agentmemry.embeddings import to_bytes
from agentmemry.retrieval import mmr_search, recency, search

DAY = 86400
NOW = 1000 * DAY
QUERY = np.array([1, 0], dtype=np.float32)


def memory(name, similarity, age_days):
    vec = np.array([similarity, (1 - similarity**2) ** 0.5], dtype=np.float32)
    return {"id": name, "embedding": to_bytes(vec), "created_at": NOW - age_days * DAY}


MEMORIES = [memory("old_exact", 0.9, 300), memory("new_close", 0.8, 0)]


def ids(rows):
    return [r["id"] for r in rows]


def test_recency_halves_each_half_life():
    assert recency(NOW, 30, NOW) == 1.0
    assert recency(NOW - 30 * DAY, 30, NOW) == pytest.approx(0.5)
    assert recency(NOW - 60 * DAY, 30, NOW) == pytest.approx(0.25)


def test_future_timestamps_count_as_now():
    assert recency(NOW + DAY, 30, NOW) == 1.0


@pytest.mark.parametrize("ranker", [search, mmr_search])
def test_recency_changes_order_only_when_asked(ranker):
    assert ids(ranker(QUERY, MEMORIES, now=NOW))[0] == "old_exact"
    assert ids(ranker(QUERY, MEMORIES, now=NOW, recency_weight=0.3))[0] == "new_close"


@pytest.mark.parametrize("ranker", [search, mmr_search])
def test_score_stays_similarity(ranker):
    by_id = {r["id"]: r for r in ranker(QUERY, MEMORIES, now=NOW, recency_weight=0.5)}
    assert by_id["new_close"]["score"] == 0.8
    assert by_id["new_close"]["rank_score"] == 0.9


def test_long_half_life_weakens_the_boost():
    rows = search(QUERY, MEMORIES, now=NOW, recency_weight=0.3, half_life_days=100000)
    assert ids(rows)[0] == "old_exact"


@pytest.mark.parametrize("ranker", [search, mmr_search])
def test_recency_does_not_bypass_threshold(ranker):
    memories = [memory("unrelated", 0.1, 0), memory("related", 0.9, 300)]
    rows = ranker(QUERY, memories, threshold=0.5, now=NOW, recency_weight=0.9)
    assert ids(rows) == ["related"]


@pytest.mark.parametrize("ranker", [search, mmr_search])
@pytest.mark.parametrize("bad", [{"recency_weight": 1.5}, {"recency_weight": -1}, {"half_life_days": 0}])
def test_bad_options_are_rejected(ranker, bad):
    with pytest.raises(ValueError):
        ranker(QUERY, MEMORIES, **bad)


def test_bad_options_are_rejected_on_an_empty_store(tmp_path, fake_embed):
    with Memory(db_path=str(tmp_path / "m.db")) as mem:
        with pytest.raises(ValueError, match="recency_weight"):
            mem.search("anything", recency_weight=5)
        with pytest.raises(ValueError, match="half_life_days"):
            mem.search("anything", top_k=0, half_life_days=0)


def test_memory_search_uses_recency(tmp_path, fake_embed):
    with Memory(db_path=str(tmp_path / "m.db")) as mem:
        mem.add("lunch is at noon", created_at=time.time() - 400 * DAY)
        mem.add("lunch is now at one")
        assert mem.search("lunch is at noon")[0]["content"] == "lunch is at noon"
        top = mem.search("lunch is at noon", recency_weight=0.6)[0]
        assert top["content"] == "lunch is now at one"
