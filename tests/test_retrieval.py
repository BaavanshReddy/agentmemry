"""
Tests for the ranking functions in agentmemry.retrieval.

These use small hand-built vectors instead of a real embedding model, so the
expected order of results is known exactly.
"""

import numpy as np

from agentmemry.embeddings import to_bytes
from agentmemry.retrieval import search


def unit(*values):
    vec = np.array(values, dtype=np.float32)
    return vec / np.linalg.norm(vec)


def make_memory(name, vector):
    return {"id": name, "content": name, "embedding": to_bytes(vector)}


QUERY = unit(1, 0, 0)


class TestSearchRanking:
    def test_results_sorted_by_similarity(self):
        memories = [
            make_memory("far", unit(0, 1, 0)),
            make_memory("close", unit(1, 0.1, 0)),
            make_memory("middle", unit(1, 1, 0)),
        ]
        results = search(QUERY, memories, top_k=3)
        assert [r["id"] for r in results] == ["close", "middle", "far"]

    def test_scores_are_descending(self):
        memories = [make_memory(str(i), unit(1, i, 0)) for i in range(6)]
        scores = [r["score"] for r in search(QUERY, memories, top_k=6)]
        assert scores == sorted(scores, reverse=True)

    def test_threshold_drops_weak_matches(self):
        memories = [
            make_memory("match", unit(1, 0, 0)),
            make_memory("orthogonal", unit(0, 0, 1)),
        ]
        results = search(QUERY, memories, top_k=5, threshold=0.5)
        assert [r["id"] for r in results] == ["match"]

    def test_top_k_limits_results(self):
        memories = [make_memory(str(i), unit(1, i, 0)) for i in range(10)]
        assert len(search(QUERY, memories, top_k=4)) == 4

    def test_memories_without_embedding_are_skipped(self):
        memories = [
            {"id": "missing", "content": "missing", "embedding": None},
            make_memory("present", unit(1, 0, 0)),
        ]
        results = search(QUERY, memories, top_k=5)
        assert [r["id"] for r in results] == ["present"]

    def test_empty_input_returns_empty_list(self):
        assert search(QUERY, [], top_k=5) == []

    def test_input_dicts_are_not_modified(self):
        memories = [make_memory("a", unit(1, 0, 0))]
        search(QUERY, memories, top_k=1)
        assert "score" not in memories[0]

