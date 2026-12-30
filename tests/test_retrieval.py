"""
Tests for the ranking functions in agentmemry.retrieval.

These use small hand-built vectors instead of a real embedding model, so the
expected order of results is known exactly.
"""

import numpy as np
import pytest

from agentmemry.embeddings import to_bytes
from agentmemry.retrieval import mmr_search, search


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


class TestMMR:
    def test_pure_relevance_matches_plain_search(self):
        memories = [make_memory(str(i), unit(1, i, i % 3)) for i in range(8)]
        mmr_ids = [r["id"] for r in mmr_search(QUERY, memories, top_k=5, lambda_param=1.0)]
        plain_ids = [r["id"] for r in search(QUERY, memories, top_k=5)]
        assert mmr_ids == plain_ids

    def test_prefers_diverse_result_over_near_duplicate(self):
        # "best" and "duplicate" point almost the same way. "different" is less
        # relevant but adds new information, so with diversity weighted in, MMR
        # should pick it second while plain search picks the duplicate.
        memories = [
            make_memory("best", unit(1, 0.05, 0)),
            make_memory("duplicate", unit(1, 0.06, 0)),
            make_memory("different", unit(1, 0, 0.9)),
        ]
        plain_ids = [r["id"] for r in search(QUERY, memories, top_k=2)]
        mmr_ids = [r["id"] for r in mmr_search(QUERY, memories, top_k=2, lambda_param=0.3)]
        assert plain_ids == ["best", "duplicate"]
        assert mmr_ids == ["best", "different"]

    def test_first_pick_is_most_relevant(self):
        memories = [
            make_memory("weak", unit(0.2, 1, 0)),
            make_memory("strong", unit(1, 0, 0)),
        ]
        assert mmr_search(QUERY, memories, top_k=1)[0]["id"] == "strong"

    def test_reported_score_is_relevance_not_mmr_value(self):
        vectors = {"best": unit(1, 0.05, 0), "different": unit(1, 0, 0.9)}
        memories = [make_memory(name, vec) for name, vec in vectors.items()]
        for result in mmr_search(QUERY, memories, top_k=2):
            expected = float(np.dot(QUERY, vectors[result["id"]]))
            assert result["score"] == round(expected, 4)

    def test_top_k_larger_than_pool_returns_everything(self):
        memories = [make_memory(str(i), unit(1, i, 0)) for i in range(3)]
        assert len(mmr_search(QUERY, memories, top_k=10)) == 3

    def test_no_memory_is_returned_twice(self):
        memories = [make_memory(str(i), unit(1, i, i)) for i in range(6)]
        ids = [r["id"] for r in mmr_search(QUERY, memories, top_k=6)]
        assert len(ids) == len(set(ids))

    def test_empty_input_returns_empty_list(self):
        assert mmr_search(QUERY, [], top_k=5) == []


class TestMatrixScoring:
    """The matrix version must agree with a plain one-by-one calculation."""

    def setup_method(self):
        rng = np.random.default_rng(1)
        self.query = unit(*rng.standard_normal(16))
        self.vectors = [unit(*rng.standard_normal(16)) for _ in range(60)]
        self.memories = [make_memory(i, v) for i, v in enumerate(self.vectors)]

    def test_search_matches_simple_ranking(self):
        expected = sorted(range(60), key=lambda i: -float(np.dot(self.query, self.vectors[i])))
        got = search(self.query, self.memories, top_k=60, threshold=-1.0)
        assert [r["id"] for r in got] == expected

    def test_mmr_matches_simple_implementation(self):
        left, picked = list(range(60)), []
        while len(picked) < 10:
            def value(i):
                overlap = max((float(self.vectors[i] @ self.vectors[j]) for j in picked), default=0.0)
                return 0.5 * float(self.query @ self.vectors[i]) - 0.5 * overlap
            best = max(left, key=value)
            left.remove(best)
            picked.append(best)
        assert [r["id"] for r in mmr_search(self.query, self.memories, top_k=10)] == picked

    @pytest.mark.parametrize("find", [search, mmr_search])
    def test_identical_memories_keep_their_order(self, find):
        # Scores for identical rows can differ in the last bits of a matrix
        # product. The rows arrive newest first and must stay that way.
        rng = np.random.default_rng(2)
        for count in range(2, 40):
            query, other = unit(*rng.standard_normal(384)), unit(*rng.standard_normal(384))
            across = unit(*(other - (other @ query) * query))
            text = unit(*(0.5 * query + 0.75**0.5 * across))  # similarity 0.5
            memories = [make_memory(i, text) for i in range(count)]
            found = find(query, memories, top_k=count, threshold=-1.0)
            assert [r["id"] for r in found] == list(range(count))

    def test_mmr_threshold_applies_before_picking(self):
        close, far = unit(1, 0.1, 0), unit(0, 0, 1)
        memories = [make_memory("far", far), make_memory("close", close)]
        found = mmr_search(QUERY, memories, top_k=2, threshold=0.5)
        assert [r["id"] for r in found] == ["close"]

    def test_embeddings_from_another_model_give_a_clear_error(self):
        memories = [make_memory("a", unit(1, 0, 0)), make_memory("b", unit(1, 0))]
        with pytest.raises(ValueError, match="different model"):
            search(QUERY, memories)
