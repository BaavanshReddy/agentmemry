"""
retrieval.py — Semantic search over stored memories.
Pure numpy, no external vector DB needed.
"""

import time
from typing import Optional

import numpy as np


def recency(created_at, half_life_days: float, now: float):
    """
    1.0 for a memory made right now, halving every half_life_days.
    Timestamps in the future count as now. Takes one timestamp or an array.
    """
    age_days = np.maximum(0.0, now - np.asarray(created_at)) / 86400
    return 0.5 ** (age_days / half_life_days)


def _stack_embeddings(memories: list[dict], dim: int) -> np.ndarray:
    """Turn the stored blobs into one (N, dim) matrix."""
    expected = dim * np.dtype(np.float32).itemsize
    for mem in memories:
        if len(mem["embedding"]) != expected:
            raise ValueError(
                f"memory {mem.get('id')} was embedded with a different model "
                f"({len(mem['embedding']) // 4} dimensions, the query has {dim})"
            )
    blob = b"".join(mem["embedding"] for mem in memories)
    return np.frombuffer(blob, dtype=np.float32).reshape(len(memories), dim)


def _score(
    query_vector: np.ndarray, memories: list[dict], weight: float, half_life_days: float, now: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return (vectors, similarities, rank scores), one row per memory.

    A matrix product can give identical rows results that differ in the last
    bits. Rounding the rank scores turns those back into ties, so memories with
    the same text keep the order they came in, newest first.
    """
    vectors = _stack_embeddings(memories, len(query_vector))
    similarity = (vectors @ query_vector).astype(np.float64)
    rank = similarity
    if weight > 0:
        age = recency([m["created_at"] for m in memories], half_life_days, now)
        rank = (1 - weight) * similarity + weight * age
    return vectors, similarity, np.round(rank, 4)


def _result(mem: dict, similarity: float, rank: float) -> dict:
    return {**mem, "score": float(np.round(similarity, 4)), "rank_score": float(rank)}


def _check_recency_options(weight: float, half_life_days: float):
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"recency_weight must be between 0.0 and 1.0, got {weight}")
    if not half_life_days > 0:
        raise ValueError(f"half_life_days must be positive, got {half_life_days}")


def search(
    query_vector: np.ndarray,
    memories: list[dict],
    top_k: int = 5,
    threshold: float = 0.0,
    recency_weight: float = 0.0,
    half_life_days: float = 30.0,
    now: Optional[float] = None,
) -> list[dict]:
    """
    Rank memories by cosine similarity to query_vector.

    Args:
        query_vector:  Embedded query (float32, L2-normalised).
        memories:      List of memory dicts from MemoryStorage.get_all().
        top_k:         Max number of results to return.
        threshold:     Minimum similarity score (0.0–1.0) to include. Recency
                       never lets a memory past this.
        recency_weight: 0.0 ranks by similarity only, 1.0 by age only.
        half_life_days: Age at which the recency part has dropped to half.
        now:           Current Unix time. Only tests need to set this.

    Returns:
        List of memory dicts sorted best-first, each with an added 'score'
        (similarity) and 'rank_score' (what the order is based on).
    """
    _check_recency_options(recency_weight, half_life_days)
    now = time.time() if now is None else now
    memories = [m for m in memories if m.get("embedding") is not None]
    if not memories:
        return []

    _, similarity, rank = _score(query_vector, memories, recency_weight, half_life_days, now)
    order = np.argsort(-rank, kind="stable")
    order = order[similarity[order] >= threshold][:top_k]
    return [_result(memories[i], similarity[i], rank[i]) for i in order]


def mmr_search(
    query_vector: np.ndarray,
    memories: list[dict],
    top_k: int = 5,
    lambda_param: float = 0.5,
    threshold: float = 0.0,
    recency_weight: float = 0.0,
    half_life_days: float = 30.0,
    now: Optional[float] = None,
) -> list[dict]:
    """
    Maximal Marginal Relevance — balances relevance with diversity.
    Useful when you want a varied context window rather than near-duplicates.

    lambda_param=1.0  → pure relevance (same as search())
    lambda_param=0.0  → pure diversity

    The threshold drops weak matches before anything is picked. The recency
    options work as in search() and adjust the relevance side.
    """
    _check_recency_options(recency_weight, half_life_days)
    now = time.time() if now is None else now
    memories = [m for m in memories if m.get("embedding") is not None]
    if not memories:
        return []

    vectors, similarity, rank = _score(query_vector, memories, recency_weight, half_life_days, now)
    picked = []
    available = similarity >= threshold
    limit = min(top_k, int(available.sum()))
    # Highest similarity between each memory and anything picked so far.
    redundancy = np.zeros(len(memories))
    while len(picked) < limit:
        mmr = np.where(available, lambda_param * rank - (1 - lambda_param) * redundancy, -np.inf)
        best = int(np.argmax(mmr))
        available[best] = False
        overlap = np.round(vectors @ vectors[best], 4)  # keeps ties, as in _score
        redundancy = np.maximum(redundancy, overlap) if picked else overlap
        picked.append(best)
    return [_result(memories[i], similarity[i], rank[i]) for i in picked]
