"""
retrieval.py — Semantic search over stored memories.
Pure numpy, no external vector DB needed.
"""

import time
from typing import Optional

import numpy as np

from .embeddings import cosine_similarity, from_bytes


def recency(created_at: float, half_life_days: float, now: float) -> float:
    """
    1.0 for a memory made right now, halving every half_life_days.
    Timestamps in the future count as now.
    """
    age_days = max(0.0, now - created_at) / 86400
    return 0.5 ** (age_days / half_life_days)


def _rank_score(
    similarity: float, mem: dict, weight: float, half_life_days: float, now: float
) -> float:
    """Blend similarity with recency. Weight 0 leaves similarity unchanged."""
    if weight == 0:
        return similarity
    return (1 - weight) * similarity + weight * recency(mem["created_at"], half_life_days, now)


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
    if not memories:
        return []

    scored = []
    for mem in memories:
        blob = mem.get("embedding")
        if blob is None:
            continue
        vec = from_bytes(blob)
        score = cosine_similarity(query_vector, vec)
        if score >= threshold:
            rank = _rank_score(score, mem, recency_weight, half_life_days, now)
            scored.append({**mem, "score": round(score, 4), "rank_score": round(rank, 4)})

    scored.sort(key=lambda x: x["rank_score"], reverse=True)
    return scored[:top_k]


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
    if not memories:
        return []

    candidates = []
    for mem in memories:
        blob = mem.get("embedding")
        if blob is None:
            continue
        vec = from_bytes(blob)
        score = cosine_similarity(query_vector, vec)
        if score >= threshold:
            rank = _rank_score(score, mem, recency_weight, half_life_days, now)
            candidates.append((rank, vec, {**mem, "score": round(score, 4), "rank_score": round(rank, 4)}))

    selected = []
    selected_vecs = []

    while candidates and len(selected) < top_k:
        mmr_scores = []
        for rel_score, vec, mem in candidates:
            if selected_vecs:
                redundancy = max(
                    cosine_similarity(vec, sv) for sv in selected_vecs
                )
            else:
                redundancy = 0.0
            mmr = lambda_param * rel_score - (1 - lambda_param) * redundancy
            mmr_scores.append(mmr)

        best_idx = int(np.argmax(mmr_scores))
        _, vec, mem = candidates.pop(best_idx)
        selected.append(mem)
        selected_vecs.append(vec)

    return selected
