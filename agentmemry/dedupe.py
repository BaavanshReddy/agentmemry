"""
dedupe.py: find memories that say nearly the same thing.
"""

import re

import numpy as np

from .embeddings import from_bytes


def _numbers(text: str) -> list[str]:
    """
    The numbers in a text, in order, so that 1.5 and 5.1 stay different.
    A leading minus sign or decimal point is part of the number.
    """
    return re.findall(r"-?\.?\d+", text)


def group_duplicates(memories: list[dict], threshold: float) -> list[list[dict]]:
    """
    Group near-identical memories. The first item in each group is the one to
    keep: the most important, then the newest.

    Every other item is compared with that first item, not with its neighbours,
    so a chain of small differences cannot pull unrelated memories together.
    Texts containing different numbers are never grouped: "standup at 9" and
    "standup at 10" embed almost identically but are different facts.
    """
    remaining = [m for m in memories if m.get("embedding") is not None]
    remaining.sort(key=lambda m: (m["importance"], m["created_at"]), reverse=True)
    if not remaining:
        return []

    vectors = np.stack([from_bytes(m["embedding"]) for m in remaining])
    numbers = [_numbers(m["content"]) for m in remaining]
    taken = np.zeros(len(remaining), dtype=bool)
    groups = []
    for i, keeper in enumerate(remaining):
        if taken[i]:
            continue
        close = np.flatnonzero(vectors[i + 1 :] @ vectors[i] >= threshold) + i + 1
        group = [keeper]
        for j in close:
            if not taken[j] and numbers[j] == numbers[i]:
                taken[j] = True
                group.append(remaining[j])
        if len(group) > 1:
            groups.append(group)
    return groups
