"""
fields.py: validation for the optional fields on a memory.
Kept separate so add(), update() and the filters share the same rules.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Iterable, Optional, Union

TimeLike = Union[datetime, date, int, float]


def normalize_tags(tags: Union[str, Iterable[str], None]) -> list[str]:
    """
    Return tags stripped, lowercased and without repeats, in the given order.
    A single string counts as one tag.
    """
    if tags is None:
        return []
    if isinstance(tags, str):
        tags = [tags]
    cleaned = []
    for tag in tags:
        if not isinstance(tag, str):
            raise TypeError(f"tags must be strings, got {type(tag).__name__}")
        tag = tag.strip().lower()
        if not tag:
            raise ValueError("tags must not be empty")
        if tag not in cleaned:
            cleaned.append(tag)
    return cleaned


def check_importance(value: float) -> float:
    """Return value as a float, or raise if it is outside 0.0 to 1.0."""
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"importance must be between 0.0 and 1.0, got {value}")
    return value


def to_timestamp(value: Optional[TimeLike]) -> Optional[float]:
    """
    Convert a datetime, date or Unix timestamp to a Unix timestamp.
    A date means midnight at its start. Values without a timezone are read as
    local time.
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.timestamp()
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day).timestamp()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    raise TypeError(
        f"expected a datetime, date or Unix timestamp, got {type(value).__name__}"
    )
