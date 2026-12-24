"""
Shared fixtures for the test suite.

The `fake_embed` fixture swaps the real sentence-transformers model for a small
deterministic bag-of-words embedder. Tests that use it run offline and do not
download any model, which keeps them fast and lets them run anywhere.
"""

import hashlib
import re

import numpy as np
import pytest

FAKE_DIM = 256


def _token_index(token: str) -> int:
    digest = hashlib.md5(token.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") % FAKE_DIM


def fake_embed_text(text, model_name=None):
    """Hash each lowercase word into a fixed-size vector, then L2-normalise."""
    if isinstance(text, list):
        return np.stack([fake_embed_text(t) for t in text])
    vec = np.zeros(FAKE_DIM, dtype=np.float32)
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        vec[_token_index(token)] += 1.0
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec


@pytest.fixture
def fake_embed(monkeypatch):
    """Use the offline fake embedder inside Memory for the duration of a test."""
    monkeypatch.setattr("agentmemry.memory.embed", fake_embed_text)
    return fake_embed_text
