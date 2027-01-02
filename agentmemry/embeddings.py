"""Load the embedding model on demand and encode text locally."""

import os
from functools import partial
from importlib.util import find_spec
from typing import Callable, Union

import numpy as np

_encoders: dict = {}

DEFAULT_MODEL = "all-MiniLM-L6-v2"   # 80MB, fast, solid quality

RUNTIMES = ("sentence-transformers", "onnx")


def _pick_runtime(model_name: str) -> str:
    """
    What runs the model. AGENTMEMRY_RUNTIME decides if it is set; otherwise
    sentence-transformers, or ONNX where only that is installed.
    """
    chosen = os.environ.get("AGENTMEMRY_RUNTIME", "")
    if chosen and chosen not in RUNTIMES:
        raise ValueError(f"AGENTMEMRY_RUNTIME must be one of {', '.join(RUNTIMES)}, got {chosen!r}")
    has_default_model = model_name in (DEFAULT_MODEL, f"sentence-transformers/{DEFAULT_MODEL}")
    if chosen == "onnx" and not has_default_model:
        raise ValueError(
            f"the ONNX runtime only has {DEFAULT_MODEL}, not {model_name!r}; "
            "unset AGENTMEMRY_RUNTIME to use sentence-transformers"
        )
    if chosen:
        return chosen
    if has_default_model and not find_spec("sentence_transformers") and find_spec("onnxruntime"):
        return "onnx"
    return "sentence-transformers"


def _get_encoder(model_name: str) -> Callable[[Union[str, list[str]]], np.ndarray]:
    """A function that turns text into normalised vectors, loaded once per model."""
    key = (_pick_runtime(model_name), model_name)
    if key not in _encoders:
        if key[0] == "onnx":
            from .onnx_model import OnnxModel

            _encoders[key] = OnnxModel().encode
        else:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError:
                raise ImportError(
                    "sentence-transformers is required for local embeddings.\n"
                    "Install it with:  pip install sentence-transformers\n"
                    f"{DEFAULT_MODEL} also runs without it, and without PyTorch:\n"
                    "https://github.com/BaavanshReddy/agentmemry/blob/main/docs/onnx.md"
                )
            model = SentenceTransformer(model_name)
            _encoders[key] = partial(model.encode, convert_to_numpy=True, normalize_embeddings=True)
    return _encoders[key]


def embed(text: Union[str, list[str]], model_name: str = DEFAULT_MODEL) -> np.ndarray:
    """
    Embed a string or list of strings into float32 vectors.
    Returns shape (dim,) for a single string, (N, dim) for a list.
    """
    return _get_encoder(model_name)(text).astype(np.float32)


# ------------------------------------------------------------------
# Serialisation helpers (store as raw bytes in SQLite BLOB column)
# ------------------------------------------------------------------

def to_bytes(vector: np.ndarray) -> bytes:
    """Serialize a 1-D float32 numpy array to raw bytes."""
    return vector.astype(np.float32).tobytes()


def from_bytes(blob: bytes) -> np.ndarray:
    """Deserialize raw bytes back to a float32 numpy array."""
    return np.frombuffer(blob, dtype=np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Cosine similarity between two L2-normalised vectors.
    Since embed() normalises by default, this is just a dot product.
    """
    return float(np.dot(a, b))
