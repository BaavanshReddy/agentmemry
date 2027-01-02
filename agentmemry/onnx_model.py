"""
onnx_model.py: the default embedding model without PyTorch.

Runs the ONNX file that the model's authors publish next to the original
weights, and repeats what sentence-transformers does around it: cut long texts,
average the token vectors, scale to length 1. Needs the optional extra:
    pip install "agentmemry[onnx]"
"""

from __future__ import annotations

import json
import os
from typing import Union

import numpy as np

REPO = "sentence-transformers/all-MiniLM-L6-v2"
DIMENSIONS = 384
BATCH_SIZE = 32


def _import_onnxruntime():
    """
    Import ONNX Runtime with its telemetry off.

    Recent builds create a device id and send usage events to Microsoft by
    default. The variable only works if it is set before the first import, and
    disable_telemetry_events() alone does not stop the connection. That call is
    for older Windows builds, which do not read the variable.
    """
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
    import onnxruntime

    onnxruntime.disable_telemetry_events()
    return onnxruntime


def _model_file(name: str) -> str:
    """Path of a file from the model's page, downloaded only if it is not here yet."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return hf_hub_download(REPO, name, local_files_only=True)
    except LocalEntryNotFoundError:
        pass
    try:
        return hf_hub_download(REPO, name)
    except Exception as error:  # the type depends on the HTTP library in use
        raise OSError(f"could not download {name} of {REPO} from Hugging Face: {error}") from error


class OnnxModel:
    """all-MiniLM-L6-v2 on ONNX Runtime, on the CPU."""

    def __init__(self):
        try:
            onnxruntime = _import_onnxruntime()
            from tokenizers import Tokenizer
        except ImportError as error:
            raise ImportError(
                f'the ONNX runtime needs extra packages: pip install "agentmemry[onnx]" ({error})'
            ) from error

        with open(_model_file("sentence_bert_config.json"), encoding="utf-8") as file:
            max_tokens = json.load(file)["max_seq_length"]
        self._tokenizer = Tokenizer.from_file(_model_file("tokenizer.json"))
        # The file carries its own limits, which sentence-transformers also replaces.
        self._tokenizer.enable_truncation(max_tokens)
        self._tokenizer.enable_padding()
        self._session = onnxruntime.InferenceSession(
            _model_file("onnx/model.onnx"), providers=["CPUExecutionProvider"]
        )

    def encode(self, text: Union[str, list[str]]) -> np.ndarray:
        """Shape (dim,) for a single string, (N, dim) for a list."""
        if isinstance(text, str):
            return self._encode_batch([text])[0]
        if not text:
            return np.empty((0, DIMENSIONS), dtype=np.float32)
        batches = [text[i : i + BATCH_SIZE] for i in range(0, len(text), BATCH_SIZE)]
        return np.concatenate([self._encode_batch(batch) for batch in batches])

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        encoded = self._tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in encoded], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
        inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        tokens = self._session.run(None, inputs)[0]
        # Average over real tokens only, not the padding that evens out a batch.
        weights = mask[..., None].astype(np.float32)
        vectors = (tokens * weights).sum(axis=1) / weights.sum(axis=1)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
