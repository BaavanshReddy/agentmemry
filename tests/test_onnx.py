"""
Tests for running the default model on ONNX Runtime that need no download.
tests/test_real_model.py compares its vectors with sentence-transformers.
"""

import os
import subprocess
import sys
from importlib.util import find_spec

import pytest

from agentmemry import embeddings, onnx_model
from agentmemry.embeddings import DEFAULT_MODEL, _pick_runtime


@pytest.fixture
def installed(monkeypatch):
    """Pretend that only the given packages are installed."""
    monkeypatch.delenv("AGENTMEMRY_RUNTIME", raising=False)

    def pretend(*packages):
        monkeypatch.setattr(embeddings, "find_spec", lambda name: name in packages or None)

    return pretend


class TestPickRuntime:
    def test_installing_onnxruntime_does_not_change_the_default(self, installed):
        installed("sentence_transformers", "onnxruntime")
        assert _pick_runtime(DEFAULT_MODEL) == "sentence-transformers"

    @pytest.mark.parametrize("model", [DEFAULT_MODEL, "sentence-transformers/all-MiniLM-L6-v2"])
    def test_onnx_is_used_when_it_is_the_only_one(self, installed, model):
        installed("onnxruntime")
        assert _pick_runtime(model) == "onnx"

    def test_other_models_still_need_sentence_transformers(self, installed):
        installed("onnxruntime")
        assert _pick_runtime("all-mpnet-base-v2") == "sentence-transformers"

    def test_the_variable_wins(self, installed, monkeypatch):
        installed("sentence_transformers", "onnxruntime")
        monkeypatch.setenv("AGENTMEMRY_RUNTIME", "onnx")
        assert _pick_runtime(DEFAULT_MODEL) == "onnx"

    def test_another_model_is_not_swapped_for_the_default_one(self, monkeypatch):
        monkeypatch.setenv("AGENTMEMRY_RUNTIME", "onnx")
        with pytest.raises(ValueError, match="all-mpnet-base-v2"):
            _pick_runtime("all-mpnet-base-v2")

    def test_unknown_runtime(self, monkeypatch):
        monkeypatch.setenv("AGENTMEMRY_RUNTIME", "tensorflow")
        with pytest.raises(ValueError, match="sentence-transformers, onnx"):
            _pick_runtime(DEFAULT_MODEL)


# Not importorskip: that would import onnxruntime here, with its telemetry on.
@pytest.mark.skipif(not find_spec("onnxruntime"), reason="needs agentmemry[onnx]")
def test_onnxruntime_is_loaded_with_its_telemetry_off(tmp_path):
    """With telemetry on, importing it is enough to write a device id under the home folder."""
    # GITHUB_ACTIONS and CI may turn telemetry off by themselves, which would hide a mistake.
    hidden = {"ORT_DISABLE_TELEMETRY", "GITHUB_ACTIONS", "CI", "XDG_CACHE_HOME"}
    env = {k: v for k, v in os.environ.items() if k not in hidden}
    code = "from agentmemry.onnx_model import _import_onnxruntime as load; print(load().__name__)"
    done = subprocess.run(
        [sys.executable, "-c", code], env={**env, "HOME": str(tmp_path)}, capture_output=True, text=True
    )
    assert done.stdout.strip() == "onnxruntime", done.stderr
    assert list(tmp_path.rglob("*")) == []


class TestModelFiles:
    @pytest.fixture
    def hub(self, monkeypatch):
        """A stand-in for Hugging Face. Set hub.cached and hub.online; it records each call."""
        huggingface_hub = pytest.importorskip("huggingface_hub")
        from huggingface_hub.errors import LocalEntryNotFoundError

        class Hub:
            cached = online = False

            def __init__(self):
                self.calls = []

            def download(self, repo, name, local_files_only=False):
                self.calls.append("cache" if local_files_only else "network")
                if local_files_only and not self.cached:
                    raise LocalEntryNotFoundError("not in the cache")
                if not local_files_only and not self.online:
                    raise RuntimeError("no route to host")
                return f"/cache/{name}"

        hub = Hub()
        monkeypatch.setattr(huggingface_hub, "hf_hub_download", hub.download)
        return hub

    def test_cached_files_need_no_network(self, hub):
        hub.cached = hub.online = True
        assert onnx_model._model_file("tokenizer.json") == "/cache/tokenizer.json"
        assert hub.calls == ["cache"]

    def test_missing_files_are_downloaded(self, hub):
        hub.online = True
        assert onnx_model._model_file("tokenizer.json") == "/cache/tokenizer.json"
        assert hub.calls == ["cache", "network"]

    def test_failed_download_says_what_and_why(self, hub):
        with pytest.raises(OSError, match="tokenizer.json.*no route to host"):
            onnx_model._model_file("tokenizer.json")
