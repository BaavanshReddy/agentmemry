"""
End-to-end tests with the real embedding model, for behaviour that depends on
what real similarity scores look like. Downloads the model on first use.
"""

import sys
from datetime import datetime
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from agentmemry import Memory
from agentmemry.embeddings import embed

sys.path.insert(0, str(Path(__file__).parent.parent / "examples"))


@pytest.fixture
def mem(tmp_path):
    with Memory(db_path=str(tmp_path / "memory.db")) as memory:
        yield memory


@pytest.mark.skipif(not find_spec("onnxruntime"), reason="needs agentmemry[onnx]")
class TestOnnxRuntime:
    """The ONNX runtime must be able to take over a database written with PyTorch."""

    TEXTS = [
        "The project uses FastAPI and PostgreSQL",
        "what backend stack are we using?",
        "Standup is at 9:45, except on Fridays (10:15).",
        "  Two lines,\n\tand odd   spacing  ",
        "Café Müller opens at 8, 東京 closes at 9 \U0001f642",
        "x",
        "",
        "The quarterly report covers revenue, hiring and infrastructure. " * 60,
    ]

    @pytest.fixture
    def use(self, monkeypatch):
        return lambda runtime: monkeypatch.setenv("AGENTMEMRY_RUNTIME", runtime)

    def test_vectors_match(self, use):
        # More texts than fit in one batch, so short ones also get padded to long ones.
        texts = self.TEXTS + [f"Note {n} about topic {n % 7}" for n in range(60)]
        use("sentence-transformers")
        expected = embed(texts)
        use("onnx")
        together = embed(texts)
        alone = np.stack([embed(text) for text in texts])
        assert together.shape == expected.shape and together.dtype == np.float32
        # A similarity score cannot move by more than this distance, and scores have 4 decimals.
        for vectors in (together, alone):
            assert np.linalg.norm(vectors - expected, axis=1).max() < 1e-5

    def test_no_texts(self, use):
        use("onnx")
        assert len(embed([])) == 0

    def test_search_results_stay_the_same(self, use, mem):
        use("sentence-transformers")
        for text in self.TEXTS[:5]:
            mem.add(text)
        query = "when do we meet in the morning?"
        before = mem.search(query, threshold=-1.0)
        use("onnx")
        after = mem.search(query, threshold=-1.0)
        assert len(after) == 5
        assert [m["id"] for m in after] == [m["id"] for m in before]
        assert [m["score"] for m in after] == pytest.approx([m["score"] for m in before], abs=2e-4)
        mem.add("The office is closed on December 24")
        assert mem.search("when is the office closed?")[0]["content"] == "The office is closed on December 24"


class TestDeduplicateDefaults:
    def test_same_sentence_with_other_punctuation_is_a_duplicate(self, mem):
        mem.add("The user prefers dark mode")
        mem.add("the user prefers dark mode.")
        assert len(mem.deduplicate()) == 1

    @pytest.mark.parametrize(
        "first, second",
        [
            ("The user likes coffee", "The user does not like coffee"),
            ("Standup is at 9:00", "Standup is at 10:00"),
            ("Priya leads the payments team", "Marcus leads the payments team"),
            ("Deploys happen on Monday", "Deploys happen on Tuesday"),
        ],
    )
    def test_similar_wording_with_another_meaning_is_kept(self, mem, first, second):
        mem.add(first)
        mem.add(second)
        assert mem.deduplicate() == []


def test_diary_finds_private_and_ordinary_entries(tmp_path):
    pytest.importorskip("cryptography")
    from diary.journal import Diary
    from diary.vault import Vault

    diary = Diary(tmp_path, vault=Vault(str(tmp_path / "vault.db"), "a passphrase"))
    diary.write("Had pasta with Lena", created_at=datetime(2026, 11, 3))
    diary.write("Scared the company will let me go", private=True, created_at=datetime(2026, 11, 9))
    assert diary.find("Am I anxious about losing my job?")[-1]["private"] is True
    november = diary.find("what was I worried about last month?", now=datetime(2026, 12, 22))
    assert len(november) == 2


def test_project_note_reaches_the_context_file(tmp_path, monkeypatch):
    import subprocess

    from agentmemry.cli import main

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    monkeypatch.chdir(tmp_path)
    assert main(["note", "We use Alembic for migrations"]) == 0
    assert main(["context"]) == 0
    assert "- We use Alembic for migrations" in (tmp_path / "AGENTS.md").read_text()
