"""
End-to-end tests with the real embedding model, for behaviour that depends on
what real similarity scores look like. Downloads the model on first use.
"""

import sys
from datetime import datetime
from pathlib import Path

import pytest

from agentmemry import Memory

sys.path.insert(0, str(Path(__file__).parent.parent / "examples"))


@pytest.fixture
def mem(tmp_path):
    with Memory(db_path=str(tmp_path / "memory.db")) as memory:
        yield memory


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
