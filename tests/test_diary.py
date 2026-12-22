"""Tests for the diary example: tiers, questions, sharing and commands."""

import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

pytest.importorskip("cryptography")
sys.path.insert(0, str(Path(__file__).parent.parent / "examples"))

from diary import vault as vault_module  # noqa: E402
from diary.journal import Diary  # noqa: E402
from diary.vault import Vault  # noqa: E402

NOW = datetime(2026, 12, 22, 15, 0)


class FakeModel:
    def __init__(self):
        self.prompts = []

    def reply(self, system, prompt):
        self.prompts.append(prompt)
        return "a reply"


@pytest.fixture(autouse=True)
def offline(fake_embed, monkeypatch):
    monkeypatch.setattr(vault_module, "embed", fake_embed)
    monkeypatch.setattr(vault_module, "SCRYPT_N", 2**10)


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "diary"


@pytest.fixture
def diary(folder):
    folder.mkdir()
    return Diary(folder, vault=Vault(str(folder / "vault.db"), "pw"), model=FakeModel())


class TestTiers:
    def test_private_entry_never_reaches_the_plain_database(self, diary, folder):
        diary.write("the surgery scares me", private=True)
        assert diary.entries.get_all() == []
        diary.close()
        for file in folder.iterdir():
            assert b"surgery" not in file.read_bytes()

    def test_private_entries_are_hidden_while_locked(self, diary, folder):
        diary.write("bought plums")
        diary.write("secret plums", private=True)
        locked = Diary(folder)
        assert [e["content"] for e in locked.recent()] == ["bought plums"]
        assert [e["content"] for e in locked.find("plums")] == ["bought plums"]
        assert len(diary.recent()) == 2

    def test_private_needs_an_unlocked_vault(self, folder):
        with pytest.raises(ValueError, match="unlock"):
            Diary(folder).write("x", private=True)

    def test_private_and_shareable_conflict(self, diary):
        with pytest.raises(ValueError):
            diary.write("x", private=True, shareable=True)


class TestAsk:
    def test_period_limits_entries_even_when_wording_differs(self, diary):
        diary.write("rent went up again", created_at=datetime(2026, 11, 10))
        diary.write("worried about nothing", created_at=datetime(2026, 12, 10))
        answer, used = diary.ask("what was I worried about last month?", now=NOW)
        assert answer == "a reply"
        assert [e["content"] for e in used] == ["rent went up again"]
        assert "Tue 10 Nov 2026" in diary.model.prompts[0]
        assert "nothing" not in diary.model.prompts[0]

    def test_model_is_not_asked_when_nothing_matches(self, diary):
        assert diary.ask("how is the parrot?") == (None, [])
        assert diary.model.prompts == []

    def test_without_a_model_the_entries_still_come_back(self, folder):
        diary = Diary(folder)
        diary.write("fixed the bike")
        answer, used = diary.ask("bike")
        assert answer is None and len(used) == 1

    def test_respond_uses_older_entries(self, diary):
        diary.write("bike has a flat tyre")
        diary.write("fixed the bike")
        diary.respond("fixed the bike")
        older = diary.model.prompts[0].split("just wrote")[0]
        assert "flat tyre" in older and "fixed" not in older


class TestSharing:
    def test_only_marked_entries_are_exported(self, diary, tmp_path):
        diary.write("ordinary note")
        diary.write("private note", private=True)
        diary.write("trip to the lake", tags=["travel"], shareable=True)
        target = tmp_path / "out.json"
        assert diary.export_shareable(target) == 1
        data = json.loads(target.read_text())
        assert [(e["text"], e["tags"]) for e in data] == [("trip to the lake", ["travel"])]

    def test_marking_and_unmarking(self, diary, tmp_path):
        entry_id = diary.write("a note", tags=["x"])
        diary.set_shareable(entry_id[:8], True)
        assert diary.export_shareable(tmp_path / "1.json") == 1
        diary.set_shareable(entry_id[:8], False)
        assert diary.export_shareable(tmp_path / "2.json") == 0
        assert diary.entries.get_by_id(entry_id)["tags"] == ["x"]

    def test_vault_entries_cannot_be_marked(self, diary):
        entry_id = diary.write("secret", private=True)
        with pytest.raises(ValueError):
            diary.set_shareable(entry_id, True)

    def test_export_does_not_overwrite(self, diary, tmp_path):
        target = tmp_path / "out.json"
        target.write_text("keep me")
        with pytest.raises(FileExistsError):
            diary.export_shareable(target)
        assert target.read_text() == "keep me"
