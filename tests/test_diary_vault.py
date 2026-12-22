"""Tests for the encrypted vault in the diary example."""

import sys
from datetime import datetime
from pathlib import Path

import pytest

pytest.importorskip("cryptography")
sys.path.insert(0, str(Path(__file__).parent.parent / "examples"))

from diary import vault as vault_module  # noqa: E402
from diary.vault import Vault, WrongPassphrase  # noqa: E402

SECRET = "I told Quentin about the resignation letter"


@pytest.fixture
def path(tmp_path, fake_embed, monkeypatch):
    monkeypatch.setattr(vault_module, "embed", fake_embed)
    monkeypatch.setattr(vault_module, "SCRYPT_N", 2**10)  # keep tests fast
    return str(tmp_path / "vault.db")


def test_entries_survive_reopen(path):
    first = Vault(path, "correct horse")
    first.add(SECRET, tags=["work"], created_at=100)
    first.close()
    entry = Vault(path, "correct horse").get_all()[0]
    assert (entry["content"], entry["tags"], entry["created_at"]) == (SECRET, ["work"], 100)


def test_wrong_passphrase_is_rejected(path):
    Vault(path, "correct horse").add(SECRET)
    with pytest.raises(WrongPassphrase):
        Vault(path, "wrong horse")


def test_nothing_readable_on_disk(path, fake_embed):
    vault = Vault(path, "correct horse")
    vault.add(SECRET, tags=["confession"], created_at=1767312000)
    vault.close()
    raw = Path(path).read_bytes()
    for leak in (b"Quentin", b"resignation", b"confession", b"1767312000", b"correct horse"):
        assert leak not in raw
    assert fake_embed(SECRET).tobytes() not in raw


def test_file_is_only_readable_by_the_owner(path):
    Vault(path, "x")
    if sys.platform != "win32":
        assert Path(path).stat().st_mode & 0o077 == 0


def test_search_and_date_filter(path):
    vault = Vault(path, "x")
    vault.add("argued with the landlord", created_at=100)
    vault.add("planted tomatoes", created_at=200)
    assert vault.search("landlord argued")[0]["created_at"] == 100
    assert [e["content"] for e in vault.get_all(since=100, until=200)] == ["argued with the landlord"]


def test_accepts_datetimes_like_memory_does(path):
    vault = Vault(path, "x")
    vault.add("note", created_at=datetime(2026, 11, 9))
    assert len(vault.get_all(since=datetime(2026, 11, 9), until=datetime(2026, 11, 10))) == 1
    assert vault.get_all(since=datetime(2026, 11, 10)) == []


def test_delete(path):
    vault = Vault(path, "x")
    entry_id = vault.add("temporary")
    assert vault.delete(entry_id) is True
    assert vault.delete(entry_id) is False
    assert vault.get_all() == []


def test_empty_passphrase_is_rejected(path):
    with pytest.raises(ValueError):
        Vault(path, "")
