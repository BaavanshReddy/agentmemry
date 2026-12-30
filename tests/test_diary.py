"""Tests for the diary example: tiers, questions, sharing and commands."""

import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

pytest.importorskip("cryptography")
sys.path.insert(0, str(Path(__file__).parent.parent / "examples"))

from diary import cli  # noqa: E402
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

    @pytest.mark.skipif(sys.platform == "win32", reason="Windows has no POSIX permissions")
    def test_new_folder_is_only_readable_by_the_owner(self, tmp_path):
        Diary(tmp_path / "from-code").close()
        cli.main(["--folder", str(tmp_path / "from-command"), "list"])
        for name in ("from-code", "from-command"):
            assert (tmp_path / name).stat().st_mode & 0o077 == 0
            assert (tmp_path / name / "entries.db").stat().st_mode & 0o077 == 0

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


class TestCommands:
    @pytest.fixture
    def diary_command(self, folder, monkeypatch, capsys):
        import io

        # Port 1 refuses connections, so this also covers "Ollama is not running".
        monkeypatch.setattr(cli, "LocalModel", lambda model: cli_model("http://127.0.0.1:1"))
        monkeypatch.setattr(cli.getpass, "getpass", lambda prompt: "pw")

        def run(*args, typed=""):
            monkeypatch.setattr("sys.stdin", io.StringIO(typed))
            code = cli.main(["--folder", str(folder), *args])
            output = capsys.readouterr()
            return code, output.out + output.err

        return run

    def test_write_list_and_ask_without_ollama(self, diary_command):
        assert diary_command("write", "planted tomatoes", "--tag", "garden")[0] == 0
        assert "#garden" in diary_command("list")[1]
        code, output = diary_command("ask", "tomatoes")
        assert code == 0
        assert "could not reach Ollama" in output and "planted tomatoes" in output

    def test_private_entry_round_trip(self, diary_command):
        assert diary_command("write", "--private", typed="a secret\n")[0] == 0
        assert "secret" not in diary_command("list")[1]
        assert "a secret" in diary_command("list", "--vault")[1]

    def test_private_text_on_the_command_line_is_refused(self, diary_command, folder):
        code, output = diary_command("write", "--private", "a secret")
        assert code == 1 and "shell history" in output
        assert "a secret" not in diary_command("list", "--vault")[1]

    def test_wrong_passphrase_message(self, diary_command, monkeypatch):
        diary_command("write", "--private", typed="a secret")
        monkeypatch.setattr(cli.getpass, "getpass", lambda prompt: "other")
        code, output = diary_command("list", "--vault")
        assert code == 1 and "does not open" in output

    def test_export_twice(self, diary_command, tmp_path):
        diary_command("write", "hello", "--shareable")
        target = str(tmp_path / "out.json")
        assert "Saved 1" in diary_command("export", target)[1]
        assert "already exists" in diary_command("export", target)[1]


def cli_model(url):
    from diary.llm import LocalModel

    return LocalModel("m", url)
