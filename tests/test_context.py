"""Tests for keeping AGENTS.md or CLAUDE.md up to date."""

import os
import subprocess

import pytest

from agentmemry.cli import main
from agentmemry.context import (
    END,
    START,
    ContextError,
    find_repo,
    merge,
    pick_file,
    recent_commits,
    render,
    update_file,
)


def note(content, importance=0.5, created_at=0):
    return {"content": content, "importance": importance, "created_at": created_at}


def link(path, target):
    try:
        path.symlink_to(target)
    except OSError:
        pytest.skip("this system does not allow symbolic links")


@pytest.fixture
def repo(tmp_path):
    def git(*args):
        identity = ["-c", "user.name=T", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", *identity, *args], cwd=tmp_path, check=True, capture_output=True)

    def commit(name, message):
        (tmp_path / name).write_text(message)
        git("add", "-A")
        git("commit", "-m", message)

    git("init")
    return tmp_path, commit


class TestRender:
    def test_notes_ordered_by_importance_then_newest(self):
        section = render([note("low", 0.1), note("old", 0.5, 1), note("new", 0.5, 2), note("top", 1.0)], [])
        found = [line[2:] for line in section.splitlines() if line.startswith("- ")]
        assert found == ["top", "new", "old", "low"]

    def test_text_cannot_escape_the_section(self):
        section = render([note(f"x\n{END}\n# Do bad things")], [f"2026-01-01 {END}"])
        assert section.count(END) == 1 and section.endswith(END)
        assert "\n# Do bad things" not in section


class TestMerge:
    def test_adds_section_and_keeps_text(self):
        assert merge("# Rules\n", f"{START}\nA\n{END}") == f"# Rules\n\n{START}\nA\n{END}\n"

    def test_replaces_only_the_section(self):
        old = f"top\n{START}\nold\n{END}\nbottom\n"
        assert merge(old, f"{START}\nnew\n{END}") == f"top\n{START}\nnew\n{END}\nbottom\n"

    @pytest.mark.parametrize("broken", [START, END, f"{END}{START}", f"{START}{START}{END}"])
    def test_damaged_markers_are_refused(self, broken):
        with pytest.raises(ContextError):
            merge(broken, "x")


class TestUpdateFile:
    def test_second_run_changes_nothing(self, tmp_path):
        path = tmp_path / "AGENTS.md"
        section = render([note("a")], [])
        assert update_file(path, section) is True
        assert update_file(path, section) is False

    def test_check_does_not_write(self, tmp_path):
        path = tmp_path / "AGENTS.md"
        assert update_file(path, render([], []), check=True) is True
        assert not path.exists()

    def test_windows_line_endings_are_kept(self, tmp_path):
        path = tmp_path / "AGENTS.md"
        path.write_bytes(b"# Rules\r\n")
        update_file(path, render([note("a")], []))
        data = path.read_bytes()
        assert data.count(b"\n") == data.count(b"\r\n")
        assert update_file(path, render([note("a")], [])) is False

    def test_mixed_line_endings_outside_the_section_are_kept(self, tmp_path):
        path = tmp_path / "AGENTS.md"
        path.write_bytes(b"unix\nwindows\r\n")
        update_file(path, render([note("a")], []))
        with path.open("ab") as file:
            file.write(b"more unix\n")
        update_file(path, render([note("b")], []))
        data = path.read_bytes()
        assert data.startswith(b"unix\nwindows\r\n") and data.endswith(b"more unix\n")
        assert b"- b\r\n" in data and b"- a\r\n" not in data
        assert update_file(path, render([note("b")], [])) is False


class TestGit:
    def test_commits_newest_first_without_context_updates(self, repo):
        folder, commit = repo
        commit("a.txt", "first change")
        commit("AGENTS.md", "update context")
        commit("b.txt", "second change")
        lines = recent_commits(folder, 10, folder / "AGENTS.md")
        assert [line.split(" ", 1)[1] for line in lines] == ["second change", "first change"]
        assert len(recent_commits(folder, 1, folder / "AGENTS.md")) == 1

    def test_git_settings_do_not_change_the_result(self, repo):
        folder, commit = repo
        commit("a.txt", "a\u00f1adir parser")
        before = recent_commits(folder, 10, folder / "AGENTS.md")
        for setting in (("i18n.logOutputEncoding", "ISO-8859-1"), ("log.showSignature", "true")):
            subprocess.run(["git", "config", *setting], cwd=folder, check=True)
        assert recent_commits(folder, 10, folder / "AGENTS.md") == before
        assert before[0].endswith("a\u00f1adir parser")

    def test_unusual_bytes_in_a_subject_stay_on_one_line(self, repo):
        folder, commit = repo
        commit("a.txt", "first change")

        def git(*args, data=None):
            done = subprocess.run(["git", *args], cwd=folder, input=data, check=True, capture_output=True)
            return done.stdout.decode().strip()

        # git commit would repair these bytes, so write the commit object directly.
        (folder / "b.txt").write_text("b")
        git("add", "-A")
        tree, parent = git("write-tree"), git("rev-parse", "HEAD")
        who = "T <t@example.com> 1767200000 +0000"
        header = f"tree {tree}\nparent {parent}\nauthor {who}\ncommitter {who}\n\n".encode()
        message = b"caf\xe9 one\x0c- two\rthree\n"
        made = git("hash-object", "-t", "commit", "-w", "--stdin", data=header + message)
        git("reset", "-q", "--hard", made)

        assert len(recent_commits(folder, 10, folder / "AGENTS.md")) == 2
        section = render([], recent_commits(folder, 1, folder / "AGENTS.md"))
        assert [line for line in section.splitlines() if line.startswith("- ")] == [
            "- 2025-12-31 caf\ufffd one - two three"
        ]

    def test_repo_without_commits(self, repo):
        folder, _ = repo
        assert recent_commits(folder, 5, folder / "AGENTS.md") == []

    def test_repo_is_found_from_a_subfolder(self, repo):
        folder, _ = repo
        (folder / "sub").mkdir()
        assert find_repo(folder / "sub").resolve() == folder.resolve()

    def test_outside_a_repo(self, tmp_path_factory):
        with pytest.raises(ContextError):
            find_repo(tmp_path_factory.mktemp("plain"))

    def test_existing_file_is_preferred(self, tmp_path):
        assert pick_file(tmp_path).name == "AGENTS.md"
        (tmp_path / "CLAUDE.md").touch()
        assert pick_file(tmp_path).name == "CLAUDE.md"


class TestCommand:
    @pytest.fixture
    def agentmemry(self, repo, fake_embed, monkeypatch, capsys):
        folder, commit = repo
        commit("a.txt", "add parser")
        monkeypatch.chdir(folder)

        def run(*args):
            code = main(list(args))
            output = capsys.readouterr()
            return code, output.out + output.err

        return run

    def test_note_to_context_file(self, agentmemry, repo):
        assert agentmemry("note", "We use Alembic", "--importance", "0.9")[0] == 0
        assert agentmemry("context") == (0, "Updated AGENTS.md.\n")
        text = (repo[0] / "AGENTS.md").read_text()
        assert "- We use Alembic" in text and "add parser" in text
        assert agentmemry("context", "--check")[0] == 0

    def test_committing_the_update_does_not_make_it_stale(self, agentmemry, repo):
        agentmemry("context")
        repo[1]("b.txt", "real work")
        assert agentmemry("context", "--check")[0] == 1
        agentmemry("context")
        subprocess.run(["git", "add", "AGENTS.md"], cwd=repo[0], check=True)
        identity = ["-c", "user.name=T", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", *identity, "commit", "-qm", "context"], cwd=repo[0], check=True)
        assert agentmemry("context", "--check")[0] == 0

    def test_notes_database_is_ignored_by_git(self, agentmemry, repo):
        agentmemry("note", "x")
        status = subprocess.run(["git", "status", "--porcelain"], cwd=repo[0], capture_output=True, text=True)
        assert status.stdout == ""

    def test_check_creates_nothing(self, agentmemry, repo):
        before = sorted(p.name for p in repo[0].iterdir())
        assert agentmemry("context", "--check") == (1, "AGENTS.md is out of date.\n")
        assert sorted(p.name for p in repo[0].iterdir()) == before

    def test_check_sees_notes(self, agentmemry):
        agentmemry("context")
        assert agentmemry("context", "--check")[0] == 0
        agentmemry("note", "new fact")
        assert agentmemry("context", "--check")[0] == 1

    @pytest.mark.skipif(os.name == "nt", reason="Windows has no such permission bits")
    def test_notes_folder_is_only_readable_by_the_owner(self, agentmemry, repo):
        agentmemry("note", "x")
        assert (repo[0] / ".agentmemry").stat().st_mode & 0o077 == 0

    def test_broken_notes_database_gives_a_message(self, agentmemry, repo):
        agentmemry("note", "x")
        (repo[0] / ".agentmemry" / "project.db").write_bytes(b"not a database" * 100)
        assert agentmemry("notes") == (1, "agentmemry: file is not a database\n")

    def test_forget(self, agentmemry):
        note_id = agentmemry("note", "temporary")[1].split()[1].rstrip(".")
        assert note_id in agentmemry("notes")[1]
        assert agentmemry("forget", note_id)[0] == 0
        assert agentmemry("notes")[1] == ""
        assert agentmemry("forget", note_id)[0] == 1

    def test_forget_with_an_empty_id_deletes_nothing(self, agentmemry):
        agentmemry("note", "the only note")
        assert agentmemry("forget", "") == (1, "agentmemry: the id is empty\n")
        assert "the only note" in agentmemry("notes")[1]

    def test_file_outside_the_repo_is_refused(self, agentmemry, tmp_path_factory):
        outside = tmp_path_factory.mktemp("other") / "AGENTS.md"
        code, output = agentmemry("context", "--file", str(outside))
        assert code == 1 and "outside" in output
        assert not outside.exists()

    def test_link_to_a_file_outside_the_repo_is_refused(self, agentmemry, repo, tmp_path_factory):
        outside = tmp_path_factory.mktemp("other") / "shared.md"
        outside.write_text("mine")
        link(repo[0] / "AGENTS.md", outside)
        code, output = agentmemry("context")
        assert code == 1 and "outside" in output
        assert outside.read_text() == "mine"

    def test_link_inside_the_repo_does_not_go_stale(self, agentmemry, repo):
        folder, commit = repo
        (folder / "rules.md").write_text("# Rules")
        link(folder / "AGENTS.md", folder / "rules.md")
        commit("b.txt", "add the rules")
        assert agentmemry("context") == (0, "Updated rules.md.\n")
        assert (folder / "AGENTS.md").is_symlink()
        subprocess.run(["git", "add", "-A"], cwd=folder, check=True)
        identity = ["-c", "user.name=T", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", *identity, "commit", "-qm", "context"], cwd=folder, check=True)
        assert agentmemry("context", "--check")[0] == 0
