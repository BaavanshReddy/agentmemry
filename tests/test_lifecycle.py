"""Tests for updating, forgetting and deduplicating memories."""

import pytest

from agentmemry import Memory


@pytest.fixture
def path(tmp_path):
    return str(tmp_path / "memory.db")


@pytest.fixture
def mem(path, fake_embed):
    with Memory(db_path=path) as memory:
        yield memory


class TestUpdate:
    def test_fields_are_kept_when_left_out(self, mem):
        mid = mem.add("old", tags=["a"], source="user", importance=0.9)
        assert mem.update(mid, "new") is True
        row = mem.get_by_id(mid)
        assert (row["content"], row["tags"], row["source"], row["importance"]) == ("new", ["a"], "user", 0.9)

    def test_fields_can_be_changed(self, mem):
        mid = mem.add("old", tags=["a"], importance=0.9)
        mem.update(mid, "new", tags=[], source="slack", importance=0.0)
        row = mem.get_by_id(mid)
        assert (row["tags"], row["source"], row["importance"]) == ([], "slack", 0.0)

    def test_updated_text_is_searchable(self, mem):
        mid = mem.add("the sky is blue")
        mem.update(mid, "postgres runs on port 5432")
        assert mem.search("postgres port")[0]["id"] == mid

    def test_created_at_is_kept(self, mem):
        mid = mem.add("old", created_at=100)
        mem.update(mid, "new")
        row = mem.get_by_id(mid)
        assert row["created_at"] == 100 and row["updated_at"] > 100

    def test_unknown_id_returns_false(self, mem):
        assert mem.update("nope", "new") is False
        assert mem.delete("nope") is False


class TestIdsAreScopedToTheAgent:
    def test_other_agent_cannot_read_update_or_delete_by_id(self, mem, path):
        mid = mem.add("private")
        other = Memory(agent_id="other", db_path=path)
        assert other.get_by_id(mid) is None
        assert other.update(mid, "changed") is False
        assert other.delete(mid) is False
        assert mem.get_by_id(mid)["content"] == "private"
