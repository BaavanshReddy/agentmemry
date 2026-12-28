"""Tests for tags, source, importance and timestamps on memories."""

import sqlite3
import time
from datetime import date, datetime, timezone

import pytest

from agentmemry import Memory
from agentmemry.embeddings import to_bytes


def make_v01_database(path, embed):
    """Create a database with the exact schema that 0.1.x wrote."""
    conn = sqlite3.connect(path)
    conn.execute("""
        CREATE TABLE memories (
            id          TEXT PRIMARY KEY,
            agent_id    TEXT NOT NULL DEFAULT 'default',
            content     TEXT NOT NULL,
            metadata    TEXT NOT NULL DEFAULT '{}',
            embedding   BLOB,
            created_at  REAL NOT NULL,
            updated_at  REAL NOT NULL
        )
    """)
    conn.execute(
        "INSERT INTO memories VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("old", "default", "written by 0.1", '{"k": 1}', to_bytes(embed("written by 0.1")), 5.0, 5.0),
    )
    conn.commit()
    conn.close()


class TestMigration:
    def test_v01_database_opens_with_defaults(self, tmp_path, fake_embed):
        path = str(tmp_path / "old.db")
        make_v01_database(path, fake_embed)
        with Memory(db_path=path) as mem:
            row = mem.get_by_id("old")
            assert row["content"] == "written by 0.1"
            assert row["metadata"] == {"k": 1}
            assert (row["tags"], row["source"], row["importance"]) == ([], None, 0.5)
            assert mem.search("written by")[0]["id"] == "old"

    def test_reopening_a_migrated_database_is_safe(self, tmp_path, fake_embed):
        path = str(tmp_path / "old.db")
        make_v01_database(path, fake_embed)
        for _ in range(2):
            with Memory(db_path=path) as mem:
                assert mem.stats()["total_memories"] == 1


@pytest.fixture
def mem(tmp_path, fake_embed):
    with Memory(db_path=str(tmp_path / "memory.db")) as memory:
        yield memory


class TestAddFields:
    def test_fields_are_stored(self, mem):
        mid = mem.add("ship on friday", tags=["work", "deadline"], source="slack", importance=0.9)
        row = mem.get_by_id(mid)
        assert row["tags"] == ["work", "deadline"]
        assert row["source"] == "slack"
        assert row["importance"] == 0.9

    def test_defaults(self, mem):
        before = time.time()
        row = mem.get_by_id(mem.add("plain"))
        assert (row["tags"], row["source"], row["importance"]) == ([], None, 0.5)
        assert before <= row["created_at"] <= time.time()

    def test_search_results_include_fields(self, mem):
        mem.add("ship on friday", tags="work")
        assert mem.search("ship friday")[0]["tags"] == ["work"]

    def test_tags_are_normalised(self, mem):
        row = mem.get_by_id(mem.add("x", tags=[" Work ", "work", "Home"]))
        assert row["tags"] == ["work", "home"]

    @pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan")])
    def test_importance_out_of_range_is_rejected(self, mem, bad):
        with pytest.raises(ValueError):
            mem.add("x", importance=bad)
        assert mem.get_all() == []

    def test_empty_and_non_string_tags_are_rejected(self, mem):
        with pytest.raises(ValueError):
            mem.add("x", tags=[" "])
        with pytest.raises(TypeError):
            mem.add("x", tags=[3])


class TestCreatedAt:
    @pytest.mark.parametrize(
        "value, expected",
        [
            (1000, 1000.0),
            (datetime(2026, 1, 2, tzinfo=timezone.utc), 1767312000.0),
            (date(2026, 1, 2), datetime(2026, 1, 2).timestamp()),
        ],
    )
    def test_accepts_timestamp_datetime_and_date(self, mem, value, expected):
        row = mem.get_by_id(mem.add("x", created_at=value))
        assert row["created_at"] == expected

    def test_get_all_orders_by_created_at(self, mem):
        mem.add("newer", created_at=2000)
        mem.add("older", created_at=1000)
        assert [m["content"] for m in mem.get_all()] == ["newer", "older"]

    def test_rejects_other_types(self, mem):
        with pytest.raises(TypeError):
            mem.add("x", created_at="yesterday")
