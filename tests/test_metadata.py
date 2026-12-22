"""Tests for tags, source, importance and timestamps on memories."""

import sqlite3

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
