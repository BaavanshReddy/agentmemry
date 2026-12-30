"""
storage.py — SQLite-backed persistence layer for AgentMemry.
All memories live in a single local .db file. No cloud. No setup.
"""

import json
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Optional


class MemoryStorage:
    """
    Handles all SQLite read/write operations.
    Schema:
        memories(id, agent_id, content, metadata, embedding, created_at,
                 updated_at, tags, source, importance)

    Databases written by 0.1.x lack the last three columns. They are added in
    place, with default values, the first time the file is opened.
    """

    # Columns added after 0.1.x. Each needs a default so old rows stay valid.
    _ADDED_COLUMNS = {
        "tags": "TEXT NOT NULL DEFAULT '[]'",
        "source": "TEXT",
        "importance": "REAL NOT NULL DEFAULT 0.5",
    }

    def __init__(self, db_path: str = "agentmemry.db"):
        self.db_path = Path(db_path)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self):
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id          TEXT PRIMARY KEY,
                agent_id    TEXT NOT NULL DEFAULT 'default',
                content     TEXT NOT NULL,
                metadata    TEXT NOT NULL DEFAULT '{}',
                embedding   BLOB,
                created_at  REAL NOT NULL,
                updated_at  REAL NOT NULL
            )
        """)
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_agent ON memories(agent_id)"
        )
        self._add_missing_columns()
        self._conn.commit()

    def _add_missing_columns(self):
        existing = {r["name"] for r in self._conn.execute("PRAGMA table_info(memories)")}
        for name, definition in self._ADDED_COLUMNS.items():
            if name in existing:
                continue
            try:
                self._conn.execute(f"ALTER TABLE memories ADD COLUMN {name} {definition}")
            except sqlite3.OperationalError as error:
                # Another process opened the same old file and got there first.
                if "duplicate column" not in str(error):
                    raise

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def insert(
        self,
        content: str,
        embedding: bytes,
        agent_id: str = "default",
        metadata: Optional[dict] = None,
        tags: Optional[list[str]] = None,
        source: Optional[str] = None,
        importance: float = 0.5,
        created_at: Optional[float] = None,
    ) -> str:
        memory_id = str(uuid.uuid4())
        now = time.time() if created_at is None else created_at
        self._conn.execute(
            """
            INSERT INTO memories (id, agent_id, content, metadata, embedding,
                                  created_at, updated_at, tags, source, importance)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                memory_id,
                agent_id,
                content,
                json.dumps(metadata or {}),
                embedding,
                now,
                now,
                json.dumps(tags or []),
                source,
                importance,
            ),
        )
        self._conn.commit()
        return memory_id

    def update(
        self,
        memory_id: str,
        content: str,
        embedding: bytes,
        metadata: Optional[dict] = None,
        *,
        agent_id: str = "default",
        tags: Optional[list[str]] = None,
        source: Optional[str] = None,
        importance: Optional[float] = None,
    ) -> bool:
        """Update one memory. For tags, source and importance, None means keep."""
        cursor = self._conn.execute(
            """
            UPDATE memories
            SET content=?, embedding=?, metadata=?, updated_at=?,
                tags=COALESCE(?, tags),
                source=COALESCE(?, source),
                importance=COALESCE(?, importance)
            WHERE id=? AND agent_id=?
            """,
            (
                content,
                embedding,
                json.dumps(metadata or {}),
                time.time(),
                None if tags is None else json.dumps(tags),
                source,
                importance,
                memory_id,
                agent_id,
            ),
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def set_tags(self, memory_id: str, tags: list[str], *, agent_id: str = "default"):
        self._conn.execute(
            "UPDATE memories SET tags=? WHERE id=? AND agent_id=?",
            (json.dumps(tags), memory_id, agent_id),
        )
        self._conn.commit()

    def delete(self, memory_id: str, *, agent_id: str = "default") -> bool:
        return self.delete_many([memory_id], agent_id=agent_id) > 0

    def delete_many(self, memory_ids: list[str], *, agent_id: str = "default") -> int:
        """Delete several memories in one transaction. Returns how many existed."""
        with self._conn:
            return sum(
                self._conn.execute(
                    "DELETE FROM memories WHERE id=? AND agent_id=?", (memory_id, agent_id)
                ).rowcount
                for memory_id in memory_ids
            )

    def clear(self, agent_id: str = "default"):
        self._conn.execute("DELETE FROM memories WHERE agent_id=?", (agent_id,))
        self._conn.commit()

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get_all(self, agent_id: str = "default", **filters) -> list[dict]:
        """Return an agent's memories, newest first. See _where() for filters."""
        where, params = self._where(agent_id, **filters)
        rows = self._conn.execute(
            f"SELECT * FROM memories WHERE {where} ORDER BY created_at DESC", params
        ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_for_ranking(self, agent_id: str = "default", **filters) -> list[dict]:
        """
        Like get_all(), but only the fields that ranking needs. Skipping the
        text and JSON columns makes search much faster on large stores.
        """
        where, params = self._where(agent_id, **filters)
        rows = self._conn.execute(
            f"SELECT id, embedding, created_at FROM memories WHERE {where} ORDER BY created_at DESC",
            params,
        )
        return [{"id": r[0], "embedding": r[1], "created_at": r[2]} for r in rows]

    @staticmethod
    def _where(
        agent_id: str,
        tags: Optional[list[str]] = None,
        match_all_tags: bool = False,
        source: Optional[str] = None,
        since: Optional[float] = None,
        until: Optional[float] = None,
        min_importance: Optional[float] = None,
    ) -> tuple[str, list]:
        """Build a WHERE clause and its parameters. Filters combine with AND."""
        where = ["agent_id = ?"]
        params: list = [agent_id]
        if tags:
            marks = ", ".join("?" * len(tags))
            where.append(
                f"(SELECT COUNT(*) FROM json_each(memories.tags) WHERE value IN ({marks})) >= ?"
            )
            params += [*tags, len(tags) if match_all_tags else 1]
        for clause, value in (
            ("source = ?", source),
            ("created_at >= ?", since),
            ("created_at < ?", until),
            ("importance >= ?", min_importance),
        ):
            if value is not None:
                where.append(clause)
                params.append(value)
        return " AND ".join(where), params

    def get_by_id(self, memory_id: str, *, agent_id: str = "default") -> Optional[dict]:
        row = self._conn.execute(
            "SELECT * FROM memories WHERE id=? AND agent_id=?", (memory_id, agent_id)
        ).fetchone()
        return self._row_to_dict(row) if row else None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _row_to_dict(self, row: sqlite3.Row) -> dict:
        d = dict(row)
        d["metadata"] = json.loads(d["metadata"])
        d["tags"] = json.loads(d["tags"])
        return d

    def close(self):
        self._conn.close()
