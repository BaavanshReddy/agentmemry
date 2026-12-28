"""
Tests for agent isolation and for data surviving a restart.

These go through the public Memory API but use the offline fake embedder from
conftest.py, so no model download is needed.
"""

from agentmemry import Memory


def db(tmp_path):
    return str(tmp_path / "memory.db")


class TestAgentIsolation:
    def test_get_all_only_returns_own_agent(self, tmp_path, fake_embed):
        alice = Memory(agent_id="alice", db_path=db(tmp_path))
        bob = Memory(agent_id="bob", db_path=db(tmp_path))
        alice.add("alice likes green tea")
        bob.add("bob likes black coffee")

        assert [m["content"] for m in alice.get_all()] == ["alice likes green tea"]
        assert [m["content"] for m in bob.get_all()] == ["bob likes black coffee"]

    def test_search_never_returns_other_agents_memories(self, tmp_path, fake_embed):
        alice = Memory(agent_id="alice", db_path=db(tmp_path))
        bob = Memory(agent_id="bob", db_path=db(tmp_path))
        alice.add("the deploy password rotates on mondays")
        bob.add("standup is at ten")

        results = bob.search("deploy password mondays", threshold=0.0)
        assert all(r["agent_id"] == "bob" for r in results)
        diverse = bob.search("deploy password mondays", diverse=True)
        assert all(r["agent_id"] == "bob" for r in diverse)

    def test_clear_only_affects_own_agent(self, tmp_path, fake_embed):
        alice = Memory(agent_id="alice", db_path=db(tmp_path))
        bob = Memory(agent_id="bob", db_path=db(tmp_path))
        alice.add("first note")
        bob.add("second note")

        alice.clear()

        assert alice.get_all() == []
        assert len(bob.get_all()) == 1

    def test_stats_count_only_own_agent(self, tmp_path, fake_embed):
        alice = Memory(agent_id="alice", db_path=db(tmp_path))
        bob = Memory(agent_id="bob", db_path=db(tmp_path))
        for i in range(3):
            alice.add(f"alice note {i}")
        bob.add("bob note")

        assert alice.stats()["total_memories"] == 3
        assert bob.stats()["total_memories"] == 1


class TestPersistence:
    def test_memories_survive_reopen(self, tmp_path, fake_embed):
        path = db(tmp_path)
        with Memory(agent_id="agent", db_path=path) as mem:
            first = mem.add("project uses fastapi and postgresql", metadata={"source": "user"})
            mem.add("user prefers short answers")

        with Memory(agent_id="agent", db_path=path) as reopened:
            assert reopened.stats()["total_memories"] == 2
            stored = reopened.get_by_id(first)
            assert stored["content"] == "project uses fastapi and postgresql"
            assert stored["metadata"] == {"source": "user"}

    def test_search_works_after_reopen(self, tmp_path, fake_embed):
        path = db(tmp_path)
        with Memory(agent_id="agent", db_path=path) as mem:
            mem.add("the database is postgresql")
            mem.add("the user prefers dark mode")

        with Memory(agent_id="agent", db_path=path) as reopened:
            results = reopened.search("which database is used")
            assert results[0]["content"] == "the database is postgresql"

    def test_update_and_delete_persist(self, tmp_path, fake_embed):
        path = db(tmp_path)
        with Memory(agent_id="agent", db_path=path) as mem:
            kept = mem.add("old wording")
            removed = mem.add("temporary note")
            mem.update(kept, "new wording")
            mem.delete(removed)

        with Memory(agent_id="agent", db_path=path) as reopened:
            assert reopened.get_by_id(kept)["content"] == "new wording"
            assert reopened.get_by_id(removed) is None

    def test_isolation_holds_after_reopen(self, tmp_path, fake_embed):
        path = db(tmp_path)
        with Memory(agent_id="alice", db_path=path) as alice:
            alice.add("alice private note")

        with Memory(agent_id="bob", db_path=path) as bob:
            assert bob.get_all() == []
