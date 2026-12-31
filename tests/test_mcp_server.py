"""Tests for the MCP server, through a real MCP client."""

import asyncio
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("mcp")

from mcp import Client, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402

from agentmemry import Memory, mcp_server  # noqa: E402
from agentmemry.mcp_server import build_server  # noqa: E402


@pytest.fixture
def mem(tmp_path, fake_embed):
    with Memory(db_path=str(tmp_path / "memory.db")) as memory:
        yield memory


def call(mem, *calls):
    """Run tool calls in one client session and return each structured result."""

    async def session():
        async with Client(build_server(mem)) as client:
            results = [await client.call_tool(name, args) for name, args in calls]
        return [r.structured_content if not r.is_error else r for r in results]

    return asyncio.run(session())


def test_remember_then_recall(mem):
    saved, found = call(
        mem,
        ("remember", {"content": "we use alembic for migrations", "tags": ["project"], "importance": 0.8}),
        ("recall", {"query": "alembic migrations"}),
    )
    assert saved["tags"] == ["project"]
    assert [m["content"] for m in found["result"]] == ["we use alembic for migrations"]
    assert "embedding" not in found["result"][0]
    assert mem.get_by_id(saved["id"])["source"] == "mcp"


def test_recall_filters(mem):
    mem.add("note old", created_at=1000)
    mem.add("note new", tags=["a"])
    recent, tagged = call(
        mem, ("recall", {"query": "note", "days": 7}), ("recall", {"query": "note", "tags": ["a"]})
    )
    assert [m["content"] for m in recent["result"]] == ["note new"]
    assert [m["content"] for m in tagged["result"]] == ["note new"]


def test_list_recent(mem):
    for i in range(4):
        mem.add(f"note {i}", created_at=1000 + i)
    (listed,) = call(mem, ("list_recent", {"limit": 2}))
    assert [m["content"] for m in listed["result"]] == ["note 3", "note 2"]


def test_update_keeps_other_fields_and_forget_deletes(mem):
    mid = mem.add("old", metadata={"k": 1}, tags=["a"])
    call(mem, ("update_memory", {"memory_id": mid, "content": "new"}))
    row = mem.get_by_id(mid)
    assert (row["content"], row["metadata"], row["tags"]) == ("new", {"k": 1}, ["a"])
    first, second = call(mem, *[("forget_memory", {"memory_id": mid})] * 2)
    assert (first["result"], second["result"]) == ("Deleted.", "No memory has that id.")


def test_bad_values_save_nothing_and_say_what_was_wrong(mem):
    importance, limit = call(
        mem, ("remember", {"content": "x", "importance": 5}), ("recall", {"query": "x", "limit": -1})
    )
    assert importance.is_error and "between 0.0 and 1.0" in importance.content[0].text
    assert limit.is_error and "non-negative" in limit.content[0].text
    assert mem.get_all() == []


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no POSIX permissions")
def test_new_folder_is_only_readable_by_the_owner(tmp_path, monkeypatch):
    monkeypatch.setattr(mcp_server, "build_server", lambda memory: SimpleNamespace(run=lambda transport: None))
    assert mcp_server.main(["--db", str(tmp_path / "new" / "m.db")]) == 0
    assert (tmp_path / "new").stat().st_mode & 0o077 == 0


def test_runs_as_a_command_over_stdio(tmp_path):
    async def session():
        server = StdioServerParameters(
            command=sys.executable,
            args=["-c", "from agentmemry.mcp_server import main; main()", "--db", str(tmp_path / "sub" / "m.db")],
        )
        async with Client(stdio_client(server)) as client:
            tools = await client.list_tools()
            listed = await client.call_tool("list_recent", {})
        return {t.name for t in tools.tools}, listed.structured_content

    names, listed = asyncio.run(session())
    assert names == {"remember", "recall", "list_recent", "update_memory", "forget_memory"}
    assert listed == {"result": []}
