"""Tests for filtering memories by tag, source, date and importance."""

from datetime import datetime

import pytest

from agentmemry import Memory


@pytest.fixture
def mem(tmp_path, fake_embed):
    with Memory(db_path=str(tmp_path / "memory.db")) as memory:
        memory.add("note one", tags=["work", "urgent"], source="slack", importance=0.9, created_at=100)
        memory.add("note two", tags=["work"], source="email", importance=0.5, created_at=200)
        memory.add("note three", tags=["home"], source="slack", importance=0.1, created_at=300)
        yield memory


def names(rows):
    return {r["content"].split()[1] for r in rows}


CASES = [
    ({}, {"one", "two", "three"}),
    ({"tags": "work"}, {"one", "two"}),
    ({"tags": "WORK "}, {"one", "two"}),
    ({"tags": ["urgent", "home"]}, {"one", "three"}),
    ({"tags": ["work", "urgent"], "match_all_tags": True}, {"one"}),
    ({"tags": ["work", "home"], "match_all_tags": True}, set()),
    ({"tags": "wor"}, set()),
    ({"source": "slack"}, {"one", "three"}),
    ({"since": 200}, {"two", "three"}),
    ({"until": 200}, {"one"}),
    ({"since": 200, "until": 300}, {"two"}),
    ({"since": datetime.fromtimestamp(250)}, {"three"}),
    ({"min_importance": 0.5}, {"one", "two"}),
    ({"tags": "work", "source": "slack"}, {"one"}),
]


@pytest.mark.parametrize("filters, expected", CASES)
def test_get_all_filters(mem, filters, expected):
    assert names(mem.get_all(**filters)) == expected


@pytest.mark.parametrize("diverse", [False, True])
@pytest.mark.parametrize("filters, expected", CASES)
def test_search_filters(mem, filters, expected, diverse):
    assert names(mem.search("note", diverse=diverse, **filters)) == expected


def test_top_k_counts_only_filtered_memories(mem):
    # The filter must run before the cut to top_k, not after it.
    assert names(mem.search("note one", top_k=1, tags="home")) == {"three"}


def test_get_context_accepts_filters(mem):
    assert mem.get_context("note", tags="home") == "Relevant memory: note three"


def test_filters_do_not_cross_agents(mem):
    other = Memory(agent_id="other", db_path=str(mem._storage.db_path))
    assert other.get_all(tags="work") == []


@pytest.mark.parametrize("diverse", [False, True])
def test_explicit_search_limits(mem, diverse):
    mem.top_k = 2
    assert len(mem.search("note", diverse=diverse)) == 2
    assert mem.search("note", top_k=0, diverse=diverse) == []
    assert mem.get_context("note", top_k=0, diverse=diverse) == ""
    with pytest.raises(ValueError, match="top_k"):
        mem.search("note", top_k=-1, diverse=diverse)


def test_zero_default_skips_embedding(mem, monkeypatch):
    mem.top_k = 0
    with monkeypatch.context() as patch:
        patch.setattr("agentmemry.memory.embed", lambda *_: pytest.fail("unexpected embedding"))
        assert mem.search("note") == []
    assert len(mem.search("note", top_k=1)) == 1
