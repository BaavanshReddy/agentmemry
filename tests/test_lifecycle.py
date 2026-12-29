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


class TestForget:
    @pytest.fixture(autouse=True)
    def notes(self, mem):
        mem.add("one", tags=["work"], source="slack", importance=0.9, created_at=100)
        mem.add("two", tags=["work"], importance=0.2, created_at=200)
        mem.add("three", tags=["home"], importance=0.2, created_at=300)

    @pytest.mark.parametrize(
        "filters, left",
        [
            ({"tags": "work"}, {"three"}),
            ({"source": "slack"}, {"two", "three"}),
            ({"until": 200}, {"two", "three"}),
            ({"since": 200}, {"one"}),
            ({"max_importance": 0.2}, {"one"}),
            ({"tags": "work", "max_importance": 0.5}, {"one", "three"}),
        ],
    )
    def test_deletes_only_matches(self, mem, filters, left):
        forgotten = mem.forget(**filters)
        assert {m["content"] for m in mem.get_all()} == left
        assert {m["content"] for m in forgotten} == {"one", "two", "three"} - left

    @pytest.mark.parametrize("filters", [{}, {"tags": []}, {"match_all_tags": True}])
    def test_refuses_to_run_without_a_filter(self, mem, filters):
        with pytest.raises(ValueError):
            mem.forget(**filters)
        assert len(mem.get_all()) == 3

    @pytest.mark.parametrize(
        "filters",
        [{"max_importance": 50}, {"max_importance": -1}, {"tags": [], "source": "slack"}],
    )
    def test_refuses_filters_that_would_delete_too_much(self, mem, filters):
        with pytest.raises(ValueError):
            mem.forget(**filters)
        assert len(mem.get_all()) == 3

    def test_dry_run_deletes_nothing(self, mem):
        assert len(mem.forget(tags="work", dry_run=True)) == 2
        assert len(mem.get_all()) == 3

    def test_other_agents_are_untouched(self, mem, path):
        other = Memory(agent_id="other", db_path=path)
        other.add("theirs", tags=["work"])
        mem.forget(tags="work")
        assert len(other.get_all()) == 1


class TestDeduplicate:
    def test_keeps_newest_and_merges_tags(self, mem):
        mem.add("user likes tea", tags=["a"], created_at=100)
        newest = mem.add("User likes tea!", tags=["b"], created_at=200)
        mem.add("user has a dog")
        removed = mem.deduplicate()
        assert [m["created_at"] for m in removed] == [100]
        assert len(mem.get_all()) == 2
        assert mem.get_by_id(newest)["tags"] == ["b", "a"]

    def test_importance_beats_age(self, mem):
        important = mem.add("user likes tea", importance=0.9, created_at=100)
        mem.add("user likes tea", created_at=200)
        mem.deduplicate()
        assert [m["id"] for m in mem.get_all()] == [important]

    @pytest.mark.parametrize(
        "one, other",
        [
            ("standup is at 9", "standup is at 10"),
            ("runs on version 1.5", "runs on version 5.1"),
            ("open from 9 to 5", "open from 5 to 9"),
            ("the freezer is at -5", "the freezer is at 5"),
            ("take .5 mg", "take 5 mg"),
        ],
    )
    def test_different_numbers_are_different_facts(self, mem, one, other):
        mem.add(one)
        mem.add(other)
        assert mem.find_duplicates(threshold=0.1) == []

    def test_same_numbers_can_be_duplicates(self, mem):
        mem.add("runs on version 1.5")
        mem.add("Runs on version 1.5.")
        assert len(mem.find_duplicates()) == 1

    def test_no_chaining(self, mem):
        # "a b c d" ~ "a b c e" ~ "a b f e", but the first and last are not close.
        mem.add("alpha beta gamma delta", created_at=300)
        mem.add("alpha beta gamma echo", created_at=200)
        mem.add("alpha beta foxtrot echo", created_at=100)
        groups = mem.find_duplicates(threshold=0.7)
        assert [[m["created_at"] for m in g] for g in groups] == [[300, 200]]

    def test_find_changes_nothing(self, mem):
        mem.add("same")
        mem.add("same")
        assert len(mem.find_duplicates()[0]) == 2
        assert len(mem.get_all()) == 2

    def test_empty_store(self, mem):
        assert mem.deduplicate() == []

    def test_bad_threshold(self, mem):
        with pytest.raises(ValueError):
            mem.deduplicate(threshold=0)
