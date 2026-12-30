import numpy as np
import pytest

from agentmemry import Memory


@pytest.fixture
def agents(tmp_path, monkeypatch):
    # Namespace checks should run without downloading an embedding model.
    vectors = {"cat": [1, 0], "dog": [0, 1]}
    monkeypatch.setattr(
        "agentmemry.memory.embed",
        lambda text, model: np.array(vectors[text], dtype=np.float32),
    )
    db = tmp_path / "shared.db"
    return Memory("a", db), Memory("b", db)


def test_id_operations_stay_in_namespace(agents):
    owner, other = agents
    key = owner.add("cat")
    assert other.get_by_id(key) is None
    other.update(key, "dog")
    assert owner.get_by_id(key)["content"] == "cat"
    other.delete(key)
    assert owner.get_by_id(key) is not None
    owner.update(key, "dog")
    assert owner.get_by_id(key)["content"] == "dog"
    owner.delete(key)
    assert owner.get_by_id(key) is None


@pytest.mark.parametrize("diverse", [False, True])
def test_search_limits_apply_before_ranking(agents, diverse):
    mem, _ = agents
    mem.add("cat")
    mem.add("dog")
    assert mem.search("cat", top_k=0, diverse=diverse) == []
    with pytest.raises(ValueError, match="top_k"):
        mem.search("cat", top_k=-1, diverse=diverse)
    results = mem.search("cat", threshold=0.9, diverse=diverse)
    assert [row["content"] for row in results] == ["cat"]
    assert len(mem.search("cat", threshold=0, diverse=diverse)) == 2


def test_reopen_preserves_note_and_owner(tmp_path, monkeypatch):
    path = tmp_path / "project.db"
    vector = np.array([1, 0], dtype=np.float32)
    with monkeypatch.context() as patch:
        patch.setattr("agentmemry.memory.embed", lambda *_: vector)
        with Memory("coding_assistant", path) as session:
            key = session.add("We use Alembic for migrations.")
    with Memory("coding_assistant", path) as session:
        assert session.get_by_id(key)["content"] == "We use Alembic for migrations."
    with Memory("reviewer", path) as other:
        assert other.get_by_id(key) is None
