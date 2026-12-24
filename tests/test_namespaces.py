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
