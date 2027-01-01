"""
check_release.py: use the built package the way a new user and an upgrading
user would. pytest does not collect this; the "package" job in CI runs it in an
environment that holds only the wheel. It uses the real embedding model.

    python tests/check_release.py old FOLDER    # with agentmemry 0.1.1 importable
    python tests/check_release.py new FOLDER    # with the new wheel installed
"""

import subprocess
import sys
import sysconfig
from importlib.metadata import version
from pathlib import Path

import agentmemry
from agentmemry import Memory

FACTS = ["The project uses PostgreSQL", "Priya is allergic to peanuts", "Standup is at 9:45"]


def write_with_old_version(database: Path):
    assert agentmemry.__version__ == "0.1.1", agentmemry.__version__
    with Memory(db_path=str(database)) as mem:
        for number, fact in enumerate(FACTS):
            mem.add(fact, metadata={"number": number})
    with Memory(agent_id="other", db_path=str(database)) as mem:
        mem.add("Belongs to another agent")


def upgrade(database: Path):
    """A database written by 0.1.1 keeps its memories and gains the new fields."""
    with Memory(db_path=str(database)) as mem:
        rows = mem.get_all()
        assert [r["content"] for r in rows] == FACTS[::-1]
        assert [r["metadata"] for r in rows] == [{"number": n} for n in (2, 1, 0)]
        assert all((r["tags"], r["source"], r["importance"]) == ([], None, 0.5) for r in rows)
        # The stored vectors still match what this version computes for the same text.
        for fact in FACTS:
            best = mem.search(fact)[0]
            assert best["content"] == fact and best["score"] > 0.999, best
        mem.add("Deploys are frozen in December", tags="work")
        assert len(mem.get_all(tags="work")) == 1
    with Memory(agent_id="other", db_path=str(database)) as mem:
        assert len(mem.get_all()) == 1


def fresh_install(folder: Path):
    """The wheel holds the right version, and works from a folder of its own."""
    assert version("agentmemry") == agentmemry.__version__
    installed = Path(agentmemry.__file__).resolve()
    assert installed.is_relative_to(Path(sysconfig.get_path("purelib")).resolve()), installed

    with Memory(db_path=str(folder / "new.db")) as mem:
        for fact in FACTS:
            mem.add(fact)
        assert mem.search("which database do we use?")[0]["content"] == FACTS[0]

    scripts = Path(sysconfig.get_path("scripts"))
    done = subprocess.run([scripts / "agentmemry", "--help"], capture_output=True, text=True)
    assert done.returncode == 0 and "context" in done.stdout, done
    # Without its optional extra, the MCP server says what to install.
    done = subprocess.run([scripts / "agentmemry-mcp"], capture_output=True, text=True)
    assert done.returncode == 1 and "agentmemry[mcp]" in done.stderr, done


if __name__ == "__main__":
    step, folder = sys.argv[1], Path(sys.argv[2])
    if step == "old":
        write_with_old_version(folder / "old.db")
    else:
        fresh_install(folder)
        upgrade(folder / "old.db")
    print(f"{step}: agentmemry {agentmemry.__version__} from {Path(agentmemry.__file__).parent} works")
