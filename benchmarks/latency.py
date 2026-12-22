"""
latency.py: how long do add() and search() take as the store grows?

Uses random unit vectors in place of a real model, so the numbers cover
AgentMemry itself (SQLite plus ranking) and leave out the time the embedding
model needs. Nothing is downloaded.

    python benchmarks/latency.py
    python benchmarks/latency.py --sizes 1000 10000 --queries 20
"""

import argparse
import platform
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

import agentmemry.memory
from agentmemry import Memory
from agentmemry.embeddings import to_bytes

DIM = 384  # the size all-MiniLM-L6-v2 produces


def unit_vectors(rng, count):
    vectors = rng.standard_normal((count, DIM)).astype(np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def fill(mem, rng, count):
    """Insert rows in one transaction; adding 100k one by one takes minutes."""
    now = time.time()
    rows = [
        (f"id-{i}", mem.agent_id, f"Benchmark note number {i}", "{}", to_bytes(v), now - i, now - i)
        for i, v in enumerate(unit_vectors(rng, count))
    ]
    with mem._storage._conn as conn:
        conn.executemany(
            "INSERT INTO memories (id, agent_id, content, metadata, embedding, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            rows,
        )


def timed(action, repeats):
    """Return (median, 95th percentile) in milliseconds, after one warm-up."""
    action()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        action()
        samples.append((time.perf_counter() - start) * 1000)
    return statistics.median(samples), float(np.percentile(samples, 95))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--sizes", type=int, nargs="+", default=[1_000, 10_000, 100_000])
    parser.add_argument("--queries", type=int, default=20)
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    agentmemry.memory.embed = lambda text, model=None: unit_vectors(rng, 1)[0]

    print(f"Python {platform.python_version()}, numpy {np.__version__}, {platform.platform()}")
    print(f"{args.queries} runs each; median / p95 in milliseconds\n")
    print("| memories | add | search | search, diverse | file size |")
    print("|---|---|---|---|---|")
    for size in args.sizes:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bench.db"
            with Memory(db_path=str(path), threshold=-1.0) as mem:
                fill(mem, rng, size)
                cells = [
                    timed(action, args.queries)
                    for action in (
                        lambda: mem.add("one more note"),
                        lambda: mem.search("query"),
                        lambda: mem.search("query", diverse=True),
                    )
                ]
            megabytes = path.stat().st_size / 1e6
        timings = " | ".join(f"{m:.1f} / {p:.1f}" for m, p in cells)
        print(f"| {size:,} | {timings} | {megabytes:.0f} MB |", flush=True)


if __name__ == "__main__":
    main()
