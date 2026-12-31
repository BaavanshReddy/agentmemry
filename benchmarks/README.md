# Benchmarks

Measured on December 30, 2026 on a GitHub Actions `ubuntu-latest` runner with
Python 3.12 ([full log](https://github.com/BaavanshReddy/agentmemry/actions/runs/52866226692)).
Your numbers will differ. Run the two scripts below from a checkout to get them;
the "Benchmark" workflow runs both on GitHub.

## Speed

`python benchmarks/latency.py`. Median / 95th percentile in milliseconds over 20
runs. This leaves out the time the embedding model needs for the text or query.

| memories | add | search | search, diverse | file size |
|---|---|---|---|---|
| 1,000 | 1.0 / 1.1 | 2.7 / 2.9 | 2.9 / 2.9 | 2 MB |
| 10,000 | 1.0 / 1.1 | 65.3 / 71.3 | 65.3 / 72.0 | 21 MB |
| 100,000 | 0.9 / 1.1 | 678.6 / 697.8 | 692.8 / 715.8 | 209 MB |

Search compares the query with every memory, so time grows with the size of the
store. Up to about 10,000 memories that is quick. At 100,000 it takes most of a
second, and a tool with a vector index is a better fit.

## Finding the right memory

`python benchmarks/recall.py`. 40 hand-written facts are hidden among filler
notes, and each is looked up with a reworded question. The model is the default,
`all-MiniLM-L6-v2`.

| memories | right fact first | right fact in top 5 |
|---|---|---|
| 1,000 | 75% | 82% |
| 10,000 | 72% | 75% |
| 100,000 | 70% | 70% |

Misses are mostly questions that share no words with the fact and need a step of
reasoning: "how do guests get online?" does not find "The wifi password is
written on the back of the router". Run with `--misses` to list them.

This is a small test written by the project itself, with filler made from
templates. It shows roughly what to expect; it does not compare AgentMemry with
other tools.
