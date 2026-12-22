# Benchmarks

Measured on December 22, 2026 on a GitHub Actions `ubuntu-latest` runner with
Python 3.12 ([full log](https://github.com/BaavanshReddy/agentmemry/actions/runs/51144257193)).
Your numbers will differ.

## Speed

`python benchmarks/latency.py`. Median / 95th percentile in milliseconds over 20
runs. This leaves out the time the embedding model needs for the text or query.

| memories | add | search | search, diverse | file size |
|---|---|---|---|---|
| 1,000 | 0.9 / 1.4 | 2.6 / 2.9 | 2.8 / 2.8 | 2 MB |
| 10,000 | 0.9 / 1.6 | 64.9 / 82.6 | 65.9 / 67.3 | 21 MB |
| 100,000 | 1.0 / 1.4 | 687.0 / 693.0 | 699.5 / 741.1 | 209 MB |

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
