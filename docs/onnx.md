# Running without PyTorch

By default AgentMemry runs its embedding model with sentence-transformers, which
needs PyTorch. The same model, `all-MiniLM-L6-v2`, also runs on ONNX Runtime.
That install is smaller and starts faster:

| | default | without PyTorch |
|---|---|---|
| Installed size | 5.8 GB | about 200 MB |
| Start Python and embed one text | 5.7 s | 0.45 s |

Measured in January 2027 with Python 3.12 on Linux. The size of the default
install is mostly PyTorch and the NVIDIA packages it brings there. The times are
from a GitHub Actions runner, with the model already downloaded.

This needs AgentMemry 0.2.0 or newer.

## Install

sentence-transformers is a required dependency, and pip cannot leave one out
through an extra. So install the small packages first, then AgentMemry on its
own:

```bash
pip install numpy onnxruntime "tokenizers<1" huggingface_hub
pip install --no-deps agentmemry
```

For the MCP server, add `"mcp>=2.0,<3"` to the first command. Use `--no-deps`
when you upgrade AgentMemry too. `pip check` will say that
sentence-transformers is missing; that is expected.

In a project managed by uv, add `agentmemry[onnx]` to your dependencies and this
to `pyproject.toml`:

```toml
[tool.uv]
exclude-dependencies = ["sentence-transformers"]
```

There is nothing to configure: if sentence-transformers is not installed,
AgentMemry uses ONNX Runtime.

## With sentence-transformers installed

Installing `agentmemry[onnx]` next to sentence-transformers changes nothing by
itself. To use ONNX Runtime, for example so that the `agentmemry` command and the
MCP server start faster, set a variable:

```bash
export AGENTMEMRY_RUNTIME=onnx
```

`AGENTMEMRY_RUNTIME=sentence-transformers` asks for the other one.

## Existing databases

They keep working, and you can switch back and forth. Both runtimes use the same
weights, and a test compares their vectors on every change: the distance
between the two stays below 0.00001, so a similarity score can move in its
last decimal at most.

The first use downloads the model in ONNX format (about 90 MB) from Hugging Face,
even if you already have the PyTorch version. After that it needs no network.

## Limits

- Only the default model, on the CPU. Other models need sentence-transformers.
- Embedding many texts at once can be slower than with PyTorch. Measure it if you
  import a large collection.

## Privacy

Recent versions of ONNX Runtime send usage events to Microsoft by default.
AgentMemry turns this off by setting `ORT_DISABLE_TELEMETRY=1` before it loads
ONNX Runtime. If your own program imports `onnxruntime` before the first
embedding, that is too late: set the variable yourself before you start it.
