# MCP server

AgentMemry can run as a [Model Context Protocol](https://modelcontextprotocol.io)
server, so coding agents and chat apps that support MCP can save and look up
memories themselves.

```bash
pip install "agentmemry[mcp]"
```

Then add it to your client. Many clients use a JSON file in this shape; check
your client's own documentation for where it goes:

```json
{
  "mcpServers": {
    "agentmemry": {
      "command": "agentmemry-mcp",
      "args": ["--agent-id", "default"]
    }
  }
}
```

If the client cannot find the command, use its full path (`which agentmemry-mcp`
on macOS and Linux, `where agentmemry-mcp` on Windows).

The first `remember`, or the first `recall` with something to search, downloads
the embedding model (about 80 MB). If your client gives up before that finishes,
run this once and try again:

```bash
python -c "from agentmemry.embeddings import embed; embed('hello')"
```

The first use after each start also waits a few seconds for the model to load.
ONNX Runtime loads it in under a second: install `agentmemry[onnx]` as well and
add `"env": {"AGENTMEMRY_RUNTIME": "onnx"}` next to `"args"`. See
[onnx.md](onnx.md).

Memories go in `~/.agentmemry/memory.db`. Use `--db PATH` for another file. Two
clients pointed at the same file and `--agent-id` share their memories.
If the folder does not exist yet, it is created so that only your user account
can read it.

## Tools

| Tool | What it does |
|---|---|
| `remember` | Save one fact, with optional tags and importance |
| `recall` | Search by meaning, optionally by tag or the last N days |
| `list_recent` | List the newest memories |
| `update_memory` | Replace the text of a memory |
| `forget_memory` | Delete one memory by id |

There is no tool for deleting everything.

## Privacy

The server talks to its client over standard input and output and opens no
network port. The client is a different matter: if it uses a cloud model, any
memory it recalls is sent to that model. Keep things you would not send there
out of this store.
