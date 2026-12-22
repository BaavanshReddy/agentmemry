# Keeping an AI context file current

Coding agents read a file such as `AGENTS.md` or `CLAUDE.md` when they start.
The `agentmemry` command keeps one section of that file current, so the next
agent can pick up where the last one stopped.

Run it anywhere inside a git repo:

```bash
agentmemry note "We use Alembic for migrations, not raw SQL" --importance 0.9
agentmemry context
```

`context` writes your notes (most important first) and the ten newest commits
between two marker comments:

```markdown
<!-- agentmemry:start -->
## Project context
...
<!-- agentmemry:end -->
```

Everything outside the markers is left as it is. It updates `AGENTS.md` if there
is one, otherwise `CLAUDE.md`, and creates `AGENTS.md` if the repo has neither.

| Command | What it does |
|---|---|
| `agentmemry note TEXT` | Save a note |
| `agentmemry notes` | List notes with their ids |
| `agentmemry forget ID` | Delete a note; the start of the id is enough |
| `agentmemry context` | Update the file. `--file` picks another file, `--commits N` changes how many commits are listed. |
| `agentmemry context --check` | Change nothing; exit with status 1 if the file is out of date |

`--check` needs the notes, which are not in git, so it suits a local pre-commit
hook better than CI.

## Good to know

- Notes are stored in `.agentmemry/project.db` in the repo, and git ignores that
  folder. Once you run `context`, their text is in the context file, and
  **committing that file publishes them**. Do not put secrets in notes.
- Commit subjects can come from other people. They are flattened to one line and
  labelled as background, but an agent still reads them, so look at the diff
  before committing in a repo that takes outside contributions.
- To let an agent search the same notes over MCP, start the server with
  `agentmemry-mcp --db /path/to/repo/.agentmemry/project.db --agent-id project`.
  Memories an agent saves there reach the context file only if they are tagged
  `context`.
