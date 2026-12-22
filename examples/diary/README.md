# Diary

A command-line diary that remembers what you wrote and can answer questions
about it, such as "what was I worried about last month?". Entries, search and
answers all stay on your computer.

It is an example of what AgentMemry is for, and it is for journaling and
personal memory. It is not therapy or medical advice.

## Set up

From the root of this repository:

```bash
pip install -e ".[diary]"
python examples/diary write "Planted tomatoes with Dad" --tag garden
python examples/diary ask "what did I do in the garden this week?"
```

The first run downloads the embedding model (about 80 MB) from Hugging Face.
Later runs may still check there for updates, without sending any of your text.
Set `HF_HUB_OFFLINE=1` to stop that too.

For written answers, install [Ollama](https://ollama.com) and a model:

```bash
ollama pull llama3.2
```

Without Ollama, `ask` shows the matching entries instead. Pick another model
with `--model NAME`, placed before the command.

## Commands

| Command | What it does |
|---|---|
| `write "text"` | Save an entry. Add `--tag NAME`, `--shareable`, or `--reply` to have the diary answer. |
| `write --private` | Save an encrypted entry. You type the text after the prompt. |
| `ask "question"` | Answer from your entries. `--vault` includes private ones, `--no-model` only lists matches. |
| `list` | Show recent entries. `--vault` includes private ones. |
| `share ID`, `unshare ID` | Mark or unmark an ordinary entry. The first characters of its id are enough. |
| `export FILE` | Save the shareable entries as JSON. |

Questions can name a period: today, yesterday, this or last week, month or year,
the last N days, or a month ("in March", "in March 2025", "since March").

## Three kinds of entry

| Kind | On disk | Can be exported |
|---|---|---|
| Ordinary | Plain SQLite file, readable only by your user account | No, until you mark it |
| Shareable | Same as ordinary | Yes, with `export` |
| Private | Encrypted | No |

There is no sync. `export` writes a file, and what you do with it is up to you.

## How private entries are protected

- Text, date, tags and embedding are encrypted together with
  [Fernet](https://cryptography.io/en/latest/fernet/) (AES-128 with an integrity
  check). The key comes from your passphrase through scrypt.
- The passphrase is never stored. **If you forget it, the entries cannot be
  recovered.**
- Someone who has the file can still see how many entries there are, their order
  and their rough length.
- It protects the file, not a computer that someone else controls. While the
  vault is unlocked, entries are in memory, and `--vault` sends them to your
  local Ollama.
- This example has not had an independent security review.

The diary refuses to use a model on another computer, and refuses Ollama's cloud
models, because those would send your entries away.

## Limits

- The default embedding model reads only about the first 200 words of an entry.
  Longer entries are saved in full, but search may miss what comes after that.
- `ask` gives the model at most eight entries, so it cannot summarise a whole
  year.
- Everything is typed; there is no voice input yet.
