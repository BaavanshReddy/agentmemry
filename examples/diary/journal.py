"""
journal.py: the diary itself, without any user interface.

Ordinary entries are AgentMemry memories in entries.db. Private entries go in
the encrypted vault in vault.db. An ordinary entry can be marked shareable;
nothing else is ever exported, and the vault has no export at all.
"""

import json
import os
from datetime import datetime
from pathlib import Path

from agentmemry import Memory

from .periods import find_period

SHAREABLE = "shareable"

SYSTEM_PROMPT = """You are the voice of a personal diary, talking to its writer.
Use only the diary entries you are given. Mention dates when they help.
If the entries do not answer the question, say so; never invent events.
Be warm, plain and brief. You are a diary, not a therapist: do not diagnose or
give medical advice. If the writer sounds at risk of being hurt, gently suggest
reaching a person they trust or local emergency services."""


def format_date(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp).strftime("%a %d %b %Y")


class Diary:
    """
    Args:
        folder: Where the diary lives. Created, readable only by you, if new.
        vault:  An unlocked Vault, or None to leave private entries out.
        model:  Anything with reply(system, prompt), or None to only search.
    """

    def __init__(self, folder: str, vault=None, model=None):
        self.folder = Path(folder)
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = self.folder / "entries.db"
        self.entries = Memory(agent_id="diary", db_path=str(path))
        os.chmod(path, 0o600)
        self.vault = vault
        self.model = model

    def write(self, text: str, tags=(), private=False, shareable=False, created_at=None) -> str:
        text = text.strip()
        if not text:
            raise ValueError("an entry needs some text")
        if private and shareable:
            raise ValueError("a private entry cannot be shareable")
        if private:
            if self.vault is None:
                raise ValueError("unlock the vault to write a private entry")
            return self.vault.add(text, tags=tags, created_at=created_at)
        tags = [*tags, SHAREABLE] if shareable else tags
        return self.entries.add(text, tags=tags, created_at=created_at)

    def recent(self, since=None, until=None) -> list[dict]:
        """Entries in a period, newest first. Includes private ones if unlocked."""
        found = self.entries.get_all(since=since, until=until)
        if self.vault is not None:
            found += self.vault.get_all(since, until)
        return sorted(found, key=lambda e: e["created_at"], reverse=True)

    def find(self, question: str, top_k: int = 8, now: datetime = None) -> list[dict]:
        """
        Entries that bear on a question, oldest first. A period such as "last
        month" limits the dates; inside it, weak matches count too, because the
        period already says what the question is about.
        """
        since, until = find_period(question, now)
        if since is not None:
            since, until = since.timestamp(), until.timestamp()
        options = {"since": since, "until": until, "top_k": top_k}
        if since is not None:
            options["threshold"] = -1.0
        found = self.entries.search(question, **options)
        if self.vault is not None:
            found += self.vault.search(question, **options)
        best = sorted(found, key=lambda e: e["score"], reverse=True)[:top_k]
        return sorted(best, key=lambda e: e["created_at"])

    def ask(self, question: str, now: datetime = None) -> tuple:
        """
        Return (answer, entries used). The answer is None without a model, or
        when no entry matches, so the model is never asked to fill a gap.
        """
        now = now or datetime.now()
        found = self.find(question, now=now)
        if self.model is None or not found:
            return None, found
        notes = "\n".join(f"[{format_date(e['created_at'])}] {e['content']}" for e in found)
        prompt = f"Today is {now:%a %d %b %Y}.\n\nDiary entries:\n{notes}\n\nThe writer asks: {question}"
        return self.model.reply(SYSTEM_PROMPT, prompt), found

    def respond(self, text: str) -> str:
        """Reply to something just written, using related older entries."""
        related = [e for e in self.find(text, top_k=5) if e["content"] != text]
        notes = "\n".join(f"[{format_date(e['created_at'])}] {e['content']}" for e in related)
        prompt = (
            f"Older entries that may be related:\n{notes or '(none)'}\n\n"
            f"The writer just wrote:\n{text}\n\nReply in two or three sentences."
        )
        return self.model.reply(SYSTEM_PROMPT, prompt)

    def _ordinary_entry(self, entry_id: str) -> dict:
        matches = [e for e in self.entries.get_all() if e["id"].startswith(entry_id)]
        if len(matches) != 1:
            problem = "no ordinary entry" if not matches else "more than one entry"
            raise ValueError(f"{problem} has an id starting with {entry_id!r}")
        return matches[0]

    def set_shareable(self, entry_id: str, shareable: bool) -> dict:
        """Mark or unmark an ordinary entry, found by the start of its id."""
        entry = self._ordinary_entry(entry_id)
        tags = [t for t in entry["tags"] if t != SHAREABLE]
        if shareable:
            tags.append(SHAREABLE)
        self.entries.update(entry["id"], entry["content"], entry["metadata"], tags=tags)
        return entry

    def export_shareable(self, path: str) -> int:
        """Write the shareable entries to a JSON file. Refuses to overwrite."""
        entries = [
            {
                "written": datetime.fromtimestamp(e["created_at"]).astimezone().isoformat(),
                "text": e["content"],
                "tags": [t for t in e["tags"] if t != SHAREABLE],
            }
            for e in reversed(self.entries.get_all(tags=SHAREABLE))
        ]
        with open(path, "x", encoding="utf-8") as file:
            json.dump(entries, file, indent=2, ensure_ascii=False)
        return len(entries)

    def close(self):
        self.entries.__exit__()
        if self.vault is not None:
            self.vault.close()
