"""
cli.py: the `agentmemry` command. Keeps project notes and the AI context file.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .context import (
    NOTE_TAG,
    ContextError,
    find_repo,
    pick_file,
    recent_commits,
    render,
    update_file,
)
from .memory import Memory

AGENT_ID = "project"


def notes_path(repo: Path) -> Path:
    """Where a repo's notes live. The folder tells git to ignore it."""
    folder = repo / ".agentmemry"
    folder.mkdir(exist_ok=True)
    ignore = folder / ".gitignore"
    if not ignore.exists():
        ignore.write_text("*\n", encoding="utf-8")
    return folder / "project.db"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentmemry", description="Keep project notes and an AI context file for this git repo."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    note = commands.add_parser("note", help="save a note about this project")
    note.add_argument("text")
    note.add_argument("--importance", type=float, default=0.5, help="0.0 to 1.0; higher is listed first")

    commands.add_parser("notes", help="list the notes")
    commands.add_parser("forget", help="delete a note").add_argument("id", help="start of the note's id")

    context = commands.add_parser("context", help="update AGENTS.md or CLAUDE.md")
    context.add_argument("--file", help="another file inside the repo to update instead")
    context.add_argument("--commits", type=int, default=10, help="how many recent commits to list")
    context.add_argument("--check", action="store_true", help="change nothing; exit with 1 if out of date")
    return parser


def run(args) -> int:
    repo = find_repo(Path.cwd()).resolve()
    with Memory(agent_id=AGENT_ID, db_path=str(notes_path(repo))) as memory:
        if args.command == "note":
            if not args.text.strip():
                raise ValueError("the note is empty")
            note_id = memory.add(args.text.strip(), tags=NOTE_TAG, source="cli", importance=args.importance)
            print(f"Saved {note_id[:8]}. Run `agentmemry context` to update the context file.")
            return 0

        notes = memory.get_all(tags=NOTE_TAG)
        if args.command == "notes":
            for note in notes:
                print(f"{note['id'][:8]}  {note['importance']:.1f}  {note['content']}")
            return 0
        if args.command == "forget":
            if not args.id.strip():
                raise ValueError("the id is empty")  # it would match every note
            matches = [n for n in notes if n["id"].startswith(args.id)]
            if len(matches) != 1:
                raise ValueError(f"{len(matches)} notes have an id starting with {args.id!r}; need exactly one")
            memory.delete(matches[0]["id"])
            print(f"Deleted: {matches[0]['content']}")
            return 0

    # Follow links first: the real file is what gets written and committed.
    path = (Path(args.file) if args.file else pick_file(repo)).resolve()
    if not path.is_relative_to(repo):
        raise ContextError(f"{path} is outside this repo")
    changed = update_file(path, render(notes, recent_commits(repo, args.commits, path)), check=args.check)
    name = path.relative_to(repo)
    if args.check:
        print(f"{name} is {'out of date' if changed else 'up to date'}.")
        return int(changed)
    print(f"Updated {name}." if changed else f"{name} was already up to date.")
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except (ContextError, ValueError, ImportError, OSError) as error:
        print(f"agentmemry: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
