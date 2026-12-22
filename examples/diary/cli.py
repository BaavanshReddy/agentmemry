"""
cli.py: command line for the diary. See README.md in this folder.
"""

import argparse
import getpass
import os
import sys
from pathlib import Path

from .journal import SHAREABLE, Diary, format_date
from .llm import DEFAULT_MODEL, LocalModel, ModelUnavailable

DEFAULT_FOLDER = Path.home() / ".agentmemry-diary"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="diary", description="A diary that stays on your computer.")
    parser.add_argument("--folder", default=str(DEFAULT_FOLDER), help="where the diary is kept")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model that runs on this computer")
    commands = parser.add_subparsers(dest="command", required=True)

    write = commands.add_parser("write", help="write an entry")
    write.add_argument("text", nargs="?", help="the entry; leave out to type it on its own lines")
    write.add_argument("--tag", action="append", default=[], help="can be repeated")
    kind = write.add_mutually_exclusive_group()
    kind.add_argument("--private", action="store_true", help="encrypt it in the vault")
    kind.add_argument("--shareable", action="store_true", help="include it in exports")
    write.add_argument("--reply", action="store_true", help="have the diary answer")

    ask = commands.add_parser("ask", help='ask a question, such as "what did I do last week?"')
    ask.add_argument("question")
    ask.add_argument("--vault", action="store_true", help="also search private entries")
    ask.add_argument("--no-model", action="store_true", help="only show the matching entries")

    show = commands.add_parser("list", help="show entries, newest first")
    show.add_argument("--vault", action="store_true", help="also show private entries")
    show.add_argument("--limit", type=int, default=20)

    for name, text in (("share", "mark an entry as shareable"), ("unshare", "undo share")):
        commands.add_parser(name, help=text).add_argument("id", help="start of the entry's id")

    export = commands.add_parser("export", help="save the shareable entries to a JSON file")
    export.add_argument("file")
    return parser


def open_vault(folder: Path):
    from .vault import Vault

    path = folder / "vault.db"
    if path.exists():
        return Vault(str(path), getpass.getpass("Vault passphrase: "))
    print("This creates your vault. If you forget the passphrase, nobody can recover the entries.")
    passphrase = getpass.getpass("New vault passphrase: ")
    if passphrase != getpass.getpass("Repeat it: "):
        raise ValueError("the passphrases do not match")
    return Vault(str(path), passphrase)


def show_entry(entry: dict):
    mark = "private" if entry.get("private") else "shareable" if SHAREABLE in entry["tags"] else ""
    tags = " ".join(f"#{t}" for t in entry["tags"] if t != SHAREABLE)
    print("  ".join(part for part in (entry["id"][:8], format_date(entry["created_at"]), mark, tags) if part))
    print(f"    {entry['content']}")


def run(args):
    folder = Path(args.folder)
    if not folder.exists():
        folder.mkdir(parents=True)
        os.chmod(folder, 0o700)

    private = getattr(args, "private", False)
    if private and args.text:
        raise ValueError(
            "leave the text out with --private; anything typed on the command line is saved in "
            "your shell history. Run it again without the text and you will be asked for it."
        )
    vault = open_vault(folder) if private or getattr(args, "vault", False) else None
    diary = Diary(folder, vault=vault, model=LocalModel(args.model))
    try:
        if args.command == "write":
            text = args.text
            if text is None:
                if sys.stdin.isatty():
                    print("Write your entry. Finish with Ctrl-D (Ctrl-Z then Enter on Windows).")
                text = sys.stdin.read()
            entry_id = diary.write(text, args.tag, private=private, shareable=args.shareable)
            print(f"Saved {entry_id[:8]}.")
            if args.reply:
                print(f"\n{diary.respond(text.strip())}")
        elif args.command == "ask":
            if args.no_model:
                diary.model = None
            try:
                answer, used = diary.ask(args.question)
            except ModelUnavailable as problem:
                print(f"({problem}. Showing matching entries instead.)\n")
                answer, used = None, diary.find(args.question)
            if answer:
                print(f"{answer}\n\nFrom these entries:")
            elif not used:
                print("Nothing in the diary matches that.")
            for entry in used:
                show_entry(entry)
        elif args.command == "list":
            for entry in diary.recent()[: args.limit]:
                show_entry(entry)
        elif args.command in ("share", "unshare"):
            entry = diary.set_shareable(args.id, args.command == "share")
            print(f"{entry['id'][:8]} is {'now' if args.command == 'share' else 'no longer'} shareable.")
        elif args.command == "export":
            print(f"Saved {diary.export_shareable(args.file)} shareable entries to {args.file}.")
    finally:
        diary.close()


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except FileExistsError as error:
        print(f"{error.filename} already exists; choose another name.", file=sys.stderr)
        return 1
    except (ValueError, ImportError, ModelUnavailable) as error:
        print(error, file=sys.stderr)
        return 1
    return 0
