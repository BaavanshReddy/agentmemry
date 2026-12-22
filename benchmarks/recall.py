"""
recall.py: does search find the right memory when it is buried in other notes?

Stores 40 hand-written facts among a growing number of filler notes, asks one
reworded question per fact, and counts how often the right fact comes back
first (hit@1) or in the top five (hit@5). Uses the real default model.

This is a small, self-made test. The filler is built from templates, so it is
easier to tell apart from the facts than a real person's notes would be. Read
the result as a sanity check, not as a comparison with other tools.

    python benchmarks/recall.py
    python benchmarks/recall.py --sizes 1000 --misses
"""

import argparse
import itertools
import platform
import random
import tempfile
import time
from pathlib import Path

from agentmemry import Memory
from agentmemry.embeddings import DEFAULT_MODEL, embed, to_bytes

FACTS = [
    ("Priya is allergic to peanuts", "what food should I avoid serving Priya?"),
    ("The production database is PostgreSQL 15 on RDS", "which db engine runs in prod?"),
    ("Standup moved to 9:45 every weekday", "what time is the daily sync?"),
    ("The user prefers short answers with bullet points", "how should replies be formatted?"),
    ("Mortgage payment goes out on the 3rd of each month", "when do we pay for the house?"),
    ("Our dog Biscuit sees Dr. Alvarez at the Elm Street clinic", "who is the vet?"),
    ("API keys are stored in AWS Secrets Manager, never in .env files", "where do credentials live?"),
    ("Grandma's birthday is June 14", "when should I call grandma to celebrate?"),
    ("The wifi password is written on the back of the router", "how do guests get online?"),
    ("Deploys are frozen from December 20 to January 3", "can we release over the holidays?"),
    ("Marcus leads the payments team", "who do I ask about billing code?"),
    ("The car is due for an oil change at 85,000 miles", "when does the vehicle need servicing?"),
    ("We chose Alembic for schema migrations", "how do we change database tables?"),
    ("Lena is learning the cello", "what instrument does Lena play?"),
    ("The rental in Lisbon has a 4 pm check-in", "when can we get into the apartment in Portugal?"),
    ("Error logs are shipped to Datadog", "where can I look at failures in production?"),
    ("The user is training for a half marathon in April", "what race is coming up?"),
    ("Invoices must include the purchase order number", "what is required when billing a client?"),
    ("The spare key is with the neighbour in flat 6", "I am locked out, who can help?"),
    ("Feature flags are managed in LaunchDarkly", "how do we turn a feature on for some users?"),
    ("Tomas does not eat meat or fish", "is a steakhouse a good choice for Tomas?"),
    ("The quarterly report is due on the last Friday of March", "deadline for the Q1 write-up?"),
    ("Tests must keep coverage above 80 percent", "how much of the code has to be tested?"),
    ("The garden tap has to be shut off before the first frost", "how do I stop outdoor pipes freezing?"),
    ("Aisha moved from Toronto to Berlin", "which city does Aisha live in now?"),
    ("The mobile app is written in Kotlin and Swift", "what languages are used on phones?"),
    ("The gym is closed on Sundays", "can I work out at the weekend?"),
    ("Legal has to approve any new vendor contract", "who signs off on suppliers?"),
    ("The baby naps from 1 to 3 in the afternoon", "when should visitors be quiet?"),
    ("Images are resized by a Lambda function on upload", "what happens to photos users send us?"),
    ("Noah's favourite book is The Hobbit", "what does Noah like to read?"),
    ("The office moves to the fifth floor in May", "where will we be working this summer?"),
    ("Rate limit is 100 requests per minute per user", "how often can a client call the API?"),
    ("The boiler makes a clanking noise when pressure drops", "why is the heating loud?"),
    ("Session tokens expire after 24 hours", "how long does a login last?"),
    ("Elena is presenting at the Vienna conference", "who is giving a talk in Austria?"),
    ("Recycling is collected every other Tuesday", "when do I put out the bottles and paper?"),
    ("The staging server is reset every night at 2 am", "why did my test data disappear?"),
    ("Dad's knee surgery went well and he is home", "how is my father doing after the operation?"),
    ("The team agreed to stop using Slack for incident calls", "where should outages be discussed?"),
]

PEOPLE = ["Sam", "Jo", "Mei", "Omar", "Ruth", "Ivan", "Chloe", "Dev", "Hana", "Luis"]
ACTIONS = [
    "talked about", "wrote notes on", "finished", "postponed", "asked about",
    "reviewed", "started", "forgot about", "shared a link on", "planned",
]
TOPICS = [
    "the new logo", "travel receipts", "the bike repair", "a podcast on history", "the budget sheet",
    "paint colours for the hall", "the team lunch", "a chess opening", "the search page redesign",
    "the museum visit", "the onboarding guide", "winter tyres", "the podcast microphone",
    "a pasta recipe", "the hiring plan", "the bus timetable", "a jigsaw puzzle", "the sales call",
    "the printer", "a film about space",
]
WHEN = [f"on {day}, week {week}" for week in range(1, 11) for day in ("Monday", "Wednesday", "Friday", "Saturday", "Sunday")]


def filler(count):
    """Return `count` different filler notes, the same ones on every run."""
    notes = [f"{p} {a} {t} {w}" for p, a, t, w in itertools.product(PEOPLE, ACTIONS, TOPICS, WHEN)]
    if count > len(notes):
        raise SystemExit(f"at most {len(notes) + len(FACTS)} memories are supported")
    return random.Random(0).sample(notes, count)


def store_many(mem, texts):
    """Embed in batches and insert in one transaction, for speed."""
    now = time.time()
    rows = [
        (f"id-{i}", mem.agent_id, text, "{}", to_bytes(vector), now, now)
        for i, (text, vector) in enumerate(zip(texts, embed(texts, mem.model)))
    ]
    with mem._storage._conn as conn:
        conn.executemany(
            "INSERT INTO memories (id, agent_id, content, metadata, embedding, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            rows,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--sizes", type=int, nargs="+", default=[1_000, 10_000, 100_000])
    parser.add_argument("--misses", action="store_true", help="print questions that missed the top five")
    args = parser.parse_args()

    print(f"Model {DEFAULT_MODEL}, Python {platform.python_version()}, {len(FACTS)} questions\n")
    print("| memories | hit@1 | hit@5 |")
    print("|---|---|---|")
    missed = {}
    for size in args.sizes:
        with tempfile.TemporaryDirectory() as folder:
            with Memory(db_path=str(Path(folder) / "bench.db")) as mem:
                store_many(mem, [fact for fact, _ in FACTS] + filler(size - len(FACTS)))
                first = top_five = 0
                missed[size] = []
                for fact, question in FACTS:
                    found = [r["content"] for r in mem.search(question, top_k=5)]
                    first += found[:1] == [fact]
                    top_five += fact in found
                    if fact not in found:
                        missed[size].append(question)
        print(f"| {size:,} | {first / len(FACTS):.0%} | {top_five / len(FACTS):.0%} |", flush=True)
    if args.misses:
        for size, questions in missed.items():
            print(f"\nMissed at {size:,}:", *(questions or ["nothing"]), sep="\n  ")


if __name__ == "__main__":
    main()
