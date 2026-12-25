"""The command line: `fresh ask`, `fresh guard`, and the measurement."""

import argparse
import sys

from . import data, intent


def ask(args: argparse.Namespace) -> int:
    from . import answer, conflict
    from .search import Encoder, Index

    today = args.today or data.TODAY["law"]
    index = Index("ask", data.passages("law"), Encoder(), today)
    day = args.day or intent.day(args.question, today)
    if args.arrangement == "recency":
        weight, half_life = tuned("law")
    else:
        weight, half_life = 0.0, 1
    found = index.search(args.arrangement, args.question, day, weight, half_life)
    print(f"The question is about {conflict.date(day or today)}{'' if day else ' (today)'}.\n")
    if found.gap:
        print(f"No version of the text that fits best was in force on that day: {found.gap.title}")
        print("Its versions: " + "; ".join(conflict.validity(p) for p in index.chains[found.gap.chain]))
        return 1
    if args.model:
        from .llm import connect

        reply = answer.read(connect(), args.question, found.passages, today)
        print(reply.text + "\n")
        if not reply.source:
            return 1
        sources = [reply.source]
    else:
        sources = found.passages[: args.show]
    for p in sources:
        print(f"{p.title}\n  {conflict.validity(p)}\n  {answer.excerpt(p.text, args.question, 400)}")
        for line in answer.history(args.question, p, index.chains[p.chain]):
            print(f"  {line}")
        print()
    return 0


def tuned(name: str) -> tuple[float, int]:
    import json

    from .measure import RESULTS

    chosen = json.loads((RESULTS / "search.json").read_text())["sets"][name]["recency"]
    return chosen["weight"], chosen["half_life_days"]


def guard(args: argparse.Namespace) -> int:
    from . import guard as watch
    from .measure import document

    passages = data.passages(args.set)
    if args.forget:  # to see what a failure looks like: some replaced passages lose their end date
        passages = watch.forget(passages, args.forget)
    text, fine = watch.report(
        passages, {p.id: document(p) for p in passages}, args.alike, data.TODAY[args.set], args.old
    )
    if args.list:
        print(watch.every(passages, data.TODAY[args.set]) + "\n")
    print(text)
    return 0 if fine else 1


def main() -> None:
    parser = argparse.ArgumentParser(prog="fresh", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    c = commands.add_parser("data", help="download the documents (the law takes about half an hour)")
    c.add_argument("--sets", nargs="+", default=["law", "hoh"], choices=["law", "hoh"])

    c = commands.add_parser("ask", help="ask the law a question")
    c.add_argument("question")
    c.add_argument("--day", help="YYYY-MM-DD, instead of reading it from the question")
    c.add_argument("--today", help="YYYY-MM-DD")
    c.add_argument("--arrangement", default="as_of_reranked", help="plain, newest, recency, as_of, …")
    c.add_argument("--show", type=int, default=1, help="number of passages")
    c.add_argument("--model", action="store_true", help="let a language model write the answer")

    c = commands.add_parser("guard", help="age of the index, and replaced passages that nobody marked")
    c.add_argument("--set", default="law", choices=["law", "hoh"])
    c.add_argument("--old", type=int, default=10, help="years")
    c.add_argument("--alike", type=float, default=0.7, help="least share of common words of two versions")
    c.add_argument("--forget", type=int, default=0, help="remove the end date of so many replaced passages")

    c.add_argument("--list", action="store_true", help="also show the age and the successor of every passage")

    c = commands.add_parser("measure", help="all arrangements on both sets, without a language model")
    c.add_argument("--sets", nargs="+", default=["law", "hoh"], choices=["law", "hoh"])

    c = commands.add_parser("read", help="answers of a language model: --what plain, dated or as_of")
    c.add_argument("--what", required=True, choices=["plain", "dated", "as_of"])
    c.add_argument("--runs", type=int, default=3)

    commands.add_parser("intent", help="the day of every question, read by a language model")
    commands.add_parser("report", help="write the tables and charts of the README")
    commands.add_parser("check", help="fail if the README and the results do not match")

    args = parser.parse_args()
    if args.command in ("ask", "guard"):
        sys.exit({"ask": ask, "guard": guard}[args.command](args))
    if args.command == "data":
        for name in args.sets:
            print(name, len(data.passages(name)), "passages")
    elif args.command == "measure":
        from .measure import main as measure

        measure(args.sets)
    elif args.command == "read":
        from .reading import answers

        answers(args.what, args.runs)
    elif args.command == "intent":
        from .reading import days

        days()
    else:
        from .report import check, write

        sys.exit(write() if args.command == "report" else check())
