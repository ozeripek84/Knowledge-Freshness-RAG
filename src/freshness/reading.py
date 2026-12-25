"""What a language model makes of the passages, and of the dates in a question.

Writes evals/results/read-<what>.json and evals/results/days.json. Each answer gets two characters: the
version that the model picked (R right, O older, N newer, X another text, - none), then 1 if the answer
states the right fact. For a question without an answer, "-1" is right.
"""

import json
import statistics
import time

from . import answer, data, intent
from .llm import LLMError, connect
from .measure import RESULTS, Judge, same_version
from .search import Encoder, Index

DAY_SYSTEM = """Which day is the question about? Give it as YYYY-MM-DD.
If the question names a month, a season, a year or a tax year, give a day in the middle of it. If it asks what
held before a day, give the day before. If it is about now, or names no time, give the day of today. The year
in the name of a law, and the year of an event in the past of a person, are not what the question is about."""
DAY_SCHEMA = {
    "type": "object",
    "properties": {"day": {"type": "string"}},
    "required": ["day"],
    "additionalProperties": False,
}
HOH_SAMPLE = 300


def answers(what: str, runs: int) -> None:
    """plain: hybrid search. dated: the same passages, and the prompt says when each was valid. as_of."""
    passages, today = data.passages("law"), data.TODAY["law"]
    qs = [q for q in data.questions("law") if q.part == "test"]
    judge, index = Judge(passages), Index("reading", passages, Encoder(), today)
    arrangement = "as_of" if what == "as_of" else "plain"
    found = {q.id: index.search(arrangement, q.text, intent.day(q.text, today), 0, 1) for q in qs}
    models = {seed: connect(seed) for seed in range(1, runs + 1)}
    out = {seed: {} for seed in models}
    clock = []
    for q in qs:
        shown = [] if found[q.id].gap else found[q.id].passages
        for seed, model in models.items():  # one prompt after the other: a server reads it only once
            started = time.perf_counter()
            try:
                reply = answer.read(model, q.text, shown, today, dates=what != "plain")
            except LLMError as error:
                reply = answer.Answer(f"({error})", None)
            if seed == 1:
                clock.append(time.perf_counter() - started)
            letter = judge.letter(reply.source, q) if reply.source else "-"
            if q.kind == "unanswerable":
                right = letter == "-"
            else:
                right = all(answer.states(reply.text, fact) for fact in q.facts)
            out[seed][q.id] = [f"{letter}{int(right)}", reply.text[:300]]
        print(
            what,
            len(clock),
            f"{clock[-1]:.0f} s",
            q.id,
            *(rows[q.id][0] for rows in out.values()),
            flush=True,
        )
    RESULTS.mkdir(parents=True, exist_ok=True)
    head = {"model": models[1].model, "median_s": round(statistics.median(clock), 1)}
    text = json.dumps(head | {"runs": list(out.values())}, ensure_ascii=False, indent=1)
    (RESULTS / f"read-{what}.json").write_text(text + "\n", encoding="utf-8")


def days() -> None:
    """The day of every law question and of a sample of the others: by rules, and by the model."""
    model = connect()
    out = {"model": model.model, "sets": {}}
    for name in ("law", "hoh"):
        passages, today = data.passages(name), data.TODAY[name]
        qs = [q for q in data.questions(name) if q.part == "test"]
        qs = qs[:HOH_SAMPLE] if name == "hoh" else [q for q in qs if q.chain]
        rows, clock = {}, []
        for q in qs:
            started = time.perf_counter()
            try:
                reply = model.complete(DAY_SYSTEM, f"Today is {today}.\nQuestion: {q.text}", DAY_SCHEMA)
                guess = str(reply.get("day", ""))[:10]
            except LLMError:
                guess = ""
            clock.append(time.perf_counter() - started)
            rule = intent.day(q.text, today) or today
            right = [same_version(q, d, passages) if len(d) == 10 else False for d in (rule, guess)]
            rows[q.id] = [q.kind, rule, guess, *map(int, right)]
            print(name, len(rows), f"{clock[-1]:.0f} s", q.id, *rows[q.id], flush=True)
        out["sets"][name] = {"median_s": round(statistics.median(clock), 1), "rows": rows}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "days.json").write_text(json.dumps(out, indent=1) + "\n")
