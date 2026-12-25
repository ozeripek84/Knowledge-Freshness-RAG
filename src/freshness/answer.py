"""From passages to an answer that says from when it is valid and what changed.

A language model picks the passage and writes the sentence. The dates, the source and the note about a change
come from the index: the model cannot get them wrong, except by picking the wrong passage.
"""

import re
from dataclasses import dataclass

from .conflict import change, clauses, date, validity, words
from .data import Passage

SYSTEM = """You answer a question from numbered passages and from nothing else.
First give the number of the passage that answers the question, or 0 if no passage answers it. Then give the
answer in one short sentence, with the exact amount or period from that passage. If the number is 0, say that
the documents do not answer the question."""
DATES = """
The passages can be versions of one rule from different years. Each one says from when until when it was
valid. Use the version that was valid on the day that the question is about."""
SCHEMA = {
    "type": "object",
    "properties": {"passage": {"type": "integer"}, "answer": {"type": "string"}},
    "required": ["passage", "answer"],
    "additionalProperties": False,
}
LENGTH = 1200  # characters of one passage in the prompt


@dataclass(frozen=True)
class Answer:
    text: str
    source: Passage | None


def excerpt(text: str, question: str, length: int = LENGTH) -> str:
    """The clauses of a long text around the one that fits the question best, in their order."""
    if len(text) <= length:
        return text
    parts, wanted = clauses(text), words(question)
    middle = max(range(len(parts)), key=lambda i: (len(wanted & words(parts[i])), -len(parts[i])))
    first = last = middle
    size = len(parts[middle])
    while True:
        before = len(parts[first - 1]) + 1 if first else length
        after = len(parts[last + 1]) + 1 if last + 1 < len(parts) else length
        if size + min(before, after) > length:
            break
        if before <= after:
            first, size = first - 1, size + before
        else:
            last, size = last + 1, size + after
    shown = " ".join(parts[first : last + 1])[:length]
    return ("… " if first else "") + shown + (" …" if last + 1 < len(parts) else "")


def prompt(question: str, passages: list[Passage], today: str, dates: bool) -> tuple[str, str]:
    blocks = []
    for i, p in enumerate(passages, 1):
        when = f" ({validity(p)})" if dates else ""
        blocks.append(f"[{i}] {p.title}{when}\n{excerpt(p.text, question)}")
    user = f"Today is {date(today)}.\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"
    return SYSTEM + (DATES if dates else ""), user


def read(model, question: str, passages: list[Passage], today: str, dates: bool = True) -> Answer:
    if not passages:
        return Answer("The documents do not answer this question.", None)
    reply = model.complete(*prompt(question, passages, today, dates), SCHEMA)
    number = reply.get("passage")
    known = isinstance(number, int) and 1 <= number <= len(passages)
    return Answer(str(reply.get("answer", "")).strip(), passages[number - 1] if known else None)


def history(question: str, passage: Passage, versions: list[Passage]) -> list[str]:
    """What the rule said just before and just after, if that part of it changed."""
    ordered = sorted(versions, key=lambda p: p.start)
    place = [p.id for p in ordered].index(passage.id)
    lines = []
    for earlier in reversed(ordered[:place]):
        if c := change(question, earlier, passage):
            lines.append(f"Changed on {date(earlier.end)}. Before: {short(c.before)}")
            break
    for later in ordered[place + 1 :]:
        if c := change(question, passage, later):
            lines.append(f"Changed again on {date(later.start)}. Since then: {short(c.after)}")
            break
    return lines


def short(clause: str, length: int = 240) -> str:
    return clause if len(clause) <= length else clause[:length].rsplit(" ", 1)[0] + " …"


def numbers(text: str) -> set[str]:
    """Amounts and periods in a text, written in one way: £1,000.00 is 1000, "three months" is 3 months."""
    units = r"(per cent|percent|%|years?|months?|weeks?|days?|hours?|p\b)"
    text = re.sub(r"(\d+(?:\.\d+)?) million", lambda m: f"{float(m[1]) * 1e6:.0f}", text.casefold())
    for word, digit in COUNT.items():
        text = re.sub(rf"\b{word}\b", digit, text)
    found = set()
    for amount, unit in re.findall(rf"(\d[\d,]*(?:\.\d+)?)\s*{units}?", text):
        value = amount.replace(",", "").rstrip(".")
        value = value.rstrip("0").rstrip(".") if "." in value else value
        unit = {"per cent": "%", "percent": "%"}.get(unit, unit.rstrip("s"))
        found |= {value, f"{value} {unit}".strip()}
    return found


COUNT = {
    word: str(i)
    for i, word in enumerate(
        "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
        "seventeen eighteen nineteen twenty".split(),
        1,
    )
}


def right(answer: str, facts: tuple[str, ...], said: str = "") -> bool:
    if said:
        return bool(re.search(said, answer, re.I | re.S))
    return all(states(answer, fact) for fact in facts)


def states(answer: str, fact: str) -> bool:
    """Does the answer contain the fact? Numbers count in any spelling, other facts word by word."""
    if wanted := numbers(fact):
        full = {n for n in wanted if " " in n} or wanted
        return full <= numbers(answer)
    return re.sub(r"\W+", " ", fact.casefold()).strip() in re.sub(r"\W+", " ", answer.casefold())
