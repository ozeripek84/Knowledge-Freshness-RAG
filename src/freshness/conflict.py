"""Show the reader that a rule changed, instead of hiding it.

Two versions of one text are in conflict for a question if the clause that answers it is not the same in both.
"""

import datetime as dt
import re
from dataclasses import dataclass

from .data import FOREVER, Passage

STOP = frozenset(
    "a an and any are as at be been by can did do does for from had has have how i if in is it its long many "
    "may me much must my need now of on or shall state than that the their them there they this to was we "
    "were what when where which who will with you your currently today".split()
)


@dataclass(frozen=True)
class Change:
    earlier: Passage
    later: Passage
    before: str  # the clause in the earlier version
    after: str


def words(text: str) -> set[str]:
    return {w.rstrip("s") for w in re.findall(r"[a-z]+", text.casefold())} - STOP


def clauses(text: str) -> list[str]:
    parts = re.split(r"(?<=[;.])\s+(?=\S)|\s(?=\d{1,2}[A-Z]?\) |[a-z]{1,2}\) )", text)
    return [p.strip() for p in parts if len(p.strip()) > 3]


def best(question: set[str], parts: list[str]) -> str:
    """The clause that shares most words with the question; of two equals the shorter one."""
    return max(parts, key=lambda p: (len(question & words(p)), -len(p)), default="")


def plain(clause: str) -> str:
    return re.sub(r"[^\w£%.]+", " ", clause.casefold()).strip(" .")


def change(question: str, one: Passage, other: Passage) -> Change | None:
    earlier, later = sorted((one, other), key=lambda p: p.start)
    after = best(words(question), clauses(later.text))
    # The same clause in the other version: the one with most words in common.
    before = max(clauses(earlier.text), key=lambda c: likeness(c, after), default="")
    return Change(earlier, later, before, after) if plain(before) != plain(after) else None


def likeness(a: str, b: str) -> float:
    x, y = set(re.findall(r"\w+", a.casefold())), set(re.findall(r"\w+", b.casefold()))
    return len(x & y) / len(x | y) if x | y else 0.0


def changes(question: str, passages: list[Passage]) -> list[Change]:
    """All conflicts between versions of one text among the passages."""
    found = []
    for i, one in enumerate(passages):
        for other in passages[i + 1 :]:
            if one.chain == other.chain and (c := change(question, one, other)):
                found.append(c)
    return found


def date(day: str) -> str:
    d = dt.date.fromisoformat(day)
    return f"{d.day} {d:%B %Y}"


def validity(p: Passage) -> str:
    return f"valid from {date(p.start)}" + ("" if p.end == FOREVER else f" until {date(p.end)}")
