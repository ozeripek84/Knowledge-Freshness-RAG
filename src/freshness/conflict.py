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
    parts = re.split(r"(?<=[;.])\s+(?=\S)|\s(?=\d{1,2}[A-Z]{0,2}\) |[a-z]{1,2}\) )", text)
    return [p.strip() for p in parts if len(p.strip()) > 3]


def with_context(parts: list[str]) -> dict[str, set[str]]:
    """The words of each clause. An item of a list, "a) £8.00", also gets those that introduce the list."""
    out, intro = {}, set()
    for part in parts:
        if re.match(r"[a-z]{1,2}\) ", part):
            out[part] = words(part) | intro
        else:
            out[part] = intro = words(part)
    return out


def plain(clause: str) -> str:
    return re.sub(r"[^\w£%.]+", " ", clause.casefold()).strip(" .")


def change(question: str, one: Passage, other: Passage) -> Change | None:
    """The changed clause that fits the question best, if it fits at least half as well as the best clause."""
    earlier, later = sorted((one, other), key=lambda p: p.start)
    wanted = words(question)
    old, new = with_context(clauses(earlier.text)), with_context(clauses(later.text))
    fit = {clause: len(wanted & found) for clause, found in [*old.items(), *new.items()]}
    same = {plain(c) for c in old} & {plain(c) for c in new}
    changed = [c for c in [*new, *old] if plain(c) not in same]
    chosen = max(changed, key=fit.get, default=None)
    if chosen is None or not fit[chosen] or fit[chosen] < max(fit.values()) / 2:
        return None
    if chosen in new:
        return Change(earlier, later, closest(chosen, old), chosen)
    return Change(earlier, later, chosen, closest(chosen, new))


def closest(clause: str, others: dict[str, set[str]]) -> str:
    return max(others, key=lambda c: likeness(c, clause), default="")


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
