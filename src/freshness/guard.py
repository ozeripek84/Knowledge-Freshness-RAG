"""How old is the index, and does it hold passages that should have been marked as replaced?"""

import datetime as dt
import random
import statistics
from dataclasses import replace

from .data import FOREVER, Passage
from .links import link


def unmarked(
    passages: list[Passage], document: dict[str, str], alike: float
) -> list[tuple[Passage, Passage]]:
    """Passages that count as valid although a later version of the same text is in the index."""
    guessed = {p.id: p for p in link(passages, document, alike)}
    by_start: dict[tuple[str, str], Passage] = {(p.chain, p.start): p for p in guessed.values()}
    out = []
    for p in passages:
        g = guessed[p.id]
        if p.end == FOREVER and g.end != FOREVER:
            out.append((p, by_start[g.chain, g.end]))
    return out


def age(day: str, today: str) -> int:
    return (dt.date.fromisoformat(today) - dt.date.fromisoformat(day)).days


def report(
    passages: list[Passage], document: dict[str, str], alike: float, today: str, old: int
) -> tuple[str, bool]:
    valid = [p for p in passages if p.valid(today)]
    ages = sorted(age(p.start, today) for p in valid)
    late = unmarked(passages, document, alike)
    lines = [
        f"{len(passages)} passages in the index on {today}",
        f"{sum(p.end != FOREVER and p.end <= today for p in passages):6} are replaced or no longer in force",
        f"{len(valid):6} are valid, half of them for more than {statistics.median(ages) / 365.25:.1f} years",
        f"{sum(a > old * 365.25 for a in ages):6} of these are older than {old} years, which is not wrong",
        f"{len(late):6} count as valid although the index holds a later version",
    ]
    lines += [f"       {p.id}  <-  {newer.id}  {p.title}" for p, newer in late[:20]]
    return "\n".join(lines), not late


def forget(passages: list[Passage], amount: int) -> list[Passage]:
    """Do on purpose what happens by accident: a new version arrives and nobody closes the old one."""
    replaced = [p.id for p in passages if p.end != FOREVER]
    chosen = set(random.Random(15).sample(replaced, amount))
    return [replace(p, end=FOREVER) if p.id in chosen else p for p in passages]
