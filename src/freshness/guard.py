"""How old is the index, and does it hold passages that should have been marked as replaced?"""

import datetime as dt
import random
import statistics
from dataclasses import replace

from .data import FOREVER, Passage
from .links import link

Pair = tuple[Passage, Passage]


def overlooked(passages: list[Passage]) -> list[Pair]:
    """Passages that count as valid although a later version of the same text is in the index."""
    latest: dict[str, Passage] = {}
    for p in sorted(passages, key=lambda p: p.start):
        latest[p.chain] = p
    return [(p, latest[p.chain]) for p in passages if p.end == FOREVER and latest[p.chain].start > p.start]


def suspected(passages: list[Passage], document: dict[str, str], alike: float) -> list[Pair]:
    """Valid passages with a later and very similar text in the same document: perhaps an unlinked version."""
    guessed = {p.id: p for p in link(passages, document, alike)}
    real = {p.id: p for p in passages}
    by_start = {(p.chain, p.start): real[p.id] for p in guessed.values()}
    pairs = [(p, by_start.get((guessed[p.id].chain, guessed[p.id].end))) for p in passages]
    return [(p, later) for p, later in pairs if later and p.end == FOREVER and later.chain != p.chain]


def age(day: str, today: str) -> int:
    return (dt.date.fromisoformat(today) - dt.date.fromisoformat(day)).days


def report(
    passages: list[Passage], document: dict[str, str], alike: float, today: str, old: int
) -> tuple[str, bool]:
    valid = [p for p in passages if p.valid(today)]
    ages = sorted(age(p.start, today) for p in valid)
    late, similar = overlooked(passages), suspected(passages, document, alike)
    lines = [
        f"{len(passages)} passages in the index on {today}",
        f"{sum(p.end != FOREVER and p.end <= today for p in passages):6} are replaced or no longer in force",
        f"{len(valid):6} are valid, half of them for more than {statistics.median(ages) / 365.25:.1f} years",
        f"{sum(a > old * 365.25 for a in ages):6} of these are older than {old} years, which is not wrong",
        f"{len(late):6} count as valid although the index holds a later version",
        *listed(late),
        f"{len(similar):6} have a later, very similar text in the same document: a new version?",
        *listed(similar),
    ]
    return "\n".join(lines), not late


def every(passages: list[Passage], today: str) -> str:
    """One line per passage: age in years, id, and the version that replaced it."""
    following = {(p.chain, p.start): p.id for p in passages}
    lines = []
    for p in sorted(passages, key=lambda p: p.start):
        state = "valid" if p.valid(today) else following.get((p.chain, p.end)) or "no longer in force"
        lines.append(f"{age(p.start, today) / 365.25:5.1f}  {p.id}  {state}")
    return "\n".join(lines)


def listed(pairs: list[Pair]) -> list[str]:
    return [f"       {p.id}  ->  {later.id}  {p.title}" for p, later in pairs[:20]]


def forget(passages: list[Passage], amount: int) -> list[Passage]:
    """Do on purpose what happens by accident: a new version arrives and nobody closes the old one."""
    replaced = [p.id for p in passages if p.end != FOREVER]
    chosen = set(random.Random(15).sample(replaced, amount))
    return [replace(p, end=FOREVER) if p.id in chosen else p for p in passages]
