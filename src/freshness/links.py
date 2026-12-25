"""Find out which passage replaced which, when nobody wrote it down.

Many document stores keep a title and a date, but no link from an old version to the new one. Here two
passages of one document are versions of each other if they share enough of their words.
"""

import re
from dataclasses import replace

from .data import FOREVER, Passage


def words(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"\w+", text.casefold()))


def alike(a: frozenset[str], b: frozenset[str]) -> float:
    """Share of common words, from 0 to 1 (Jaccard)."""
    return len(a & b) / len(a | b) if a | b else 0.0


def link(passages: list[Passage], document: dict[str, str], threshold: float) -> list[Passage]:
    """Rebuild chains and end dates from dates and texts. `document` maps a passage to its document."""
    groups: dict[str, list[Passage]] = {}
    for p in passages:
        groups.setdefault(document[p.id], []).append(p)
    out = {}
    for group in groups.values():
        bags = {p.id: words(p.text) for p in group}
        ordered = sorted(group, key=lambda p: (p.start, p.id))
        # The best pairs first; a passage has at most one successor and one predecessor.
        pairs = sorted(
            (
                (-score, new.start, old.id, new.id)
                for i, old in enumerate(ordered)
                for new in ordered[i + 1 :]
                if new.start > old.start and (score := alike(bags[old.id], bags[new.id])) >= threshold
            ),
        )
        follows, leads = {}, {}
        for _, _, old, new in pairs:
            if old not in follows and new not in leads:
                follows[old], leads[new] = new, old
        starts = {p.id: p.start for p in group}
        for p in ordered:
            root = p.id
            while root in leads:
                root = leads[root]
            end = starts[follows[p.id]] if p.id in follows else FOREVER
            out[p.id] = replace(p, chain=root, end=end)
    return [out[p.id] for p in passages]


def successors(passages: list[Passage]) -> set[tuple[str, str]]:
    """Pairs of a passage and the one that replaced it."""
    chains: dict[str, list[Passage]] = {}
    for p in passages:
        chains.setdefault(p.chain, []).append(p)
    return {
        (old.id, new.id)
        for chain in chains.values()
        for old, new in zip(
            sorted(chain, key=lambda p: p.start), sorted(chain, key=lambda p: p.start)[1:], strict=False
        )
    }
