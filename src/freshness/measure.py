"""Search every question with every arrangement and note what came first. No language model is involved.

Writes evals/results/search.json (settings, controls, times) and evals/results/rows-<set>.json with one short
code per question: R right version first, O older version first, N newer version first, X another text first;
then the place of the right version among the passages shown (0 if it is missing); then ! if the system
declines to answer.
"""

import json
import os
import platform
import random
import statistics
import time
from collections.abc import Callable
from dataclasses import replace

from . import data, intent, links
from .data import Passage, Question
from .search import ARRANGEMENTS, SHOWN, Encoder, Found, Index

RESULTS = data.ROOT / "evals" / "results"
KINDS = ("current", "dated", "unchanged", "unanswerable")
WEIGHTS = (0.02, 0.05, 0.1, 0.2, 0.4, 0.8)
HALF_LIVES = {"law": (90, 365, 1095, 3650), "hoh": (15, 30, 90, 365)}
ALIKE = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)

Day = Callable[[Question], str | None]


class Judge:
    """Knows which passages are right for which question."""

    def __init__(self, passages: list[Passage]) -> None:
        self.true = {p.id: p for p in passages}

    def letter(self, passage: Passage, q: Question) -> str:
        p = self.true[passage.id]  # the index may hold changed dates, the truth does not
        if not q.chain or p.chain != q.chain:
            return "X"
        same_fact = q.id.startswith("law") and all(f in p.text for f in q.facts)
        if p.valid(q.day) or same_fact:
            return "R"
        return "O" if p.start <= q.day else "N"

    def code(self, found: Found, q: Question, least: float) -> str:
        letters = [self.letter(p, q) for p in found.passages]
        place = letters.index("R") + 1 if "R" in letters else 0
        declined = found.similarity < least or found.gap is not None or not letters
        return f"{letters[0] if letters else 'X'}{place}{'!' if declined else ''}"


def by_rules(name: str) -> Day:
    return lambda q: intent.day(q.text, data.TODAY[name])


def told(q: Question) -> str:
    """The true day: what as_of could do if it never misread a question."""
    return q.day


def run(
    index: Index, arrangement: str, qs: list[Question], day: Day, setting: tuple[float, int]
) -> dict[str, Found]:
    return {q.id: index.search(arrangement, q.text, day(q), *setting) for q in qs}


def right_first(found: dict[str, Found], qs: list[Question], judge: Judge) -> float:
    """Mean over the kinds of question, so that a frequent kind does not decide alone."""
    shares = []
    for kind in KINDS[:3]:
        of_kind = [q for q in qs if q.kind == kind]
        if of_kind:
            shares.append(statistics.mean(judge.code(found[q.id], q, 0)[0] == "R" for q in of_kind))
    return statistics.mean(shares)


def tune_recency(index: Index, qs: list[Question], judge: Judge, day: Day) -> tuple[tuple[float, int], dict]:
    grid = {}
    for weight in WEIGHTS:
        for half_life in HALF_LIVES[index.name]:
            found = run(index, "recency", qs, day, (weight, half_life))
            grid[f"{weight}/{half_life}"] = {
                "all": round(right_first(found, qs, judge), 4),
                **{
                    kind: round(
                        statistics.mean(
                            judge.code(found[q.id], q, 0)[0] == "R" for q in qs if q.kind == kind
                        ),
                        4,
                    )
                    for kind in KINDS[:3]
                    if any(q.kind == kind for q in qs)
                },
            }
    best = max(grid, key=lambda k: grid[k]["all"])
    weight, half_life = best.split("/")
    return (float(weight), int(half_life)), grid


def tune_least(found: dict[str, Found], qs: list[Question]) -> float:
    """The similarity below which the system declines: best mean of both kinds of right decision."""
    has = [found[q.id].similarity for q in qs if q.kind != "unanswerable"]
    lacks = [found[q.id].similarity for q in qs if q.kind == "unanswerable"]
    if not lacks:
        return 0.0

    def quality(least: float) -> float:
        return statistics.mean(s >= least for s in has) + statistics.mean(s < least for s in lacks)

    return round(max(sorted({*has, *lacks}), key=quality), 4)


def shuffled_dates(passages: list[Passage]) -> list[Passage]:
    """The negative control: inside every chain the texts trade their dates."""
    draw = random.Random(15)
    chains: dict[str, list[Passage]] = {}
    for p in passages:
        chains.setdefault(p.chain, []).append(p)
    new = {}
    for chain in chains.values():
        dates = [(p.start, p.end) for p in chain]
        draw.shuffle(dates)
        for p, (start, end) in zip(chain, dates, strict=True):
            new[p.id] = replace(p, start=start, end=end)
    return [new[p.id] for p in passages]


def document(passage: Passage) -> str:
    """What a store without version links still knows: the document that a passage comes from."""
    return (
        passage.title
        if "@" not in passage.chain and passage.chain.isdigit()
        else passage.chain.rsplit("/", 2)[0]
    )


def tune_links(passages: list[Passage], qs: list[Question]) -> tuple[float, dict]:
    """Choose the least likeness on the chains of the tuning questions only."""
    chains = {q.chain for q in qs if q.chain}
    documents = {p.id: document(p) for p in passages}
    wanted = {pair for pair in links.successors(passages)}
    of_tuning = {p.id for p in passages if p.chain in chains}
    grid = {}
    for least in ALIKE:
        got = links.successors(links.link(passages, documents, least))
        grid[str(least)] = share(
            {p for p in wanted if p[0] in of_tuning}, {p for p in got if p[0] in of_tuning}
        )
    best = max(grid, key=lambda k: grid[k]["f1"])
    return float(best), grid


def share(wanted: set, got: set) -> dict:
    hits = len(wanted & got)
    precision, recall = hits / len(got) if got else 0.0, hits / len(wanted) if wanted else 0.0
    f1 = 2 * precision * recall / (precision + recall) if hits else 0.0
    return {"found": len(got), "true": len(wanted), "right": hits, "f1": round(f1, 4)}


def one_set(name: str, encoder: Encoder) -> tuple[dict, dict]:
    passages, qs = data.passages(name), data.questions(name)
    judge, day, today = Judge(passages), by_rules(name), data.TODAY[name]
    tune, test = ([q for q in qs if q.part == part] for part in ("tune", "test"))
    for q in qs:
        encoder.question(q.text)

    index = Index(name, passages, encoder, today)
    setting, grid = tune_recency(index, tune, judge, day)
    least = tune_least(run(index, "plain", tune, day, setting), tune)
    rows, ms = {}, {}
    for arrangement in ARRANGEMENTS:
        for q in test[:5]:
            index.search(arrangement, q.text, day(q), *setting)
        found, clock = {}, []
        for q in test:
            started = time.perf_counter()
            found[q.id] = index.search(arrangement, q.text, day(q), *setting)
            clock.append(1000 * (time.perf_counter() - started))
        rows[arrangement] = {q.id: judge.code(found[q.id], q, least) for q in test}
        if name == "law":
            rows[arrangement + ":shown"] = {q.id: [p.id for p in found[q.id].passages] for q in test}
        ms[arrangement] = {"p50": round(statistics.median(clock), 1), "p95": round(quantile(clock, 0.95), 1)}
        print(name, arrangement, ms[arrangement], flush=True)

    # Which part of the loss of as_of comes from misread questions?
    rows["as_of, true day"] = codes(index, "as_of", test, told, setting, judge, least)
    # Does the re-ranker prefer old texts when nothing filters them?
    rows["plain, reranked"] = reranked(index, test, judge, least)

    control = Index(name, shuffled_dates(passages), encoder, today)
    for arrangement in ("newest", "recency", "as_of", "as_of_reranked"):
        rows[arrangement + ", dates shuffled"] = codes(control, arrangement, test, day, setting, judge, least)

    alike, link_grid = tune_links(passages, tune)
    linked = links.link(passages, {p.id: document(p) for p in passages}, alike)
    guessed = Index(name, linked, encoder, today)
    for arrangement in ("newest", "as_of"):
        rows[arrangement + ", links found"] = codes(guessed, arrangement, test, day, setting, judge, least)

    chains = [len([p for p in c if p]) for c in index.chains.values()]
    facts = {
        "passages": len(passages),
        "texts": len(chains),
        "texts_with_versions": sum(n > 1 for n in chains),
        "replaced": sum(p.end != data.FOREVER for p in passages),
        "questions": {
            f"{part}/{kind}": sum(q.part == part and q.kind == kind for q in qs)
            for part in ("tune", "test")
            for kind in KINDS
        },
        "recency": {"weight": setting[0], "half_life_days": setting[1], "grid": grid},
        "least_similarity": least,
        "links": {
            "alike": alike,
            "grid": link_grid,
            "all": share(links.successors(passages), links.successors(linked)),
        },
        "intent": {
            part: {
                kind: [
                    sum(
                        (day(q) or today) == q.day or same_version(q, day(q) or today, passages)
                        for q in group
                    ),
                    len(group),
                ]
                for kind in KINDS
                if (group := [q for q in qs if q.part == part and q.kind == kind])
            }
            for part in ("tune", "test")
        },
        "ms": ms,
    }
    return facts, rows


def same_version(q: Question, day: str, passages: list[Passage]) -> bool:
    """A reading of the date is good enough if it leads to the same version."""
    chain = [p for p in passages if p.chain == q.chain] if q.chain else []
    return bool(chain) and [p.valid(day) for p in chain] == [p.valid(q.day) for p in chain]


def codes(
    index: Index, arrangement: str, qs: list[Question], day: Day, setting: tuple, judge: Judge, least: float
) -> dict:
    found = run(index, arrangement, qs, day, setting)
    return {q.id: judge.code(found[q.id], q, least) for q in qs}


def reranked(index: Index, qs: list[Question], judge: Judge, least: float) -> dict:
    out = {}
    for q in qs:
        ids = index.rerank(q.text, index.hybrid(q.text))[:SHOWN]
        best = index.nearest(q.text)
        out[q.id] = judge.code(Found([index.all[i] for i in ids], best.score), q, least)
    return out


def quantile(values: list[float], share: float) -> float:
    return sorted(values)[min(len(values) - 1, int(share * len(values)))]


def main(names: list[str]) -> None:
    encoder = Encoder()
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = {
        "machine": f"{platform.system()} {platform.machine()}, {os.cpu_count()} cores",
        "qdrant": "server" if os.environ.get("QDRANT_URL") else "in memory",
        "sets": {},
    }
    for name in names:
        out["sets"][name], rows = one_set(name, encoder)
        lines = ",\n".join(f" {json.dumps(k)}: {json.dumps(v)}" for k, v in rows.items())
        (RESULTS / f"rows-{name}.json").write_text(f"{{\n{lines}\n}}\n")
    (RESULTS / "search.json").write_text(json.dumps(out, indent=1) + "\n")
