"""Search every question with every arrangement and note what came first. No language model is involved.

Writes evals/results/search.json (settings, controls, times), the runs of the law set for the dashboard
(evals/runs/*.json, in the format of rag-evalkit), and evals/results/rows-<set>.json with one short code per
question: R right version first, O older version first, N newer version first, X another text first;
then the place of the right version among the passages shown (0 if it is missing); then ! if the system
says that the rule was not in force on that day.
"""

import json
import os
import platform
import random
import statistics
import time
from collections.abc import Callable
from dataclasses import replace

from . import data, intent, links, with_langchain
from .conflict import change
from .data import Passage, Question
from .search import ARRANGEMENTS, SHOWN, Encoder, Found, Index

RESULTS = data.ROOT / "evals" / "results"
RUNS = data.ROOT / "evals" / "runs"
KINDS = ("current", "dated", "unchanged", "not_in_force", "unanswerable")
WEIGHTS = (0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6)  # the best RRF score is 1
HALF_LIVES = {"law": (90, 365, 1095, 3650), "hoh": (15, 30, 90, 365)}
BUILDS = 5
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

    def code(self, found: Found, q: Question) -> str:
        letters = [self.letter(p, q) for p in found.passages]
        place = letters.index("R") + 1 if "R" in letters else 0
        return f"{letters[0] if letters else 'X'}{place}{'!' if found.gap or not letters else ''}"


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
            shares.append(statistics.mean(judge.code(found[q.id], q)[0] == "R" for q in of_kind))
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
                        statistics.mean(judge.code(found[q.id], q)[0] == "R" for q in qs if q.kind == kind),
                        4,
                    )
                    for kind in KINDS[:3]
                    if any(q.kind == kind for q in qs)
                },
            }
    best = max(grid, key=lambda k: grid[k]["all"])
    weight, half_life = best.split("/")
    return (float(weight), int(half_life)), grid


def threshold(index: Index, tune: list[Question], test: list[Question]) -> dict | None:
    """Could a system tell from a low similarity that there is no answer? Chosen on the tuning questions."""

    def scores(qs: list[Question], answered: bool) -> list[float]:
        return [index.nearest(q.text).score for q in qs if (q.kind != "unanswerable") is answered]

    has, lacks = scores(tune, True), scores(tune, False)
    if not lacks:
        return None

    def quality(least: float) -> float:
        return statistics.mean(s >= least for s in has) + statistics.mean(s < least for s in lacks)

    least = max(sorted({*has, *lacks}), key=quality)
    has, lacks = scores(test, True), scores(test, False)
    return {
        "least": round(least, 4),
        "declined without an answer": [sum(s < least for s in lacks), len(lacks)],
        "declined with an answer": [sum(s < least for s in has), len(has)],
    }


def rebuilt(
    name: str, passages: list[Passage], encoder: Encoder, qs: list[Question], day: Day, setting
) -> dict:
    """The same search over the same passages, stored in another order each time.

    Two versions often have equal BM25 scores. Then the inner order of the database decides which one counts
    as the better one. Returns how many questions got the right version first, one number per build."""
    judge, draw, hits = Judge(passages), random.Random(15), {}
    for _ in range(BUILDS):
        index = Index(name, draw.sample(passages, len(passages)), encoder, data.TODAY[name])
        for arrangement in ARRANGEMENTS[:4]:
            found = codes(index, arrangement, qs, day, setting, judge)
            for kind in KINDS[:3]:
                if of_kind := [q for q in qs if q.kind == kind]:
                    right = sum(found[q.id][0] == "R" for q in of_kind)
                    hits.setdefault(arrangement, {}).setdefault(kind, []).append(right)
    return hits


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
    clock = []
    for q in qs:
        started = time.perf_counter()
        encoder.question(q.text)
        clock.append(1000 * (time.perf_counter() - started))
    encoding = round(statistics.median(clock), 1)

    index = Index(name, passages, encoder, today)
    setting, grid = tune_recency(index, tune, judge, day)
    rows, ms = {}, {}
    for arrangement in ARRANGEMENTS:
        for q in test[:5]:
            index.search(arrangement, q.text, day(q), *setting)
        found, clock = {}, []
        for q in test:
            started = time.perf_counter()
            found[q.id] = index.search(arrangement, q.text, day(q), *setting)
            clock.append(1000 * (time.perf_counter() - started))
        rows[arrangement] = {q.id: judge.code(found[q.id], q) for q in test}
        if name == "law":
            write_run(arrangement, test, found, rows[arrangement], clock, setting)
        ms[arrangement] = {"p50": round(statistics.median(clock), 1), "p95": round(quantile(clock, 0.95), 1)}
        print(name, arrangement, ms[arrangement], flush=True)

    # Which part of the loss of as_of comes from misread questions?
    rows["as_of, true day"] = codes(index, "as_of", test, told, setting, judge)
    same_with_langchain = langchain(index, test, day, setting)
    # Does the re-ranker prefer old texts when nothing filters them?
    rows["plain, reranked"] = reranked(index, test, judge)

    control = Index(name, shuffled_dates(passages), encoder, today)
    for arrangement in ("newest", "recency", "as_of", "as_of_reranked"):
        rows[arrangement + ", dates shuffled"] = codes(control, arrangement, test, day, setting, judge)

    # Why not simply delete what was replaced?
    slim = Index(name, [p for p in passages if p.end == data.FOREVER], encoder, today)
    rows["plain, old versions deleted"] = codes(slim, "plain", test, day, setting, judge)
    rows["as_of, old versions deleted"] = codes(slim, "as_of", test, day, setting, judge)

    alike, link_grid = tune_links(passages, tune)
    linked = links.link(passages, {p.id: document(p) for p in passages}, alike)
    guessed = Index(name, linked, encoder, today)
    for arrangement in ("newest", "as_of"):
        rows[arrangement + ", links found"] = codes(guessed, arrangement, test, day, setting, judge)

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
        "similarity_threshold": threshold(index, tune, test),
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
        "embedding_ms": encoding,
        "index_mb": {"all versions": index.megabytes, "newest only": slim.megabytes},
        "langchain": same_with_langchain,
        "change_notes": change_notes(passages, test),
        "rebuilt": rebuilt(name, passages, encoder, test, day, setting),
    }
    return facts, rows


def langchain(index: Index, qs: list[Question], day: Day, setting: tuple[float, int]) -> dict:
    """How often does the LangChain version show the same passages in the same order as the plain code?"""
    built, same = with_langchain.store(index), {}
    for arrangement in ("plain", "newest", "as_of"):
        same[arrangement] = 0
        for q in qs:
            own = [p.id for p in index.search(arrangement, q.text, day(q), *setting).passages]
            same[arrangement] += own == with_langchain.search(
                built, arrangement, q.text, day(q) or index.today
            )
    return same | {"of": len(qs)}


def change_notes(passages: list[Passage], qs: list[Question]) -> dict:
    """Is a change between the right version and the one before or after it noticed? And only real changes?"""
    chains: dict[str, list[Passage]] = {}
    for p in sorted(passages, key=lambda p: p.start):
        chains.setdefault(p.chain, []).append(p)
    count = {"noticed": 0, "missed": 0, "false alarm": 0, "rightly silent": 0}
    for q in qs:
        versions = chains.get(q.chain, [])
        for i, p in enumerate(versions):
            if not p.valid(q.day):
                continue
            for other in versions[max(0, i - 1) : i] + versions[i + 1 : i + 2]:
                changed = not all(f.casefold() in other.text.casefold() for f in q.facts)
                noted = change(q.text, p, other) is not None
                count[
                    ("noticed" if noted else "missed")
                    if changed
                    else ("false alarm" if noted else "rightly silent")
                ] += 1
    return count


def write_run(
    arrangement: str,
    qs: list[Question],
    found: dict[str, Found],
    code: dict[str, str],
    clock: list[float],
    setting: tuple[float, int],
) -> None:
    """The same result for the dashboard and the release gate of rag-evalkit."""
    settings = {"arrangement": arrangement, "passages": SHOWN}
    if arrangement == "recency":
        settings |= {"weight": setting[0], "half_life_days": setting[1]}
    rows = [  # without the questions on other topics: the search alone cannot refuse them
        {
            "id": q.id,
            "slice": q.kind,
            "answerable": bool(q.chain),
            "answered": not code[q.id].endswith("!"),
            **({"correct": code[q.id].startswith("R") and not code[q.id].endswith("!")} if q.chain else {}),
            **({"evidence": [code[q.id][1] != "0"]} if q.chain else {}),
            "retrieved": [p.id for p in found[q.id].passages],
            "ms": round(ms, 1),
        }
        for q, ms in zip(qs, clock, strict=True)
        if q.kind != "unanswerable"
    ]
    run = {
        "project": "knowledge-freshness",
        "name": arrangement,
        "date": time.strftime("%Y-%m-%d"),
        "set": "uk-payroll-law",
        "baseline": arrangement == "plain",
        "settings": settings,
        "rows": rows,
    }
    head = json.dumps({k: v for k, v in run.items() if k != "rows"}, indent=1)
    lines = ",\n".join("  " + json.dumps(row) for row in rows)
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / f"{arrangement}.json").write_text(f'{head[:-2]},\n "rows": [\n{lines}\n ]\n}}\n')


def same_version(q: Question, day: str, passages: list[Passage]) -> bool:
    """A reading of the date is good enough if it leads to the same version."""
    chain = [p for p in passages if p.chain == q.chain] if q.chain else []
    return bool(chain) and [p.valid(day) for p in chain] == [p.valid(q.day) for p in chain]


def codes(index: Index, arrangement: str, qs: list[Question], day: Day, setting: tuple, judge: Judge) -> dict:
    found = run(index, arrangement, qs, day, setting)
    return {q.id: judge.code(found[q.id], q) for q in qs}


def reranked(index: Index, qs: list[Question], judge: Judge) -> dict:
    out = {}
    for q in qs:
        ids = index.rerank(q.text, index.hybrid(q.text))[:SHOWN]
        out[q.id] = judge.code(Found([index.all[i] for i in ids]), q)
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
