"""Draw the chart and write the README tables from evals/results. `check` fails if they are out of date."""

import json

from rag_evalkit.metrics import interval, sign_flip

from . import data
from .measure import RESULTS

README = data.ROOT / "README.md"
CHART = data.ROOT / "docs" / "recency.svg"
SETS = {"law": "UK payroll law", "hoh": "Wikipedia (HoH)"}
NAMES = {
    "plain": "Plain hybrid search",
    "newest": "Newest version only",
    "recency": "Bonus for recent passages",
    "as_of": "Version valid on the day",
    "as_of_reranked": "Version valid on the day, re-ranked",
}
READERS = {
    "plain": "Plain search",
    "dated": "Plain search, the prompt says when each version was valid",
    "as_of": "Version valid on the day, the prompt says when it was valid",
}
KINDS = {
    "current": "about today",
    "dated": "about a past day",
    "unchanged": "never changed",
    "unanswerable": "no answer",
}


def load() -> dict:
    files = [
        "search",
        *(f"rows-{name}" for name in SETS),
        *(f"read-{what}" for what in READERS),
        "days",
    ]
    out = {name: json.loads((RESULTS / f"{name}.json").read_text()) for name in files}
    lines = (data.ROOT / "evals" / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    out["kinds"] = {q["id"]: q["kind"] for q in map(json.loads, lines)}
    return out


def kind(found: dict, question: str) -> str:
    """The questions about Wikipedia need no list: the id of a question about the past ends with -old."""
    return found["kinds"].get(question) or ("dated" if question.endswith("-old") else "current")


def of_kind(found: dict, name: str, arrangement: str, wanted: str) -> dict[str, str]:
    rows = found[f"rows-{name}"][arrangement]
    return {q: code for q, code in rows.items() if kind(found, q) == wanted}


def first(codes: dict[str, str], letters: str) -> int:
    return sum(code[0] in letters for code in codes.values())


def percent(part: int, whole: int) -> str:
    return f"{100 * part / whole:.0f}%"


def ranged(part: int, whole: int) -> str:
    low, high = interval(part, whole)
    return f"{100 * part / whole:.0f}% ({100 * low:.0f}-{100 * high:.0f})"


def result_table(found: dict, name: str, arrangements: list[str]) -> str:
    """One line per arrangement: which version comes first, and is the right one shown at all?"""
    kinds = [k for k in KINDS if of_kind(found, name, "plain", k)]
    head = ["", "Outdated version first, question about today"]
    head += [f"Right version first, {KINDS[k]}" for k in kinds if k != "unanswerable"]
    head += ["Right version among the 5 shown"]
    head += ["Declined, no answer exists"] if "unanswerable" in kinds else []
    rows = []
    for a in arrangements:
        codes = {k: of_kind(found, name, a, k) for k in kinds}
        row = [NAMES.get(a, a), ranged(first(codes["current"], "O"), len(codes["current"]))]
        row += [ranged(first(codes[k], "R"), len(codes[k])) for k in kinds if k != "unanswerable"]
        answerable = [c for k in kinds if k != "unanswerable" for c in codes[k].values()]
        row.append(percent(sum(c[1] != "0" for c in answerable), len(answerable)))
        if "unanswerable" in kinds:
            none = codes["unanswerable"].values()
            row.append(percent(sum(c.endswith("!") for c in none), len(none)))
        rows.append(row)
    counts = [len(of_kind(found, name, "plain", k)) for k in kinds if k != "unanswerable"]
    size = ["Questions", str(counts[0]), *map(str, counts), str(sum(counts))]
    if "unanswerable" in kinds:
        size.append(str(len(of_kind(found, name, "plain", "unanswerable"))))
    return table(head, [size, *rows])


def gain(found: dict, name: str, a: str, b: str, wanted: str) -> tuple[int, int, float]:
    """Questions of one kind that a gets right and b does not, the other way round, and the p-value."""
    x, y = of_kind(found, name, a, wanted), of_kind(found, name, b, wanted)
    flips = [(x[q][0] == "R") - (y[q][0] == "R") for q in x]
    return flips.count(1), flips.count(-1), sign_flip(flips)


def table(head: list[str], rows: list[list[str]]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)
