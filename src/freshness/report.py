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
LABELS = {"current": "about today", "dated": "about a past day", "unchanged": "about unchanged rules"}
INK, QUIET, GRID, GRAY = "#191919", "#666666", "#e4e4e4", "#a3a3a3"
COLOURS = {"current": "#257de0", "dated": "#f47230", "unchanged": "#00b894"}
STYLE = {
    "font.family": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 11,
    "text.color": INK,
    "axes.labelcolor": QUIET,
    "axes.edgecolor": GRID,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": QUIET,
    "ytick.color": QUIET,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "svg.hashsalt": "knowledge-freshness",
    "svg.fonttype": "none",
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
    kinds = [k for k in LABELS if of_kind(found, name, "plain", k)]
    late = of_kind(found, name, "plain", "not_in_force")
    head = ["", "Outdated version first, questions about today"]
    head += [f"Right version first, questions {LABELS[k]}" for k in kinds]
    head += ["Right version among the 5 shown, all questions"]
    head += ["Says that the rule was not in force"] if late else []
    rows = []
    for a in arrangements:
        codes = {k: of_kind(found, name, a, k) for k in kinds}
        row = [NAMES.get(a, a), ranged(first(codes["current"], "O"), len(codes["current"]))]
        row += [ranged(first(codes[k], "R"), len(codes[k])) for k in kinds]
        every = [code for k in kinds for code in codes[k].values()]
        row.append(percent(sum(code[1] != "0" for code in every), len(every)))
        if late:
            said = of_kind(found, name, a, "not_in_force").values()
            row.append(f"{sum(code.endswith('!') for code in said)} of {len(said)}")
        rows.append(row)
    counts = [len(of_kind(found, name, "plain", k)) for k in kinds]
    size = ["Questions", str(counts[0]), *map(str, counts), str(sum(counts))] + (
        [str(len(late))] if late else []
    )
    return table(head, [*rows, size])


def gain(found: dict, name: str, a: str, b: str, wanted: str) -> tuple[int, int, float]:
    """Questions of one kind that a gets right and b does not, the other way round, and the p-value."""
    x, y = of_kind(found, name, a, wanted), of_kind(found, name, b, wanted)
    flips = [(x[q][0] == "R") - (y[q][0] == "R") for q in x]
    return flips.count(1), flips.count(-1), sign_flip(flips)


def table(head: list[str], rows: list[list[str]]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def draw(found: dict) -> None:
    import matplotlib

    matplotlib.use("svg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(STYLE)
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for axis, (name, title) in zip(axes, SETS.items(), strict=True):
        chosen = found["search"]["sets"][name]["recency"]
        grid = {
            float(key.split("/")[0]): cell
            for key, cell in chosen["grid"].items()
            if key.endswith(f"/{chosen['half_life_days']}")
        }
        for wanted, colour in COLOURS.items():
            if wanted in grid[0.0]:
                shares = [100 * cell[wanted] for cell in grid.values()]
                axis.plot(range(len(grid)), shares, color=colour, linewidth=2, marker="o", markersize=8)
        axis.axvline(list(grid).index(chosen["weight"]), color=GRAY, linewidth=1, linestyle=(0, (4, 3)))
        axis.set_xticks(range(len(grid)), [f"{w:g}" for w in grid])
        axis.set_title(f"{title}, half-life {chosen['half_life_days']} days", loc="left", fontsize=12)
        axis.set_xlabel("Weight of the bonus (dashed: chosen)")
        axis.set_ylim(-3, 103)
    axes[0].set_ylabel("Right version first (%)")
    handles = [
        plt.Line2D([], [], color=c, marker="o", linewidth=2, label=f"Questions {LABELS[k]}")
        for k, c in COLOURS.items()
    ]
    figure.legend(handles=handles, loc="upper center", ncols=3, frameon=False, bbox_to_anchor=(0.5, 1.08))
    figure.tight_layout(w_pad=2)
    CHART.parent.mkdir(exist_ok=True)
    figure.savefig(CHART, bbox_inches="tight", facecolor="white", metadata={"Date": None})
    plt.close(figure)
