"""Draw the chart and write the README tables from evals/results. `check` fails if they are out of date."""

import json
import re
import statistics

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


def controls_table(found: dict) -> str:
    rows = []
    for name, title in SETS.items():
        for a in ("newest", "recency", "as_of", "as_of_reranked"):
            cells = []
            for wanted in ("current", "dated"):
                for arrangement in ("plain", a, f"{a}, dates shuffled"):
                    codes = of_kind(found, name, arrangement, wanted)
                    cells.append(percent(first(codes, "R"), len(codes)))
            rows.append([title, NAMES[a], *cells])
    head = ["", ""]
    for wanted in ("today", "past day"):
        head += [f"{wanted}: plain", f"{wanted}: with it", f"{wanted}: dates shuffled"]
    return table(head, rows)


def deleted_table(found: dict) -> str:
    rows = []
    for name, title in SETS.items():
        for a, label in (
            ("as_of", "All versions kept, version valid on the day"),
            ("plain, old versions deleted", "Old versions deleted, plain search"),
            ("as_of, old versions deleted", "Old versions deleted, version valid on the day"),
        ):
            cells = [of_kind(found, name, a, k) for k in ("current", "dated")]
            rows.append([title, label, *(percent(first(c, "R"), len(c)) for c in cells)])
    return table(["Right version first", "", "Questions about today", "Questions about a past day"], rows)


def details_table(found: dict, extra: dict[str, str]) -> str:
    rows = []
    for name, title in SETS.items():
        for a, label in extra.items():
            cells = []
            for wanted in LABELS:
                codes = of_kind(found, name, a, wanted)
                cells.append(percent(first(codes, "R"), len(codes)) if codes else "")
            rows.append([title, label, *cells])
    return table(["Right version first", "", *(f"Questions {label}" for label in LABELS.values())], rows)


def cost_table(found: dict) -> str:
    rows = []
    for name, title in SETS.items():
        s = found["search"]["sets"][name]
        for a, label in NAMES.items():
            extra = s["ms"][a]["p50"] - s["ms"]["plain"]["p50"]
            rows.append(
                [title, label, f"{s['ms'][a]['p50']:.1f}", f"{s['ms'][a]['p95']:.1f}", f"{extra:+.1f}"]
            )
    return table(["", "", "p50 ms", "p95 ms", "p50 compared with plain"], rows)


def answers_table(found: dict) -> str:
    """Three runs of a small model: mean, and the lowest and the highest run."""
    kinds = {
        "current": "Right, today",
        "dated": "Right, past day",
        "unchanged": "Right, unchanged rules",
        "outdated": "Answer taken from an outdated version, today",
        "not_in_force": "Declined, rule not in force",
        "unanswerable": "Declined, other topic",
    }
    rows = []
    for what, label in READERS.items():
        row = [label]
        for k in kinds:
            shares = []
            for run in found[f"read-{what}"]["runs"]:
                codes = [
                    c for q, (c, _) in run.items() if kind(found, q) == ("current" if k == "outdated" else k)
                ]
                hits = sum(c[0] == "O" and c[1] == "0" if k == "outdated" else c[1] == "1" for c in codes)
                shares.append(100 * hits / len(codes))
            row.append(f"{statistics.mean(shares):.0f}% ({min(shares):.0f}-{max(shares):.0f})")
        rows.append(row)
    return table(["", *kinds.values()], rows)


def days_table(found: dict) -> str:
    rows = []
    for name, title in SETS.items():
        s = found["days"]["sets"][name]
        for wanted in LABELS:
            of = [row for row in s["rows"].values() if row[0] == wanted]
            if of:
                rules, model = (sum(row[i] for row in of) for i in (3, 4))
                rows.append([title, LABELS[wanted], f"{rules} of {len(of)}", f"{model} of {len(of)}"])
    return table(["Question leads to the right version", "", "Rules", "Language model"], rows)


BLOCKS = {}


def render(text: str, found: dict) -> str:
    for name, block in BLOCKS.items():
        pattern = rf"(<!-- {name} -->\n).*?(\n<!-- /{name} -->)"
        if len(re.findall(pattern, text, re.S)) != 1:
            raise ValueError(f"the README needs one block {name!r}")
        text = re.sub(pattern, lambda m, b=block: m[1] + b(found) + m[2], text, flags=re.S)
    return text


def write() -> int:
    found = load()
    README.write_text(render(README.read_text(encoding="utf-8"), found), encoding="utf-8")
    draw(found)
    return 0


def check() -> int:
    text = README.read_text(encoding="utf-8")
    if render(text, load()) != text:
        print("the README does not match evals/results: run `fresh report`")
        return 1
    print(f"{len(BLOCKS)} blocks of the README match evals/results")
    return 0
