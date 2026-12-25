"""Draw the chart and write the README tables from evals/results. `check` fails if they are out of date."""

import json
import re
import statistics
from functools import partial

from rag_evalkit.metrics import interval, sign_flip

from . import data
from .measure import RESULTS

README = data.ROOT / "README.md"
CHART = data.ROOT / "docs" / "recency.svg"
RUNS = "https://github.com/ozeripek84/Knowledge-Freshness-RAG/actions/runs"
RUN = f"{RUNS}/51708659797"  # the search
READ, READ_DATED = f"{RUNS}/51707270331", f"{RUNS}/51696690321"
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
    low, high = (100 * limit for limit in interval(part, whole))
    return f"{100 * part / whole:.0f}% ({low:.0f}-{high:.{int(high < 0.5)}f})"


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
    size = ["Questions", *(f"{n:,}" for n in (counts[0], *counts, sum(counts)))] + (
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
        size = found["search"]["sets"][name]["questions"]["tune/current"]
        axis.set_title(
            f"{title}: {size} questions per line, half-life {chosen['half_life_days']} days",
            loc="left",
            fontsize=12,
        )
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
        ms = found["search"]["sets"][name]["ms"]
        for a, label in NAMES.items():
            extra = f"{ms[a]['p50'] - ms['plain']['p50']:+.1f}" if a != "plain" else ""
            rows.append([title, label, f"{ms[a]['p50']:.1f}", f"{ms[a]['p95']:.1f}", extra])
    sets = found["search"]["sets"]
    claim(found["search"]["machine"] == "Linux x86_64, 4 cores", found["search"]["qdrant"] == "server")
    size = "; ".join(
        f"{SETS[name]}, {s['passages']:,} passages: {s['index_mb']['all versions']:.1f} MB with all versions, "
        f"{s['index_mb']['newest only']:.1f} MB with only the newest"
        for name, s in sets.items()
    )
    return "\n\n".join(
        [
            f"Time of one search on a [GitHub Actions machine]({RUN}) with 4 cores and a Qdrant server next to it. "
            f"Turning the question into a vector comes on top, {sets['law']['embedding_ms']:.0f} to "
            f"{sets['hoh']['embedding_ms']:.0f} ms for every arrangement.",
            table(["", "", "p50 ms", "p95 ms", "p50 compared with plain"], rows),
            f"Vectors and texts take little space. {size}.",
        ]
    )


def answers_table(found: dict) -> str:
    """Three runs of a small model: mean, and the lowest and the highest run."""
    columns = {  # which questions, and which of their codes count
        "Right, today": ("current", lambda c: c[1] == "1"),
        "Outdated answer, today": ("current", lambda c: c == "O0"),
        "Right, past day": ("dated", lambda c: c[1] == "1"),
        "Right, unchanged rules": ("unchanged", lambda c: c[1] == "1"),
        "Right source, so right dates, all three": (None, lambda c: c[0] == "R"),
        "Declined, rule not in force": ("not_in_force", lambda c: c[1] == "1"),
        "Declined, other topic": ("unanswerable", lambda c: c[1] == "1"),
    }
    rows = []
    for what, label in READERS.items():
        row = [label]
        for wanted, counts in columns.values():
            shares = []
            for run in found[f"read-{what}"]["runs"]:
                kinds = [wanted] if wanted else list(LABELS)
                codes = [code for q, (code, _) in run.items() if kind(found, q) in kinds]
                shares.append(100 * sum(map(counts, codes)) / len(codes))
            row.append(f"{statistics.mean(shares):.0f}% ({min(shares):.0f}-{max(shares):.0f})")
        rows.append(row)
    first_run = found["read-plain"]["runs"][0]
    seconds = [found[f"read-{what}"]["median_s"] for what in READERS]
    head = (
        f"All {len(first_run)} test questions about the law, three runs of `{found['read-plain']['model']}`, a small "
        f"local model without a graphics card ({min(seconds):.0f} to {max(seconds):.0f} seconds per answer). Mean of "
        f"the runs, in brackets the lowest and the highest. Code decides what is right: the answer must contain the "
        f"amount or the words that only the right version has. (GitHub Actions: [first and third row]({READ}), "
        f"[second row]({READ_DATED}), in a run whose other model jobs could not start Ollama.)"
    )
    tests = {
        pair: {k: reads_better(found, *pair, k) for k in LABELS}
        for pair in (("as_of", "plain"), ("as_of", "dated"), ("dated", "plain"))
    }
    claim(
        *(tests[pair][k][0] > 0 and tests[pair][k][1] < 0.05 for pair in tests for k in ("current", "dated")),
        *(tests[pair]["unchanged"][1] > 0.05 for pair in tests),
    )
    worst = max(tests["dated", "plain"][k][1] for k in ("current", "dated"))
    rest = max(tests["as_of", "dated"][k][1] for k in ("current", "dated"))
    tail = (
        f"**Telling the model the dates helps, but not enough.** With the dates in the prompt it gives more right answers "
        f"about today and about a past day ({probability(worst)} or lower, paired test over the questions). Searching "
        f"for the right version is better again ({probability(rest)} or lower): the right version is not always "
        f"among the five passages, and when it is, the model does not always pick it. On unchanged rules none of the three is "
        f"clearly better."
    )
    return "\n\n".join([head, table(["", *columns], rows), tail])


def days_table(found: dict) -> str:
    rows, past, wrong, today = [], [], 0, 0
    for name, title in SETS.items():
        s = found["days"]["sets"][name]
        for wanted in LABELS:
            of = [row for row in s["rows"].values() if row[0] == wanted]
            if of:
                rules, model = (sum(row[i] for row in of) for i in (3, 4))
                rows.append([title, LABELS[wanted], f"{rules} of {len(of)}", f"{model} of {len(of)}"])
            if wanted == "dated":
                past.append(sign_flip([row[3] - row[4] for row in of]))
                missed = [row for row in of if not row[4]]
                wrong += len(missed)
                today += sum(row[2] == data.TODAY[name] for row in missed)
    claim(max(past) < 0.05, today > wrong / 2)
    seconds = max(s["median_s"] for s in found["days"]["sets"].values())
    return "\n\n".join(
        [
            table(["The day leads to the right version", "", "Rules", "Language model"], rows),
            f"The rules win for past days ({probability(max(past))} or lower) and take no time, the model takes "
            f"{seconds:.0f} seconds. In {today} of its {wrong} mistakes about a past day the model simply answered with "
            f"today, although the question named a time. This is not a fair race, though: the rules and the "
            f"questions were written by the same author, and the Wikipedia questions follow three patterns.",
        ]
    )


def share(found: dict, name: str, arrangement: str, wanted: str, letters: str = "R") -> str:
    codes = of_kind(found, name, arrangement, wanted)
    return percent(first(codes, letters), len(codes))


def shown(found: dict, name: str, arrangement: str, wanted: str) -> str:
    codes = of_kind(found, name, arrangement, wanted)
    return percent(sum(code[1] != "0" for code in codes.values()), len(codes))


def claim(*facts: bool) -> None:
    """The sentences below are written for these results. If new results contradict one, stop."""
    if not all(facts):
        raise ValueError(f"sentence {[i for i, f in enumerate(facts) if not f]} of a block is no longer true")


def better(found: dict, name: str, a: str, b: str, wanted: str) -> bool:
    won, lost, p = gain(found, name, a, b, wanted)
    return won > lost and p < 0.05


def worse(found: dict, name: str, a: str, b: str, wanted: str) -> bool:
    return better(found, name, b, a, wanted)


def probability(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.1 else f"p = {p:.2f}"


def reads_better(found: dict, a: str, b: str, wanted: str) -> tuple[int, float]:
    """Two ways to read, question by question. The three runs of a question count as one."""
    total = {}
    for sign, what in ((1, a), (-1, b)):
        for run in found[f"read-{what}"]["runs"]:
            for q, (code, _) in run.items():
                if kind(found, q) == wanted:
                    total[q] = total.get(q, 0) + sign * int(code[1])
    return sum(total.values()), sign_flip(list(total.values()))


def findings(found: dict) -> str:
    law, wiki = partial(share, found, "law"), partial(share, found, "hoh")
    bonus = {k: gain(found, "law", "recency", "plain", k) for k in LABELS}
    after = gain(found, "law", "as_of_reranked", "as_of", "unchanged")
    claim(
        *(better(found, name, "recency", "plain", "current") for name in SETS),
        worse(found, "hoh", "recency", "plain", "dated"),
        all(lost > won for won, lost, _ in (bonus["dated"], bonus["unchanged"])),
        not any(worse(found, "law", a, "plain", "unchanged") for a in NAMES),
        after[2] < 0.05,
        after[1] == 0,
        gain(found, "hoh", "as_of_reranked", "as_of", "current")[2] > 0.05,
    )
    return "\n".join(
        [
            "- **To a search engine, two versions of a text are the same text.** Without dates, which one comes first "
            "is close to a coin toss, and a law with many old versions loses more often.",
            f"- **Only the filter on the day answers both kinds of question.** Against plain search it gains for today "
            f"(law: {probability(gain(found, 'law', 'as_of', 'plain', 'current')[2])}, paired test) and for a past day "
            f"({probability(gain(found, 'law', 'as_of', 'plain', 'dated')[2])}). Wikipedia shows the same.",
            f"- **A bonus for recent passages helps today and hurts the past.** On Wikipedia the right version for today "
            f"goes from {wiki('plain', 'current')} to {wiki('recency', 'current')}, for a past day from "
            f"{wiki('plain', 'dated')} to {wiki('recency', 'dated')} (both p < 0.001). On the law it gains for today "
            f"({law('plain', 'current')} to {law('recency', 'current')}, {probability(bonus['current'][2])}). A past day "
            f"({law('plain', 'dated')} to {law('recency', 'dated')}) and unchanged rules ({law('plain', 'unchanged')} to "
            f"{law('recency', 'unchanged')}) lose there too, but these are few questions, and plain search itself moves "
            f"by some of them when the index is built again (see Checks).",
            f"- **No arrangement is clearly worse on rules that did not change.** Where they fail there, the search "
            f"found a different rule. Dates cannot repair that. Re-ranking after the filter repairs some of it on the "
            f"law ({after[0]} questions gained, none lost, {probability(after[2])}) and nothing on Wikipedia, where the "
            f"right text is almost always found.",
            f"- **Re-ranking is no substitute for dates.** Without the filter, the re-ranker still puts an outdated "
            f"version first in {law('plain, reranked', 'current', 'O')} (law) and "
            f"{wiki('plain, reranked', 'current', 'O')} (Wikipedia) of the questions about today.",
        ]
    )


def guide(found: dict) -> str:
    ms = found["search"]["sets"]["law"]["ms"]
    gone = of_kind(found, "law", "as_of", "not_in_force").values()
    law = partial(share, found, "law")
    claim(
        all(code.endswith("!") for code in gone),
        ms["as_of_reranked"]["p50"] < 1000,
        not better(found, "law", "as_of", "newest", "current"),
        not better(found, "law", "newest", "as_of", "current"),
        better(found, "law", "as_of", "newest", "dated"),
        better(found, "law", "newest, links found", "plain", "current"),
    )
    rows = [
        [
            "Questions are only about today",
            "Newest version only",
            f"As good as the filter on the day ({law('newest', 'current')} and {law('as_of', 'current')}), and simpler",
        ],
        [
            "Questions are also about past days: audits, disputes, old invoices",
            "Version valid on the day",
            f"{law('as_of', 'dated')} instead of {law('newest', 'dated')} for a past day. It also noticed all "
            f"{len(gone)} times that a rule was not in force",
        ],
        [
            "Many texts look alike, and up to a second does not matter",
            "The same, re-ranked",
            f"{law('as_of_reranked', 'unchanged')} instead of {law('as_of', 'unchanged')} on unchanged rules, for "
            f"{ms['as_of_reranked']['p50'] / 1000:.1f} s instead of {ms['as_of']['p50']:.0f} ms",
        ],
        [
            "Nobody recorded which version replaced which",
            "Link the versions by their texts first",
            f"{law('newest, links found', 'current')} for today: better than nothing ({law('plain', 'current')}), "
            f"worse than recorded links ({law('newest', 'current')})",
        ],
        [
            "Only a publication date is known, and texts have no successor (news)",
            "Bonus for recent passages",
            "Tune the weight on your own questions, and include old facts that still hold",
        ],
    ]
    return table(["Your situation", "Use", "Measured on the law"], rows)


def checks(found: dict) -> str:
    sets = found["search"]["sets"]
    lines = []
    same = {name: sets[name]["langchain"] for name in SETS}
    claim(all(s[a] == s["of"] for s in same.values() for a in ("plain", "newest", "as_of")))
    lines.append(
        f"**Same result with LangChain.** Plain search, newest version and version of the day are also built with "
        f"`QdrantVectorStore`. For all {same['law']['of']} questions about the law and all {same['hoh']['of']:,} about "
        f"Wikipedia it shows the same passages in the same order as the plain Qdrant client."
    )
    built = {name: sets[name]["rebuilt"] for name in SETS}
    today, wiki = (built[name]["plain"]["current"] for name in SETS)
    n, many = (sets[name]["questions"]["test/current"] for name in SETS)
    law_moves, wiki_moves = (
        max(max(hits) - min(hits) for a in ("newest", "as_of") for hits in built[name][a].values())
        for name in SETS
    )
    claim(law_moves == 0, wiki_moves < max(wiki) - min(wiki))
    lines.append(
        f"**Building the index again.** Two versions often get exactly the same BM25 score, and then the inner order of "
        f"the database decides. Over {len(today)} builds with the passages in a new order, plain search found the right "
        f"version for today in {min(today)} to {max(today)} of {n} questions about the law and {min(wiki)} to "
        f"{max(wiki)} of {many:,} about Wikipedia. With a filter on dates there is no second version left to tie with: "
        f"nothing moved on the law, and at most {wiki_moves} questions on Wikipedia."
    )
    links = {name: sets[name]["links"]["all"] for name in SETS}
    lines.append(
        "**Links between versions, found by text alone.** "
        + " ".join(
            f"{SETS[name]}: {found_['right']:,} of {found_['true']:,} replacements were found, and "
            f"{found_['found'] - found_['right']:,} wrong ones were added."
            for name, found_ in links.items()
        )
    )
    notes, others = (sets[name]["change_notes"] for name in SETS)
    lines.append(
        f"**The note about a change.** Where the asked fact differs between two versions of a law, the note appeared "
        f"in {notes['noticed']} of {notes['noticed'] + notes['missed']} cases (Wikipedia: {others['noticed']:,} of "
        f"{others['noticed'] + others['missed']:,}). It is not precise: in "
        f"{notes['false alarm']} of {notes['false alarm'] + notes['rightly silent']} cases where the fact was the same, "
        f"it still pointed at some other change in the same rule."
    )
    return "\n\n".join(lines)


def failures(found: dict) -> str:
    law = found["search"]["sets"]["law"]
    limit, bonus = law["similarity_threshold"], law["recency"]
    lost, has = limit["declined with an answer"]
    lacks, none = limit["declined without an answer"]
    top = f"{max(float(k.split('/')[0]) for k in bonus['grid']):g}/{bonus['half_life_days']}"
    n = law["questions"]["tune/unchanged"]
    claim(lost / has > 0.1, bonus["grid"][top]["unchanged"] < bonus["grid"]["0/365"]["unchanged"] / 2)
    return "\n".join(
        [
            f"- **Declining when nothing is similar.** The best threshold from the tuning questions declines {lacks} of "
            f"{none} questions on other topics, but also {lost} of {has} that have an answer. The program does not use "
            f"it. The search shows the nearest rule even for a question that no rule answers. A language model "
            f"declines nearly all of these (see above).",
            f"- **A strong bonus.** On the tuning questions the strongest one found the right version of unchanged "
            f"rules for {round(n * bonus['grid'][top]['unchanged'])} of {n} questions, no bonus for "
            f"{round(n * bonus['grid']['0/365']['unchanged'])}. New texts about something else push the old rule down.",
            "- **Trusting the order of equal scores.** Two versions of a law often get exactly the same RRF score, and "
            "Qdrant returned them in a new order on every call. Now a hash of the passage id decides, so a run can be "
            "repeated and no version has an advantage.",
            "- **Comparing one clause.** The first version of the change note looked only at the clause that fits the "
            "question best. In a list of rates that is often the introduction, which stays the same while the amounts "
            "change.",
            "- **Rules for the day, where life events come in.** “I joined a firm in 2019. By when did the employer "
            "have to …” is about 2019, “couples who married before 2005” is not. The rules get some of these wrong.",
        ]
    )


def headline(found: dict) -> str:
    n = {name: f"{len(of_kind(found, name, 'plain', 'current')):,}" for name in SETS}
    claim(
        *(better(found, name, "as_of", "plain", wanted) for name in SETS for wanted in ("current", "dated")),
        *(better(found, name, "as_of", "newest", "dated") for name in SETS),
        *(share(found, name, a, "current", "O") == "0%" for name in SETS for a in ("newest", "as_of")),
    )
    answers = {}
    for what in ("plain", "as_of"):
        codes = [
            c
            for run in found[f"read-{what}"]["runs"]
            for q, (c, _) in run.items()
            if kind(found, q) == "current"
        ]
        answers[what] = percent(sum(c[1] == "1" for c in codes), len(codes))
    return (
        f"**In short:** for questions about today, a plain hybrid search put an outdated version first in "
        f"{share(found, 'law', 'plain', 'current', 'O')} of {n['law']} questions about UK payroll law and in "
        f"{share(found, 'hoh', 'plain', 'current', 'O')} of {n['hoh']} about Wikipedia sentences. With a filter on the "
        f"day that the question is about, it was 0% in both. Keeping only the newest version does that too, but then "
        f"questions about a past day find the right version in {share(found, 'law', 'newest', 'dated')} and "
        f"{share(found, 'hoh', 'newest', 'dated')} instead of {share(found, 'law', 'as_of', 'dated')} and "
        f"{share(found, 'hoh', 'as_of', 'dated')}. A small language model that reads the passages gave the right answer "
        f"about today's law in {answers['plain']} of the cases with plain search and in {answers['as_of']} with the filter."
    )


BLOCKS = {
    "headline": headline,
    "findings": findings,
    "guide": guide,
    "checks": checks,
    "failures": failures,
    "law": lambda f: result_table(f, "law", list(NAMES)),
    "hoh": lambda f: result_table(f, "hoh", list(NAMES)),
    "answers": answers_table,
    "days": days_table,
    "controls": controls_table,
    "deleted": deleted_table,
    "details": lambda f: details_table(
        f,
        {
            "as_of, true day": "Version valid on the day, the day is given",
            "as_of": "… the day is read from the question by rules",
            "as_of, links found": "… and the versions were linked by their texts",
            "plain, reranked": "Plain hybrid search, re-ranked",
        },
    ),
    "cost": cost_table,
}


def render(text: str, found: dict) -> str:
    for name, block in BLOCKS.items():
        pattern = rf"(<!-- {name} -->\n).*?(<!-- /{name} -->)"
        if len(re.findall(pattern, text, re.S)) != 1:
            raise ValueError(f"the README needs one block {name!r}")
        text = re.sub(pattern, lambda m, b=block: m[1] + b(found) + "\n" + m[2], text, flags=re.S)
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
