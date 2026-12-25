"""The two document sets. Every passage is one version of one text, with the days on which it was valid.

law   UK payroll and tax law with its dated versions (legislation.gov.uk, Open Government Licence)
hoh   Wikipedia sentences that changed between monthly snapshots in 2024 (HoH, arXiv 2503.04800)
"""

import calendar
import hashlib
import json
import random
import urllib.request
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import pyarrow.parquet as parquet

from . import law

ROOT = Path(__file__).parents[2]
CACHE = ROOT / ".cache"
FOREVER = "9999-12-31"
TODAY = {"law": law.TODAY, "hoh": "2024-12-31"}

HOH = "https://huggingface.co/datasets/russwest404/HoH-QAs/resolve/main/hoh_qas_240601_241201.parquet"
HOH_SHA256 = "73f7169ceda6d548c27be7803d44a7a050d7067d969476ba06481eebfc20342f"
HOH_TUNE, HOH_TEST, HOH_OTHERS = 500, 1000, 3000


@dataclass(frozen=True)
class Passage:
    id: str
    chain: str  # all versions of one text share it
    title: str
    text: str
    start: str
    end: str = FOREVER  # the first day on which the next version, or none, is valid

    def valid(self, day: str) -> bool:
        return self.start <= day < self.end


@dataclass(frozen=True)
class Question:
    id: str
    part: str  # tune or test
    kind: str  # current, dated, unchanged, not_in_force or unanswerable
    text: str
    day: str  # the day that the question is about
    chain: str = ""  # where the answer is; empty if there is none
    facts: tuple[str, ...] = ()  # words of the right version that the other versions do not have
    said: str = ""  # for answers without a number: a pattern that a right answer fits


@cache
def passages(name: str) -> list[Passage]:
    return law_passages() if name == "law" else hoh()[0]


@cache
def questions(name: str) -> list[Question]:
    if name == "hoh":
        return hoh()[1]
    lines = (ROOT / "evals" / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    return [Question(**row | {"facts": tuple(row["facts"])}) for row in map(json.loads, lines)]


def law_passages() -> list[Passage]:
    file = CACHE / "law.json"
    if not file.exists():
        file.parent.mkdir(exist_ok=True)
        file.write_text(json.dumps(law.versions(CACHE / "raw" / "law"), ensure_ascii=False))
    out = []
    for v in json.loads(file.read_text()):
        kind, number = v["path"].split("/")[-2:]
        title = f"{v['law']}, {kind} {number}" + (f": {v['heading']}" if v["heading"] else "")
        out.append(
            Passage(f"{v['path']}@{v['from']}", v["path"], title, v["text"], v["from"], v["to"] or FOREVER)
        )
    return out


def month(day: str) -> str:
    return f"{calendar.month_name[int(day[5:7])]} {day[:4]}"


DATED = [
    "As of {month}: {question}",
    "What did Wikipedia say in {month}? {question}",
    "{question} (in {month})",
]


def hoh() -> tuple[list[Passage], list[Question]]:
    """A random sample: 1,500 records to ask about, and the passages of 4,500 records and their pages."""
    file = CACHE / "raw" / "hoh.parquet"
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(HOH, timeout=300) as response:
            file.write_bytes(response.read())
    if hashlib.sha256(file.read_bytes()).hexdigest() != HOH_SHA256:
        raise ValueError(f"{file} is not the file that this project was measured with")
    records = {i: r for i, r in enumerate(parquet.read_table(file).to_pylist()) if changes(r)}
    chain_of, texts = chains(records)
    draw = random.Random(15)
    chosen = draw.sample(sorted(chain_of), HOH_TUNE + HOH_TEST + HOH_OTHERS)
    asked = chosen[: HOH_TUNE + HOH_TEST]
    pages = {records[i]["document"]["id"] for i in chosen}
    kept = sorted({chain for i, chain in chain_of.items() if records[i]["document"]["id"] in pages})
    found = [p for chain in kept for p in texts[chain]]

    out = []
    for n, i in enumerate(asked):
        part, record, chain = "tune" if n < HOH_TUNE else "test", records[i], str(chain_of[i])
        question, old = record["question"], draw.choice(record["outdated_infos"])
        out.append(Question(f"hoh{i}", part, "current", question, TODAY["hoh"], chain, (record["answer"],)))
        text = draw.choice(DATED).format(month=month(old["last_modified_time"]), question=question)
        day = old["last_modified_time"][:8] + "15"
        out.append(Question(f"hoh{i}-old", part, "dated", text, day, chain, (old["answer"],)))
    return found, out


def chains(records: dict[int, dict]) -> tuple[dict[int, int], dict[int, list[Passage]]]:
    """The versions of each sentence. Several questions can ask about one sentence: they share its chain."""
    first: dict[tuple, int] = {}
    parent = {i: i for i in records}

    def root(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    for i, r in records.items():
        for _, text in history(r):
            parent[root(i)] = root(first.setdefault((r["document"]["id"], text), i))
    members: dict[int, list[int]] = {}
    for i in records:
        members.setdefault(root(i), []).append(i)

    chain_of, texts = {}, {}
    for chain, rows in members.items():
        starts: dict[str, str] = {}
        for start, text in sorted({v for i in rows for v in history(records[i])}):
            starts.setdefault(text, start)
        dates = sorted(starts.values())
        if len(set(dates)) < len(dates):
            continue  # two wordings on one day: a sentence was split or merged, its history is not clear
        ends = [*dates[1:], FOREVER]
        title = records[rows[0]]["document"]["title"]
        texts[chain] = [
            Passage(f"{chain}@{start}", str(chain), title, text, start, end)
            for (text, start), end in zip(starts.items(), ends, strict=True)
        ]
        whole = [(p.start, p.text) for p in texts[chain]]
        chain_of |= {i: chain for i in rows if history(records[i]) == whole}
    return chain_of, texts


def changes(record: dict) -> bool:
    """Leave out records in which an earlier version already had the present answer or wording."""
    olds = record["outdated_infos"]
    dates = [o["last_modified_time"] for o in olds] + [str(record["last_modified_time"])[:10]]
    return (
        dates == sorted(set(dates))
        and record["answer"].casefold() not in {o["answer"].casefold() for o in olds}
        and record["evidence"] not in {o["evidence"] for o in olds}
    )


def history(record: dict) -> list[tuple[str, str]]:
    olds = [(o["last_modified_time"], o["evidence"]) for o in record["outdated_infos"]]
    return [*olds, (str(record["last_modified_time"])[:10], record["evidence"])]
