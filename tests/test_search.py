"""The five arrangements in a small index inside the test, with a word count instead of a model."""

import re
import zlib
from types import SimpleNamespace

import numpy as np
import pytest
from qdrant_client import models

from freshness import measure, search, with_langchain
from freshness.data import FOREVER, Passage, Question

TODAY = "2026-12-25"


class Counter:
    """Stands in for the encoder: a text is the count of its words."""

    def __init__(self) -> None:
        self.sparse = self

    def counts(self, text: str) -> dict[int, float]:
        out = {}
        for word in re.findall(r"[a-z]+", text.lower()):
            place = zlib.crc32(word.encode()) % 384
            out[place] = out.get(place, 0) + 1.0
        return out

    def vector(self, text: str) -> np.ndarray:
        out = np.zeros(384, dtype=np.float32)
        for place, count in self.counts(text).items():
            out[place] = count
        return out / np.linalg.norm(out)

    def passages(self, texts: list[str]) -> np.ndarray:
        return np.array([self.vector(t) for t in texts])

    def embed(self, texts: list[str]):
        for text in texts:
            found = self.counts(text)
            yield SimpleNamespace(indices=np.array(list(found)), values=np.array(list(found.values())))

    def question(self, text: str):
        found = self.counts(text)
        sparse = models.SparseVector(indices=list(found), values=list(found.values()))
        return self.vector(text).tolist(), sparse


def chain(name: str, title: str, *versions: tuple[str, str], ends: str = FOREVER) -> list[Passage]:
    starts = [start for start, _ in versions]
    return [
        Passage(f"{name}@{start}", name, title, text, start, end)
        for (start, text), end in zip(versions, [*starts[1:], ends], strict=True)
    ]


PASSAGES = [
    *chain(
        "wage",
        "Wage law",
        ("2020-04-01", "The hourly wage of a worker, the wage per hour, is eight pounds."),
        ("2022-04-01", "The hourly wage is nine pounds."),
        ("2025-04-01", "The hourly wage is twelve pounds."),
    ),
    *chain("break", "Rest law", ("2010-01-01", "A break lasts twenty minutes.")),
    *chain("form", "Form law", ("2012-01-01", "Send the yellow form by post."), ends="2024-01-01"),
    *chain("tax", "Tax law", ("2015-01-01", "The tax on tea is one penny.")),
]
WAGE = "What is the hourly wage of a worker?"


@pytest.fixture(scope="module")
def index():
    return search.Index("tea", PASSAGES, Counter(), TODAY)


def ids(index, arrangement, text, day=None, setting=(2.0, 365)):
    return [p.id for p in index.search(arrangement, text, day, *setting).passages]


def test_plain_search_prefers_the_wordy_old_version_and_the_others_do_not(index):
    assert ids(index, "plain", WAGE)[0] == "wage@2020-04-01"
    for arrangement in ("newest", "recency", "as_of"):
        assert ids(index, arrangement, WAGE)[0] == "wage@2025-04-01"


def test_only_as_of_finds_the_version_of_a_past_day(index):
    assert ids(index, "as_of", WAGE, "2023-01-01")[0] == "wage@2022-04-01"
    assert ids(index, "as_of", WAGE, "2022-04-01")[0] == "wage@2022-04-01"  # the first day of a version
    assert ids(index, "as_of", WAGE, "2022-03-31")[0] == "wage@2020-04-01"  # the last day of the one before
    assert ids(index, "newest", WAGE, "2023-01-01")[0] == "wage@2025-04-01"


def test_a_strong_bonus_for_recent_passages_buries_an_old_rule_that_still_holds(index):
    question = "How many minutes does a break last?"
    assert ids(index, "as_of", question)[0] == "break@2010-01-01"
    assert ids(index, "recency", question, setting=(0.0, 365))[0] == "break@2010-01-01"
    assert ids(index, "recency", question, setting=(5.0, 365))[0] == "wage@2025-04-01"


@pytest.mark.parametrize(("day", "gap"), [(None, True), ("2020-01-01", False), ("2011-01-01", True)])
def test_a_rule_that_was_not_in_force_is_reported(index, day, gap):
    found = index.search("as_of", "How do I send the yellow form?", day, 0, 1)
    assert (found.gap is not None) is gap


def test_langchain_gives_the_same_passages(index):
    built = with_langchain.store(index)
    for text in (WAGE, "How many minutes does a break last?", "What is the tax on tea?"):
        for arrangement in ("plain", "newest", "as_of"):
            own = ids(index, arrangement, text, "2023-01-01")
            assert own == with_langchain.search(built, arrangement, text, "2023-01-01")


def question(day=TODAY, chain="wage", facts=("twelve pounds",), kind="current"):
    return Question("law1", "test", kind, WAGE, day, chain, facts)


def test_the_judge_tells_right_older_newer_and_other():
    judge = measure.Judge(PASSAGES)
    by_id = {p.id: p for p in PASSAGES}
    assert judge.letter(by_id["wage@2025-04-01"], question()) == "R"
    assert judge.letter(by_id["wage@2020-04-01"], question()) == "O"
    assert judge.letter(by_id["wage@2025-04-01"], question("2023-01-01", facts=("nine pounds",))) == "N"
    assert judge.letter(by_id["tax@2015-01-01"], question()) == "X"
    # An older version that says the same is not a mistake.
    assert judge.letter(by_id["wage@2020-04-01"], question(facts=("hourly wage",))) == "R"
    shown = [by_id["tax@2015-01-01"], by_id["wage@2025-04-01"]]
    assert judge.code(search.Found(shown), question()) == "X2"
    assert judge.code(search.Found(shown, gap=by_id["form@2012-01-01"]), question()) == "X2!"
    assert judge.code(search.Found([]), question()) == "X0!"


def test_shuffled_dates_stay_inside_a_chain():
    mixed = measure.shuffled_dates(PASSAGES)
    assert [p.id for p in mixed] == [p.id for p in PASSAGES]
    assert sorted(p.start for p in mixed[:3]) == [p.start for p in PASSAGES[:3]]
    assert mixed[3:] == PASSAGES[3:]


def test_equal_scores_have_a_stable_order_that_ignores_dates():
    names = [p.id for p in PASSAGES]
    assert sorted(names, key=search.neutral) == sorted(names[::-1], key=search.neutral) != sorted(names)
