"""Reading the day from a question, linking versions, showing changes, guarding the index."""

import pytest

from freshness import conflict, guard, intent, links
from freshness.data import FOREVER, Passage

TODAY = "2026-12-25"


@pytest.mark.parametrize(
    ("question", "day"),
    [
        ("What is the minimum wage?", None),
        ("What was it on 1 April 2021?", "2021-04-01"),
        ("What was it in April 2021?", "2021-04-15"),
        ("In 2022, what was the rate?", "2022-07-01"),
        ("What was the threshold in the 2021/22 tax year?", "2021-10-01"),
        ("What was the rate before 6 April 2024?", "2024-04-05"),
        ("What was the rate before April 2024?", "2024-03-31"),
        ("What was the rate two years ago?", "2024-12-25"),
        ("What does the Employment Rights Act 1996 say about notice?", None),
        ("What did the Employment Rights Act 1996 say in March 2018?", "2018-03-15"),
        ("She was hired in 2019. What must she get now?", None),
        ("He was born in 2008. What is his minimum wage?", None),
        ("How did Barcelona do in the 2015 UEFA Super Cup?", None),
    ],
)
def test_day_of_a_question(question, day):
    assert intent.day(question, TODAY) == day


def passage(chain: str, start: str, text: str, end: str = FOREVER) -> Passage:
    return Passage(f"{chain}@{start}", chain, "Tea", text, start, end)


WAGE = [
    passage("wage", "2024-04-01", "1) The hourly rate is £11.44. 2) Tips do not count.", "2025-04-01"),
    passage("wage", "2025-04-01", "1) The hourly rate is £12.21. 2) Tips do not count."),
]
BREAK = passage("break", "2020-01-01", "A break lasts fifteen minutes and is not paid.")


def test_versions_are_found_again_without_their_links():
    loose = [passage(str(i), p.start, p.text) for i, p in enumerate([*WAGE, BREAK])]
    linked = links.link(loose, {p.id: "tea law" for p in loose}, 0.5)
    assert [p.end for p in linked] == ["2025-04-01", FOREVER, FOREVER]
    assert linked[0].chain == linked[1].chain != linked[2].chain
    assert links.successors(linked) == {(loose[0].id, loose[1].id)}


def test_texts_of_different_documents_are_never_linked():
    loose = [passage(str(i), p.start, p.text) for i, p in enumerate(WAGE)]
    assert not links.successors(links.link(loose, {p.id: p.id for p in loose}, 0.1))


def test_a_change_is_shown_only_if_it_touches_the_question():
    (found,) = conflict.changes("What is the hourly rate?", WAGE[::-1])
    assert (found.earlier.start, found.before) == ("2024-04-01", "1) The hourly rate is £11.44.")
    assert found.after == "1) The hourly rate is £12.21."
    assert conflict.changes("Do tips count?", WAGE) == []
    assert conflict.changes("What is the hourly rate?", [WAGE[0], BREAK]) == []


def test_the_guard_finds_a_replaced_passage_that_nobody_marked():
    documents = {p.id: "tea law" for p in [*WAGE, BREAK]}
    text, fine = guard.report([*WAGE, BREAK], documents, 0.5, TODAY, 5)
    assert fine and "     2 are valid" in text and "->" not in text
    text, fine = guard.report(guard.forget([*WAGE, BREAK], 1), documents, 0.5, TODAY, 5)
    assert not fine and "wage@2024-04-01  ->  wage@2025-04-01" in text


def test_the_guard_suspects_a_similar_text_without_a_link():
    loose = [passage(str(i), p.start, p.text) for i, p in enumerate([*WAGE, BREAK])]
    text, fine = guard.report(loose, {p.id: "tea law" for p in loose}, 0.5, TODAY, 5)
    assert fine and "0@2024-04-01  ->  1@2025-04-01" in text and "     1 have a later" in text


def test_the_list_names_the_successor():
    lines = guard.every([*WAGE, BREAK], TODAY).splitlines()
    assert lines[0].endswith("break@2020-01-01  valid") and lines[0].startswith("  7.0")
    assert lines[1].endswith("wage@2024-04-01  wage@2025-04-01")
