"""The questions. Whether their answers are in the law is checked where the law was downloaded."""

import re
from collections import Counter

import pytest

from freshness import data

QUESTIONS = data.questions("law")


def test_every_kind_is_there_and_no_text_is_in_both_parts():
    count = Counter((q.part, q.kind) for q in QUESTIONS)
    assert len(QUESTIONS) == len({q.id for q in QUESTIONS}) == len({q.text for q in QUESTIONS}) == 190
    assert len(count) == 10
    chains = {part: {q.chain for q in QUESTIONS if q.part == part and q.chain} for part in ("tune", "test")}
    assert not chains["tune"] & chains["test"]


def test_every_question_with_an_answer_has_facts():
    for q in QUESTIONS:
        assert bool(q.chain) == bool(q.facts) == (q.kind in ("current", "dated", "unchanged")), q.id
        assert (q.day == data.TODAY["law"]) or q.kind in ("dated", "not_in_force"), q.id
        re.compile(q.said)


@pytest.mark.skipif(not (data.CACHE / "law.json").exists(), reason="needs `fresh data`")
def test_the_facts_are_in_the_right_version_and_only_there():
    chains = {}
    for p in data.passages("law"):
        chains.setdefault(p.chain, []).append(p)
    for q in QUESTIONS:
        if not q.chain:
            continue
        versions = chains[q.chain]
        holds = [all(f.casefold() in p.text.casefold() for f in q.facts) for p in versions]
        (valid,) = [held for p, held in zip(versions, holds, strict=True) if p.valid(q.day)]
        assert valid, q.id
        if q.kind == "unchanged":
            assert all(holds), q.id
        else:
            assert not all(holds) or versions[-1].end != data.FOREVER, q.id
