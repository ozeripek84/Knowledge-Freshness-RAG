"""Which day is a question about? Rules, without a model.

`day` returns None for a question about today, and otherwise a day in the middle of the period that is named:
"in April 2021" is 2021-04-15, "in the 2021/22 tax year" is 2021-10-01.
"""

import datetime as dt
import re

MONTHS = {
    name: i
    for i, name in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)  # noqa: SIM905
}
MONTH = (
    r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|"
    r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"
)
YEAR = r"((?:19|20)\d\d)"
SEASONS = {"spring": "04-20", "summer": "07-15", "autumn": "10-15", "fall": "10-15", "winter": "01-15"}
WORDS = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "ten": 10}

# Years that name a law, not a day: "the Employment Rights Act 1996".
NAMES = re.compile(rf"\b(act|regulations?|order|rules|directive)\s+(?:of\s+)?{YEAR}", re.I)
# Years of an event in somebody's life, in a question about today: "hired in 2019", "since May 2020".
EVENTS = re.compile(
    r"\b(?:since|born|hired|joined|started|founded|opened|bought|employed since|working here since)\b"
    rf"[^.?!,]{{0,25}}?{YEAR}",
    re.I,
)
# "In 2015" is a day, "the 2015 Super Cup" is a name.
IN = (
    r"\b(?i:in|during|throughout|for|of|from|as of|back in|before|until|prior to|the tax year)\s+(?i:the\s+)?"
)
STATED = re.compile(rf"\b(as of|say in|state of) (?:\w+ ){{0,2}}{YEAR}", re.I)
NOW = re.compile(
    r"\b(now|currently|current|today|at the moment|these days|right now|as of now|latest)\b", re.I
)


def day(question: str, today: str) -> str | None:
    text = NAMES.sub(r"\1", question)
    if NOW.search(text) and not STATED.search(text):
        return None
    text = EVENTS.sub(" ", text)
    now = dt.date.fromisoformat(today)

    if m := re.search(rf"\b{YEAR}-(\d\d)-(\d\d)\b", text):
        return shifted(m, m[0])
    if m := re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?(?: of)? {MONTH},? {YEAR}", text, re.I):
        return shifted(text[: m.start()], date(m[3], m[2], m[1]))
    if m := re.search(rf"\b{MONTH} (\d{{1,2}})(?:st|nd|rd|th)?,? {YEAR}", text, re.I):
        return shifted(text[: m.start()], date(m[3], m[1], m[2]))
    if m := re.search(rf"\b{MONTH}(?: of)?,? {YEAR}", text, re.I):
        return shifted(text[: m.start()], date(m[2], m[1], 15))
    if m := re.search(rf"{IN}{YEAR}\s?(?:/|-|–|to)\s?(?:20)?\d\d\b", text, re.I) or re.search(
        rf"\b{YEAR}\s?(?:/|-|–|to)\s?(?:20)?\d\d (?:tax|financial) year", text, re.I
    ):
        return f"{m[1]}-10-01"  # a tax year runs from 6 April to 5 April
    if m := re.search(rf"\b({'|'.join(SEASONS)})(?: of)? {YEAR}", text, re.I):
        return f"{m[2]}-{SEASONS[m[1].lower()]}"
    if m := re.search(rf"\b(end|close|start|beginning) of {YEAR}", text, re.I):
        return f"{m[2]}-12-31" if m[1].lower() in ("end", "close") else f"{m[2]}-01-02"
    if m := re.search(r"\b(\w+) (year|month)s? (?:ago|earlier)\b", text, re.I):
        amount = WORDS.get(m[1].lower()) or (int(m[1]) if m[1].isdigit() else 0)
        months = amount * (12 if m[2].lower() == "year" else 1)
        return back(now, months)
    if re.search(r"\blast year\b", text, re.I):
        return back(now, 12)
    if m := re.search(rf"{IN}{YEAR}\b(?! [A-Z])", text):
        return shifted(text[: m.start(1)], f"{m[1]}-07-01")
    return None


def date(year: str, month: str, number: str | int) -> str:
    return f"{year}-{MONTHS[month[:3].lower()]:02}-{int(number):02}"


def shifted(before: str, found: str) -> str:
    """ "before 6 April 2024" and "until 6 April 2024" are about the day before."""
    if isinstance(before, str) and re.search(r"\b(before|until|prior to|up to)( the)?\s*$", before, re.I):
        first = found[:8] + "01" if found.endswith("-15") else found
        return (dt.date.fromisoformat(first) - dt.timedelta(days=1)).isoformat()
    return found


def back(now: dt.date, months: int) -> str:
    total = now.year * 12 + now.month - 1 - months
    return dt.date(total // 12, total % 12 + 1, min(now.day, 28)).isoformat()
