"""UK employment, payroll and tax law with every version since 2015, from legislation.gov.uk.

The archive publishes each law as it stood on any date. One request returns a law (or one section) as of a
date, with the day on which each provision got its present wording. The text is not kept in this repository.
"""

import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

SITE = "https://www.legislation.gov.uk"
FIRST, TODAY = "2015-01-01", "2026-12-25"
PAUSE = 5  # seconds between requests: the crawl delay in the robots.txt of the site
ATOM, LEG = "{http://www.w3.org/2005/Atom}", "{http://www.legislation.gov.uk/namespaces/legislation}"

# Whole regulations, and single sections of the large acts.
UNITS = [
    "uksi/2015/621",  # National Minimum Wage
    "uksi/1998/1833",  # Working Time
    "uksi/1999/3312",  # Maternity and Parental Leave
    "uksi/2002/2818",  # Statutory Paternity Pay and Adoption Pay, weekly rates
    "uksi/2014/1398",  # Flexible Working
    "uksi/2020/233",  # Statutory Parental Bereavement Pay
    "uksi/1986/1960/regulation/6",  # Statutory Maternity Pay, weekly rate
    "uksi/2001/1004/regulation/10",  # National Insurance limits and thresholds
    "uksi/2009/470/regulation/29",  # Student loan repayments
    *(
        f"ukpga/1996/18/section/{n}"
        for n in (
            "1",
            "28",
            "30",
            "31",
            "80F",
            "86",
            "92",
            "98",
            "108",
            "111",
            "119",
            "120",
            "124",
            "135",
            "155",
            "162",
            "186",
            "227",
        )
    ),
    *(
        f"ukpga/1992/4/section/{n}"
        for n in ("5", "8", "9", "11", "13", "15", "44", "153", "155", "157", "164", "166")
    ),
    *(f"ukpga/2007/3/section/{n}" for n in ("6", "10", "35", "38", "45", "55B")),
    *(f"ukpga/2003/1/section/{n}" for n in ("230", "264", "316A", "323A", "403")),
    *(f"ukpga/2008/30/section/{n}" for n in ("3", "5", "13", "20")),
    *(f"ukpga/2006/46/section/{n}" for n in ("382", "384A", "442", "465")),
    "ukpga/1994/23/section/2",  # VAT rate
    "ukpga/1994/23/schedule/1/paragraph/1",  # VAT registration threshold
    "ukpga/1994/23/schedule/1/paragraph/4",
]


def fetch(path: str, folder: Path) -> ET.Element:
    """One page of the archive, from the local copy if there is one."""
    file = folder / f"{path.replace('/', '_')}.xml"
    if not file.exists():
        request = urllib.request.Request(
            f"{SITE}/{path}/data.xml", headers={"User-Agent": "knowledge-freshness-benchmark"}
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            text = response.read()
        ET.fromstring(text)  # an error page must not end up in the copy
        folder.mkdir(parents=True, exist_ok=True)
        file.write_bytes(text)
        time.sleep(PAUSE)
    return ET.parse(file).getroot()


def version_dates(root: ET.Element) -> list[str]:
    """The days on which a new version starts, from the last one before FIRST up to TODAY."""
    links = (e for e in root.iter(f"{ATOM}link") if e.get("rel", "").endswith("hasVersion"))
    dates = sorted({e.get("title") for e in links if re.fullmatch(r"\d{4}-\d\d-\d\d", e.get("title", ""))})
    dates = [d for d in dates if d <= TODAY]
    return [d for d in dates if d < FIRST][-1:] + [d for d in dates if d >= FIRST]


def words(element: ET.Element) -> str:
    """The text of a provision in one line. Cells of a table are separated by a bar."""
    parts = []

    def walk(e: ET.Element) -> None:
        tag = e.tag.split("}")[-1]
        if tag in ("CommentaryRef", "FootnoteRef", "Commentaries"):
            parts.append(e.tail or "")
            return
        parts.append(e.text or "")
        for child in e:
            walk(child)
        if tag in ("td", "th"):
            parts.append(" | ")
        elif tag == "Pnumber":
            parts.append(") ")
        elif tag in ("Text", "Title", "tr", "Number"):
            parts.append(" ")
        parts.append(e.tail or "")

    walk(element)
    text = re.sub(r"(\. ?){4,}", " (repealed) ", "".join(parts))  # the archive prints a row of dots
    return re.sub(r"\s+", " ", text).strip()


def provisions(root: ET.Element) -> list[dict]:
    """Every provision of one page with the start of its present wording."""
    law = root.findtext(".//{http://purl.org/dc/elements/1.1/}title")
    found = []

    def walk(e: ET.Element, start: str | None, heading: str) -> None:
        start = e.get("RestrictStartDate") or start
        if e.tag == f"{LEG}P1group":
            title = e.find(f"{LEG}Title")
            heading = words(title) if title is not None else heading
        if e.tag == f"{LEG}P1" and e.get("DocumentURI"):
            path = re.sub(r"^https?://www\.legislation\.gov\.uk/", "", e.get("DocumentURI"))
            path = re.sub(r"/\d{4}-\d\d-\d\d$", "", path)
            found.append({"path": path, "law": law, "heading": heading, "start": start, "text": words(e)})
            return
        for child in e:
            walk(child, start, heading)

    walk(root, None, "")
    return found


def versions(folder: Path) -> list[dict]:
    """All provisions with every wording since FIRST and the days between which it was in force."""
    seen: dict[str, dict] = {}
    for unit in UNITS:
        dates = version_dates(fetch(unit, folder)) or [TODAY]
        pages = [(d, provisions(fetch(f"{unit}/{d}", folder))) for d in dates]
        for date, page in pages:
            present = {p["path"] for p in page}
            for path, entry in seen.items():
                if path.startswith(unit + "/") and path not in present:
                    entry["ends"] = min(entry.get("ends", date), date)
            for p in page:
                entry = seen.setdefault(p["path"], {"law": p["law"], "wordings": []})
                entry["heading"] = p["heading"] or entry.get("heading", "")
                before = entry["wordings"][-1] if entry["wordings"] else ("", "", "")
                if before[1] != p["text"]:
                    # A few changes carry the date of the change before them: then the page date counts.
                    start = p["start"] if (p["start"] or "") > before[0] else date
                    entry["wordings"].append((start, p["text"], p["heading"]))
    out = []
    for path, entry in seen.items():
        starts = [w[0] for w in entry["wordings"]]
        assert starts == sorted(set(starts)), f"{path}: versions out of order {starts}"
        for (start, text, heading), end in zip(
            entry["wordings"], [*starts[1:], entry.get("ends")], strict=True
        ):
            if len(re.sub(r"\(repealed\)|[\W\d]", "", text)) > 20:  # nothing is left of a repealed provision
                out.append(
                    {
                        "path": path,
                        "law": entry["law"],
                        "heading": heading,
                        "from": start,
                        "to": end,
                        "text": text,
                    }
                )
    return out
