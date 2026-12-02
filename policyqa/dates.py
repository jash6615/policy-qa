"""Find the date(s) a customer bought / renewed their policy in free text.

Returns date RANGES, because 'March 2023' is a whole month and '2023' a whole year.
Only dates that sit next to words like bought/purchased/renewed count, so a claim date
('admitted in January 2026') is not mistaken for the policy date.
"""
import calendar
import re
from dataclasses import dataclass
from datetime import date

MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})
MONTHS["sept"] = 9
_M = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"

PATTERNS = [  # order matters: most specific first; matched text is blanked so later patterns skip it
    ("dmy", re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_M}\.?,?\s+(\d{{4}})\b", re.I)),
    ("mdy", re.compile(rf"\b{_M}\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.I)),
    ("my", re.compile(rf"\b{_M}\.?,?\s+(\d{{4}})\b", re.I)),
    ("num", re.compile(r"\b(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4})\b")),
    ("fy", re.compile(r"\b(?:fy\s*)?(\d{4})\s*[-\u2013/]\s*(\d{2}|\d{4})\b", re.I)),
    ("year", re.compile(r"(?<!\d)(?<!\d,)(?<!\d\.)(20[12]\d)(?!\d)(?!,\d)(?!\.\d)")),
]
POLICY_WORDS = re.compile(
    r"bought|buy|purchas|renew|took|taken|take out|started|enrol|issued|since|ported|port\b|"
    r"joined|commenc|incept|policy (?:date|start)", re.I)
BOUNDARY = re.compile(r"[.;!?\n]|\bbut\b|\band\b|\bwhile\b|\bwhen\b", re.I)


@dataclass(frozen=True)
class DateRange:
    start: date
    end: date
    label: str
    tagged: bool = False   # True if next to a bought/renewed-style word


def _to_range(kind: str, m: re.Match) -> DateRange | None:
    g = m.groups()
    try:
        if kind == "dmy":
            d = date(int(g[2]), MONTHS[g[1].lower()], int(g[0])); return DateRange(d, d, m.group(0))
        if kind == "mdy":
            d = date(int(g[2]), MONTHS[g[0].lower()], int(g[1])); return DateRange(d, d, m.group(0))
        if kind == "my":
            y, mo = int(g[1]), MONTHS[g[0].lower()]
            return DateRange(date(y, mo, 1), date(y, mo, calendar.monthrange(y, mo)[1]), m.group(0))
        if kind == "num":
            d = date(int(g[2]), int(g[1]), int(g[0])); return DateRange(d, d, m.group(0))  # India: d/m/y
        if kind == "fy":
            y1 = int(g[0]); y2 = int(g[1]); y2 = y2 if y2 > 99 else (y1 // 100) * 100 + y2
            if y2 != y1 + 1:
                return None
            return DateRange(date(y1, 4, 1), date(y2, 3, 31), m.group(0))
        if kind == "year":
            y = int(g[0]); return DateRange(date(y, 1, 1), date(y, 12, 31), m.group(0))
    except (ValueError, KeyError):
        return None
    return None


def _is_tagged(text: str, start: int, end: int) -> bool:
    before = text[:start]
    cut = max((m.end() for m in BOUNDARY.finditer(before)), default=0)
    after = text[end:end + 40]
    nxt = BOUNDARY.search(after)
    after = after[: nxt.start()] if nxt else after
    return bool(POLICY_WORDS.search(before[cut:]) or POLICY_WORDS.search(after))


def find_dates(text: str) -> list[DateRange]:
    work, found = text, []
    for kind, pat in PATTERNS:
        for m in list(pat.finditer(work)):
            if kind == "year" and re.search(r"(rs\.?|inr|\u20b9)\s*$", work[max(0, m.start() - 4):m.start()], re.I):
                continue  # 'Rs 2020' is an amount, not a year
            rng = _to_range(kind, m)
            if rng:
                found.append((m.start(), DateRange(rng.start, rng.end, rng.label, _is_tagged(text, m.start(), m.end()))))
                work = work[:m.start()] + " " * (m.end() - m.start()) + work[m.end():]
    return [r for _, r in sorted(found, key=lambda x: x[0])]


def policy_date(text: str) -> tuple[DateRange | None, str]:
    """Pick the date that decides the edition: the latest bought/renewed date.
    Returns (range or None, note about how it was chosen)."""
    dates = find_dates(text)
    tagged = [d for d in dates if d.tagged]
    if tagged:
        return max(tagged, key=lambda d: d.end), ""
    if len(dates) == 1:
        return dates[0], "assumed (the only date mentioned) to be when the policy was bought or renewed"
    return None, ""