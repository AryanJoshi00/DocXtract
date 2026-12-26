"""Parse dates, amounts and amounts written in words."""

from __future__ import annotations

import datetime as dt
import re
from decimal import Decimal, InvalidOperation

MONTHS = {
    name: number
    for number, names in enumerate(
        ["january jan", "february feb", "march mar", "april apr", "may", "june jun", "july jul",
         "august aug", "september sep sept", "october oct", "november nov", "december dec"], 1)
    for name in names.split()
}
MONTH_PATTERN = "|".join(sorted(MONTHS, key=len, reverse=True))
ORDINAL = r"(?:st|nd|rd|th)?"

DATE_PATTERNS = [
    re.compile(r"(?<![\w/.-])(?P<y>(?:19|20)\d{2})-(?P<m>\d{1,2})-(?P<d>\d{1,2})(?![\w/-]|\.\d)"),
    re.compile(r"(?<![\w/.-])(?P<d>\d{1,2})(?P<sep>[/.-])(?P<m>\d{1,2})(?P=sep)(?P<y>(?:19|20)\d{2}|\d{2})(?![\w/-]|\.\d)"),
    re.compile(rf"(?<![\w/.-])(?P<d>\d{{1,2}}){ORDINAL}[ -](?P<month>{MONTH_PATTERN})\b\.?,?[ -](?P<y>(?:19|20)\d{{2}}|\d{{2}}(?![\d,.]))(?!\w)", re.I),
    re.compile(rf"\b(?P<month>{MONTH_PATTERN})\b\.? (?P<d>\d{{1,2}}){ORDINAL},? (?P<y>(?:19|20)\d{{2}})(?!\w)", re.I),
]


def date_from_match(match: re.Match) -> tuple[str, bool]:
    """Return (ISO date, True), or (printed text, False) if no such day exists.

    Numeric dates are read day first (Indian convention). Month-first is used
    only when day-first is impossible because the second number is above 12.
    """
    groups = match.groupdict()
    year = int(groups["y"])
    if year < 100:
        year += 2000
    day = int(groups["d"])
    month = MONTHS[groups["month"].lower()] if groups.get("month") else int(groups["m"])
    if groups.get("sep") and month > 12 >= day:
        day, month = month, day
    try:
        return dt.date(year, month, day).isoformat(), True
    except ValueError:
        return match.group(0), False


def find_dates(text: str) -> list[tuple[int, int, str, bool]]:
    """All calendar-style dates as (start, end, value, valid), without overlaps."""
    found: list[tuple[int, int, str, bool]] = []
    for pattern in DATE_PATTERNS:
        for match in pattern.finditer(text):
            if any(match.start() < end and match.end() > start for start, end, _, _ in found):
                continue
            value, valid = date_from_match(match)
            found.append((match.start(), match.end(), value, valid))
    return sorted(found)


MULTIPLIERS = {"lakh": 100_000, "lakhs": 100_000, "lac": 100_000, "crore": 10_000_000, "crores": 10_000_000}
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def parse_amount(text: str) -> Decimal | None:
    """'Rs. 1,23,456.50', '₹2.5 lakh' or '5,000/-' as a Decimal."""
    match = NUMBER.search(text)
    if not match:
        return None
    try:
        amount = Decimal(match.group(0).replace(",", ""))
        unit = re.match(r"\s*([a-z]+)", text[match.end():], re.I)
        if unit:
            amount *= MULTIPLIERS.get(unit.group(1).lower(), 1)
        return amount.quantize(Decimal("0.01"))
    except (InvalidOperation, ValueError):
        return None


UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
UNITS.update({w: 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)})
SCALES = {"thousand": 1000, "lakh": 100_000, "lakhs": 100_000, "lac": 100_000,
          "million": 1_000_000, "crore": 10_000_000, "crores": 10_000_000}


def _integer_from_words(tokens: list[str]) -> int | None:
    total = group = 0
    for token in tokens:
        if token in UNITS:
            group += UNITS[token]
        elif token == "hundred":
            group = max(group, 1) * 100
        elif token in SCALES:
            scale = SCALES[token]
            if scale >= 10_000_000:
                total = (total + max(group, 0)) * scale if total or group else scale
            else:
                total += max(group, 1) * scale
            group = 0
        else:
            return None
    return total + group


def words_to_amount(text: str) -> Decimal | None:
    """'Rupees Two Lakh Five Thousand and Fifty Paise Only' -> 205000.50.

    Returns None if any word is not understood, so that an unfamiliar phrasing
    is skipped instead of being reported as a mismatch.
    """
    cleaned = re.sub(r"[^a-z ]", " ", text.lower().replace("-", " "))
    tokens = [t for t in cleaned.split() if t not in {"rupees", "rupee", "inr", "rs", "only"}]
    paise = 0
    if "paise" in tokens:
        cut = tokens.index("paise")
        head = tokens[:cut]
        if "and" not in head:
            return None
        split = len(head) - 1 - head[::-1].index("and")
        value = _integer_from_words(head[split + 1:])
        if value is None:
            return None
        paise, tokens = value, head[:split]
    rupees = _integer_from_words([t for t in tokens if t != "and"])
    if rupees is None or not tokens:
        return None
    return (Decimal(rupees) + Decimal(paise) / 100).quantize(Decimal("0.01"))


def name_key(text: str) -> str:
    """Comparison form of a person or organisation name."""
    text = re.sub(r"\s+", " ", text).strip(" \t\n.,;:()'\"").casefold()
    return text.removeprefix("the ")


def gstin_is_valid(code: str) -> bool:
    """Check the 15th character of an Indian GSTIN against the first 14."""
    alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if len(code) != 15 or any(c not in alphabet for c in code):
        return False
    total = 0
    for i, char in enumerate(code[:14]):
        product = alphabet.index(char) * (1 + i % 2)
        total += product // 36 + product % 36
    return alphabet[(36 - total % 36) % 36] == code[14]
