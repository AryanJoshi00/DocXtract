"""Pattern and layout rules for entities that a general NER model misses.

The label vocabulary here ("Bill To", "Invoice No", ...) was taken from the
development documents (the dev set and, for v2, the former unseen set); see the
README section on evaluation.
"""

from __future__ import annotations

import re
from bisect import bisect_right

from .layout import cells, heading_above
from .models import Entity, Page
from .normalize import find_dates, parse_amount

CURRENCY = r"(?:₹|\bRs\.?|\bINR\b|\bUSD\b|US\$|\$|€|£|\bEUR\b|\bGBP\b)"
NUMBER = r"(?:\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d{1,2})?"
MONEY_PATTERNS = [
    re.compile(rf"{CURRENCY}[ ]?-?{NUMBER}(?![\d%])(?:[ ]?(?:lakhs?|lac|crores?)\b)?(?:[ ]?/-)?", re.I),
    re.compile(rf"(?<![\w.,/-]){NUMBER}[ ]?/-"),
    # no currency sign: only figures printed with exactly two decimals
    re.compile(r"(?<![\w.,/-])(?:\d{1,3}(?:,\d{2,3})+|\d+)\.\d{2}(?![\w%]|[.,/-]\d)"),
]

IDENTIFIER = r"(?=[A-Z0-9/_-]*\d)[A-Z0-9][A-Z0-9/_-]*[A-Z0-9]"
INVOICE_NUMBER = re.compile(
    r"\b(?:(?:invoice|receipt|bill)[ \t]*(?:no\b\.?|number\b|ref(?:erence)?\b\.?|#)"
    r"|ref(?:erence)?\b\.?[ \t]*(?:no\b\.?|number\b|#|(?=:)))"
    rf"[ \t]*[:\-]?[ \t]*(?P<id>{IDENTIFIER})",
    re.I,
)
# the same captions when they head a column, with the number printed underneath
NUMBER_HEADING = re.compile(r"(?:invoice|receipt|bill|ref(?:erence)?)(?: ?(?:no\.?|number|#))?", re.I)

SUFFIX = (r"(?:Pvt\.? Ltd\.?|Private Limited|Limited|Ltd\.?|LLP|Inc\.?|Enterprises|Traders|"
          r"Solutions|Industries)")
ORG_WITH_SUFFIX = re.compile(rf"\b(?:[A-Z][\w&'-]*[ ]){{1,5}}?{SUFFIX}(?![\w-])")
LEADING_NOISE = re.compile(r"^(?:(?:For|From|To|The|M/s\.?|Dear|This|That|With|And|By|At|Of)[ ])+")

# one way only to match each word ("D'Souza" included), so no backtracking blow-up
NAME_WORD = r"[A-Z](?:[a-z]{0,20}'[A-Z])?[a-z]{1,30}"
NAME = rf"{NAME_WORD}(?:[ ]{NAME_WORD}){{0,3}}"
TITLED_PERSON = re.compile(rf"\b(?:Mr|Ms|Mrs|Dr|Shri|Smt)\b\.?[ ](?P<name>{NAME})")
PERSON_LABEL = re.compile(
    r"\b(?:(?:attention|attn|customer contact|contact person|authori[sz]ed signatory|queries|approved)"
    r"[ \t]*:|(?:prepared|received|signed|recorded|approved|checked|verified) by\b[ \t]*:?)"
    r"[ \t]*(?P<name>[^\t\n:,(]+)",
    re.I,
)
# "Present: A, B, C" on minutes
ATTENDEES = re.compile(r"(?:^|\n)(?:present|attendees)[ \t]*:[ \t]*(?P<names>[^\t\n]{1,300})", re.I)
# the person signing underneath "For <company>"
SIGNATORY_BELOW = re.compile(rf"(?:^|\n)For [^\t\n]{{2,70}}\n(?P<name>{NAME})(?=\n|$)")
SIGN_OFF = re.compile(rf"(?:Yours (?:sincerely|faithfully|truly)|Regards),?\n(?P<name>{NAME})(?=\n|$)")

ORG_INLINE_LABEL = re.compile(
    r"(?:^|[\n\t])(?:From|To|Received from|Bill To|Consignee|For)\b:?[ ](?P<name>[^\t\n:]+)")
ORG_BLOCK_LABEL = re.compile(
    r"(?:^|[\n\t])(?:(?:Bill To|Billed To|Ship To)[ ]?:|Raised to:?)[ ]?\n(?P<name>[^\t\n:]+)")

MAX_REPEATED_NAMES = 200
TITLE_WORDS = {"tax", "invoice", "payment", "receipt", "original", "duplicate", "copy", "cash", "credit"}
# a heading that names the kind of document is not the name of who issued it
DOCUMENT_TITLE = re.compile(r"\b(?:invoice|receipt|bill of|memo|minutes|meeting|order|statement|quotation)\b", re.I)


def looks_like_name(text: str) -> bool:
    words = text.split()
    return (
        0 < len(words) <= 7
        and 2 < len(text) <= 70
        and text[0].isupper()
        and not any(c.isdigit() for c in text)
        and not all(w.lower() in TITLE_WORDS for w in words)
    )


def _entity(kind: str, page: Page, start: int, end: int, value: str, valid: bool = True) -> Entity:
    return Entity(kind, page.text[start:end], value, page.number, start, end, "rule", valid)


def _position(entity: Entity) -> tuple[int, int]:
    return entity.page, entity.start


def add(found: list[Entity], new: Entity) -> None:
    """Keep the first entity claimed for any stretch of text.

    `found` stays sorted and free of overlaps, so only the two neighbours of the
    insertion point can collide with the new entity.
    """
    at = bisect_right(found, _position(new), key=_position)
    for other in found[max(at - 1, 0):at + 1]:
        if other.page == new.page and new.start < other.end and new.end > other.start:
            return
    found.insert(at, new)


def dates(page: Page) -> list[Entity]:
    return [_entity("DATE", page, s, e, value, valid) for s, e, value, valid in find_dates(page.text)]


def money(page: Page) -> list[Entity]:
    found: list[Entity] = []
    for pattern in MONEY_PATTERNS:
        for match in pattern.finditer(page.text):
            amount = parse_amount(match.group(0))
            if amount is not None:
                add(found, _entity("MONEY", page, match.start(), match.end(), str(amount)))
    return found


def invoice_numbers(page: Page) -> list[Entity]:
    found: list[Entity] = []
    for m in INVOICE_NUMBER.finditer(page.text):
        add(found, _entity("INVOICE_NO", page, m.start("id"), m.end("id"), m.group("id")))
    offset = 0
    for line in page.text.split("\n"):
        if len(line) <= 200:
            for start, end in cells(page, offset, offset + len(line)):
                text = page.text[start:end]
                if (re.fullmatch(IDENTIFIER, text) and len(text) > 2 and not find_dates(text)
                        and NUMBER_HEADING.fullmatch(heading_above(page, start))):
                    add(found, _entity("INVOICE_NO", page, start, end, text))
        offset += len(line) + 1
    return found


def _named(found: list[Entity], kind: str, page: Page, start: int, end: int) -> None:
    text = page.text[start:end]
    noise = LEADING_NOISE.match(text)
    if noise:
        start += noise.end()
        text = page.text[start:end]
    text = text.rstrip(" .,;")
    if looks_like_name(text):
        add(found, _entity(kind, page, start, start + len(text), text))


def letterhead(page: Page) -> tuple[int, int] | None:
    """Span of the issuer name printed at the top of the first page."""
    offset = 0
    for line in page.text.split("\n")[:4]:
        segment = line.split("\t")[0]
        if ":" not in segment and looks_like_name(segment) and not DOCUMENT_TITLE.search(segment):
            return offset, offset + len(segment)
        offset += len(line) + 1
    return None


def parties(page: Page) -> list[Entity]:
    """Organisation and person names found by suffixes, titles and labels."""
    found: list[Entity] = []
    for match in TITLED_PERSON.finditer(page.text):
        _named(found, "PERSON", page, match.start("name"), match.end("name"))
    for match in PERSON_LABEL.finditer(page.text):
        _named(found, "PERSON", page, match.start("name"), match.end("name"))
    for match in SIGN_OFF.finditer(page.text):
        _named(found, "PERSON", page, match.start("name"), match.end("name"))
    for match in ATTENDEES.finditer(page.text):
        for name in re.finditer(NAME, match.group("names")):
            offset = match.start("names")
            _named(found, "PERSON", page, offset + name.start(), offset + name.end())
    for match in ORG_WITH_SUFFIX.finditer(page.text):
        _named(found, "ORG", page, match.start(), match.end())
    for match in SIGNATORY_BELOW.finditer(page.text):
        _named(found, "PERSON", page, match.start("name"), match.end("name"))
    for pattern in (ORG_INLINE_LABEL, ORG_BLOCK_LABEL):
        for match in pattern.finditer(page.text):
            _named(found, "ORG", page, match.start("name"), match.end("name"))
    if page.number == 1:
        span = letterhead(page)
        if span:
            _named(found, "ORG", page, *span)
    return found


def repeat_mentions(entities: list[Entity], pages: list[Page]) -> None:
    """Once a name is known, mark its other appearances in the document too."""
    known = {(e.type, e.text) for e in entities if e.type in ("ORG", "PERSON")}
    for kind, text in sorted(known, key=lambda item: (-len(item[1]), item))[:MAX_REPEATED_NAMES]:
        pattern = re.compile(rf"(?<!\w){re.escape(text)}(?!\w)")
        for page in pages:
            for match in pattern.finditer(page.text):
                add(entities, _entity(kind, page, match.start(), match.end(), text))
