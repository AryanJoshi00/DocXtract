"""Plain data objects passed between the pipeline stages."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from itertools import islice

BBox = tuple[float, float, float, float]  # x0, top, x1, bottom in PDF points

ENTITY_TYPES = ("PERSON", "ORG", "DATE", "MONEY", "INVOICE_NO")

# Document status values
OK = "ok"
PARTIAL = "partial"          # read, but some pages could not be used
NEEDS_OCR = "needs_ocr"      # image-only / scanned
ENCRYPTED = "encrypted"      # password missing or wrong
UNREADABLE = "unreadable"    # corrupt or not parseable
EMPTY = "empty"
NOT_PDF = "not_pdf"
TOO_LARGE = "too_large"

READABLE = (OK, PARTIAL)


@dataclass
class Word:
    start: int   # character offsets into Page.text
    end: int
    bbox: BBox


@dataclass
class Page:
    number: int  # 1-based
    text: str    # lines joined by "\n", wide column gaps written as "\t"
    words: list[Word] = field(default_factory=list)

    def boxes(self, start: int, end: int) -> list[BBox]:
        """Boxes covering the characters [start, end), one per printed line."""
        lines: list[list[float]] = []
        first = bisect_right(self.words, start, key=lambda w: w.end)  # words are in text order
        for word in islice(self.words, first, None):
            if word.start >= end:
                break
            x0, top, x1, bottom = word.bbox
            last = lines[-1] if lines else None
            if last and abs(last[1] - top) < 3:
                last[0], last[2] = min(last[0], x0), max(last[2], x1)
                last[3] = max(last[3], bottom)
            else:
                lines.append([x0, top, x1, bottom])
        return [tuple(b) for b in lines]


@dataclass
class Entity:
    type: str
    text: str
    value: str   # normalised form: ISO date, 2-decimal amount, trimmed name
    page: int
    start: int
    end: int
    source: str  # "rule" or "spacy"
    valid: bool = True  # False for dates that do not exist


@dataclass
class Evidence:
    page: int
    start: int
    end: int
    text: str


@dataclass
class Flag:
    rule: str
    severity: str  # "error" or "warning"
    message: str
    evidence: list[Evidence] = field(default_factory=list)


@dataclass
class LineItem:
    description: str
    quantity: str
    rate: str
    amount: str


@dataclass
class Document:
    name: str
    status: str
    message: str = ""
    page_count: int = 0
    pages: list[Page] = field(default_factory=list)
    doc_type: str = "unknown"
    entities: list[Entity] = field(default_factory=list)
    fields: dict[str, str] = field(default_factory=dict)
    line_items: list[LineItem] = field(default_factory=list)
    flags: list[Flag] = field(default_factory=list)

    def boxes(self, page: int, start: int, end: int) -> list[BBox]:
        for p in self.pages:
            if p.number == page:
                return p.boxes(start, end)
        return []
