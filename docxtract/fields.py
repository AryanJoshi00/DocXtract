"""Pick out the named fields of a bill: number, dates, totals, line items."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal

from . import rules
from .models import Document, Entity, Evidence, LineItem, Page
from .normalize import parse_amount

GSTIN = re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][0-9A-Z]{3}\b")
# bounded: an unbounded run makes hostile text quadratic
AMOUNT_IN_WORDS = re.compile(r"\b(?:Rupees|INR)[ \n][A-Za-z \n-]{1,200}?[ \n]Only\b")

TOTAL_LABELS = re.compile(r"(?:grand total|total|amount received)", re.I)
SUBTOTAL_LABELS = re.compile(r"sub[ -]?total", re.I)
TAX_LABELS = re.compile(r"(?:cgst|sgst|igst|gst|vat|tax)\b(?!in)[^\n]*", re.I)
DATE_LABELS = re.compile(r"(?:invoice date|receipt date|date)", re.I)
DUE_LABELS = re.compile(r"\b(?:due|pay by)\b", re.I)
RATE = re.compile(r"(\d+(?:\.\d+)?)\s*%")


@dataclass
class Amount:
    value: Decimal
    evidence: Evidence
    label: str = ""


@dataclass
class Row:
    quantity: Decimal
    rate: Decimal
    amount: Decimal
    evidence: Evidence


@dataclass
class Facts:
    """Parsed values that the checks reason about, each with its location."""

    invoice_number: Entity | None = None
    invoice_date: Entity | None = None
    due_date: Entity | None = None
    vendor: Entity | None = None
    subtotal: Amount | None = None
    total: Amount | None = None
    discount: Amount | None = None
    round_off: Amount | None = None
    taxes: list[Amount] = field(default_factory=list)
    rows: list[Row] = field(default_factory=list)
    words: Evidence | None = None
    gstins: list[Evidence] = field(default_factory=list)


def evidence(entity: Entity) -> Evidence:
    return Evidence(entity.page, entity.start, entity.end, entity.text)


def label_before(page: Page, start: int) -> str:
    """The caption printed to the left of a value on the same line."""
    line_start = max(page.text.rfind("\n", 0, start) + 1, start - 200)
    cells = [c.strip(" :\t-") for c in page.text[line_start:start].split("\t")]
    cells = [c for c in cells if c]
    return cells[-1] if cells else ""


def document_type(pages: list[Page]) -> str:
    head = "\n".join(pages[0].text.split("\n")[:8]).lower() if pages else ""
    if re.search(r"\breceipt\b", head):
        return "receipt"
    if re.search(r"\binvoice\b", head):
        return "invoice"
    return "other"


def collect(doc: Document) -> Facts:
    facts = Facts()
    pages = {p.number: p for p in doc.pages}
    for entity in sorted(doc.entities, key=lambda e: (e.page, e.start)):
        page = pages[entity.page]
        if entity.type == "INVOICE_NO":
            facts.invoice_number = facts.invoice_number or entity
        elif entity.type == "DATE":
            label = label_before(page, entity.start)
            if DUE_LABELS.search(label):
                facts.due_date = facts.due_date or entity
            elif DATE_LABELS.fullmatch(label):
                facts.invoice_date = facts.invoice_date or entity
        elif entity.type == "MONEY":
            _place_amount(facts, label_before(page, entity.start), entity)
    facts.vendor = _vendor(doc)
    facts.rows = line_items(doc.pages)
    for page in doc.pages:
        match = AMOUNT_IN_WORDS.search(page.text)
        if match and facts.words is None:
            facts.words = Evidence(page.number, match.start(), match.end(), match.group(0).replace("\n", " "))
        facts.gstins += [Evidence(page.number, m.start(), m.end(), m.group(0)) for m in GSTIN.finditer(page.text)]
    return facts


def _place_amount(facts: Facts, label: str, entity: Entity) -> None:
    amount = Amount(Decimal(entity.value), evidence(entity), label)
    if SUBTOTAL_LABELS.fullmatch(label):
        facts.subtotal = facts.subtotal or amount
    elif TOTAL_LABELS.fullmatch(label):
        facts.total = amount  # the last total on the document is the final one
    elif re.match(r"(?:less:? )?discount", label, re.I):
        facts.discount = amount
    elif re.match(r"round(?:ed)?[ -]?off", label, re.I):
        if re.search(r"-\s*\D{0,4}$", entity.text):
            amount.value = -amount.value
        facts.round_off = amount
    elif TAX_LABELS.match(label):
        facts.taxes.append(amount)


def _vendor(doc: Document) -> Entity | None:
    organisations = [e for e in sorted(doc.entities, key=lambda e: (e.page, e.start)) if e.type == "ORG"]
    for entity in organisations:
        page = doc.pages[0]
        line_start = max(0, entity.start - 10)
        if entity.page == page.number and page.text[line_start:entity.start].endswith("From: "):
            return entity
    if doc.pages and doc.pages[0].number == 1:
        span = rules.letterhead(doc.pages[0])
        if span:
            for entity in organisations:
                if entity.page == 1 and entity.start < span[1] and entity.end > span[0]:
                    return entity
    return None


def line_items(pages: list[Page]) -> list[Row]:
    """Rows of the items table: everything between its header and the subtotal."""
    rows: list[Row] = []
    inside = False
    for page in pages:
        offset = 0
        for line in page.text.split("\n"):
            lower = line.lower()
            if re.search(r"\b(?:qty|quantity)\b", lower) and "amount" in lower:
                inside = True
            elif re.match(r"(?:sub[ -]?total|total|grand total)\b", lower):
                inside = False
            elif inside:
                row = _parse_row(line)
                if row:
                    rows.append(Row(*row, Evidence(page.number, offset, offset + len(line), line.replace("\t", "  "))))
            offset += len(line) + 1
    return rows


def _parse_row(line: str) -> tuple[Decimal, Decimal, Decimal] | None:
    """The last three cells of a row are quantity, rate and amount."""
    cells = [c for c in line.split() if c not in ("₹", "Rs.", "Rs", "INR")]
    if len(cells) < 4 or not all(re.fullmatch(r"[₹]?[\d,]+(?:\.\d+)?", c) for c in cells[-3:]):
        return None
    quantity, rate, amount = (parse_amount(c) for c in cells[-3:])
    if quantity is None or rate is None or amount is None:
        return None
    return quantity, rate, amount


def describe(facts: Facts, pages: list[Page]) -> tuple[dict[str, str], list[LineItem]]:
    """The human-readable field summary shown in the app and exports."""
    values = {
        "invoice_number": facts.invoice_number and facts.invoice_number.value,
        "invoice_date": facts.invoice_date and facts.invoice_date.value,
        "due_date": facts.due_date and facts.due_date.value,
        "vendor": facts.vendor and facts.vendor.value,
        "subtotal": facts.subtotal and str(facts.subtotal.value),
        "tax": str(sum((t.value for t in facts.taxes), Decimal(0))) if facts.taxes else None,
        "total": facts.total and str(facts.total.value),
        "amount_in_words": facts.words and facts.words.text,
    }
    text = {p.number: p.text for p in pages}
    items = []
    for row in facts.rows:
        cells = text[row.evidence.page][row.evidence.start:row.evidence.end].split()
        description = " ".join(c for c in cells[:-3] if not c.replace(".", "").isdigit())
        items.append(LineItem(description, str(row.quantity.normalize()), str(row.rate), str(row.amount)))
    return {k: v for k, v in values.items() if v}, items
