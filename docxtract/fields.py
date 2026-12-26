"""Pick out the named fields of a bill: number, dates, totals, line items."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal

from . import rules
from .layout import caption
from .models import Document, Entity, Evidence, LineItem, Page
from .normalize import parse_amount

GSTIN = re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][0-9A-Z]{3}\b")
# bounded: an unbounded run makes hostile text quadratic
AMOUNT_IN_WORDS = re.compile(r"\b(?:Rupees|INR)[ \n][A-Za-z \n-]{1,200}?[ \n]Only\b")

SUBTOTAL_LABELS = re.compile(r"\bsub[ -]?total\b|\btaxable\b|\bbefore tax\b|^net$", re.I)
TAX_LABELS = re.compile(r"\b(?:cgst|sgst|igst|gst|vat|tax)\b", re.I)
TOTAL_LABELS = re.compile(r"^total$|\b(?:grand total|payable|balance due|amount due|amount received)\b", re.I)
DATE_LABELS = re.compile(r"\b(?:date|dated|held on|issued on)\b", re.I)
DUE_LABELS = re.compile(r"\b(?:due|pay by|settle)\b", re.I)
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
            label = caption(page, entity.start)
            if len(label) > 30:
                continue  # running text, not a caption
            if DUE_LABELS.search(label):
                facts.due_date = facts.due_date or entity
            elif DATE_LABELS.search(label):
                facts.invoice_date = facts.invoice_date or entity
        elif entity.type == "MONEY":
            _place_amount(facts, caption(page, entity.start), entity)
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
    if len(label) > 40:
        return  # an amount inside a sentence
    if SUBTOTAL_LABELS.search(label):
        facts.subtotal = facts.subtotal or amount
    elif TOTAL_LABELS.search(label):
        facts.total = amount  # the last total on the document is the final one
    elif re.match(r"(?:less:? )?discount", label, re.I):
        facts.discount = amount
    elif re.match(r"round(?:ed)?[ -]?off", label, re.I):
        if re.search(r"-\s*\D{0,4}$", entity.text):
            amount.value = -amount.value
        facts.round_off = amount
    elif TAX_LABELS.search(label):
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
    """Rows of an items table, recognised by their shape rather than by headings."""
    rows: list[Row] = []
    for page in pages:
        offset = 0
        for line in page.text.split("\n"):
            row = _parse_row(line)
            if row:
                rows.append(Row(*row, Evidence(page.number, offset, offset + len(line), line.replace("\t", "  "))))
            offset += len(line) + 1
    return rows


PRICE = r"[₹]?(?:\d{1,3}(?:,\d{2,3})+(?:\.\d{2})?|\d+\.\d{2})"


def _parse_row(line: str) -> tuple[Decimal, Decimal, Decimal] | None:
    """A row is columns ending in quantity, rate and amount, after a description."""
    if line.count("\t") < 2 or len(line) > 300:
        return None
    cells = [c for c in line.split() if c not in ("₹", "Rs.", "Rs", "INR")]
    if len(cells) < 4 or not any(c.isalpha() for c in cells[:-3]):
        return None
    if not (re.fullmatch(r"\d{1,6}(?:\.\d+)?", cells[-3]) and all(re.fullmatch(PRICE, c) for c in cells[-2:])):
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
