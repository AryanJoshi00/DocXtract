"""Rules that flag incomplete, inconsistent or suspicious documents."""

from __future__ import annotations

import datetime as dt
import re
from collections import defaultdict
from decimal import Decimal

from .fields import RATE, Facts, evidence
from .models import READABLE, Document, Evidence, Flag
from .normalize import gstin_is_valid, name_key, words_to_amount

TOLERANCE = Decimal("1.00")  # allows ordinary rounding to the rupee

RULES = {
    "missing_field": "A required field was not found",
    "invalid_date": "A date that does not exist",
    "date_order": "Due date is before the invoice date",
    "future_date": "Document is dated in the future",
    "line_item_mismatch": "Quantity × rate differs from the line amount",
    "total_mismatch": "Totals do not add up",
    "tax_mismatch": "Tax differs from the stated rate",
    "words_mismatch": "Amount in words differs from the figure",
    "invalid_gstin": "GSTIN check digit is wrong",
    "duplicate": "Same document submitted more than once",
}

REQUIRED = {
    "invoice": ("invoice_number", "invoice_date", "vendor", "total"),
    "receipt": ("invoice_number", "invoice_date", "vendor", "total"),
}
FIELD_NAMES = {"invoice_number": "invoice or receipt number", "invoice_date": "document date",
               "vendor": "issuer name", "total": "total amount"}


def check_document(doc: Document, facts: Facts, as_of: dt.date) -> list[Flag]:
    """Every single-document rule."""
    flags: list[Flag] = []
    _missing(doc, facts, flags)
    _dates(doc, facts, as_of, flags)
    _arithmetic(facts, flags)
    _words(facts, flags)
    for code in facts.gstins:
        if not gstin_is_valid(code.text):
            flags.append(Flag("invalid_gstin", "warning",
                              f"GSTIN {code.text} fails its check digit; it may be mistyped or made up.", [code]))
    return flags


def _missing(doc: Document, facts: Facts, flags: list[Flag]) -> None:
    for name in REQUIRED.get(doc.doc_type, ()):
        if getattr(facts, name) is None:
            message = f"No {FIELD_NAMES[name]} found on this {doc.doc_type}."
            if doc.status != "ok":
                message += " Some pages could not be read, so check them by hand."
            flags.append(Flag("missing_field", "warning", message))


def _dates(doc: Document, facts: Facts, as_of: dt.date, flags: list[Flag]) -> None:
    for entity in doc.entities:
        if entity.type == "DATE" and not entity.valid:
            flags.append(Flag("invalid_date", "error", f"{entity.text} is not a real calendar date.",
                              [evidence(entity)]))
    issued, due = facts.invoice_date, facts.due_date
    if issued and issued.valid:
        if due and due.valid and due.value < issued.value:
            flags.append(Flag("date_order", "error",
                              f"Due date {due.text} is before the invoice date {issued.text}.",
                              [evidence(issued), evidence(due)]))
        if dt.date.fromisoformat(issued.value) > as_of:
            flags.append(Flag("future_date", "warning",
                              f"Dated {issued.text}, which is after {as_of:%d %b %Y}.", [evidence(issued)]))


def _arithmetic(facts: Facts, flags: list[Flag]) -> None:
    for row in facts.rows:
        expected = row.quantity * row.rate
        if abs(expected - row.amount) > TOLERANCE:
            flags.append(Flag("line_item_mismatch", "error",
                              f"{row.quantity.normalize():f} × {row.rate} = {expected:.2f}, "
                              f"but the line shows {row.amount}.", [row.evidence]))

    subtotal, total = facts.subtotal, facts.total
    if subtotal and facts.rows:
        added = sum((r.amount for r in facts.rows), Decimal(0))
        if abs(added - subtotal.value) > TOLERANCE:
            flags.append(Flag("total_mismatch", "error",
                              f"Line amounts add up to {added:.2f}, but the subtotal says {subtotal.value}.",
                              [subtotal.evidence]))
    tax = sum((t.value for t in facts.taxes), Decimal(0))
    if subtotal and total:
        expected = subtotal.value + tax
        if facts.discount:
            expected -= facts.discount.value
        if facts.round_off:
            expected += facts.round_off.value
        if abs(expected - total.value) > TOLERANCE:
            flags.append(Flag("total_mismatch", "error",
                              f"Subtotal and tax come to {expected:.2f}, but the total says {total.value}.",
                              [subtotal.evidence, *[t.evidence for t in facts.taxes], total.evidence]))
    if subtotal and facts.taxes:
        rates = [RATE.search(t.label) for t in facts.taxes]
        if all(rates):
            rate = sum(Decimal(m.group(1)) for m in rates)
            expected = (subtotal.value - (facts.discount.value if facts.discount else 0)) * rate / 100
            if abs(expected - tax) > TOLERANCE:
                flags.append(Flag("tax_mismatch", "error",
                                  f"{rate}% of the subtotal is {expected:.2f}, but tax shown is {tax:.2f}.",
                                  [t.evidence for t in facts.taxes]))


def _words(facts: Facts, flags: list[Flag]) -> None:
    if not (facts.words and facts.total):
        return
    spoken = words_to_amount(facts.words.text)
    if spoken is not None and abs(spoken - facts.total.value) > TOLERANCE:
        flags.append(Flag("words_mismatch", "error",
                          f"The words say {spoken}, but the figure says {facts.total.value}.",
                          [facts.words, facts.total.evidence]))


def check_duplicates(docs: list[Document]) -> None:
    """Flag documents that repeat another one in the same batch."""
    by_text: dict[str, list[Document]] = defaultdict(list)
    by_number: dict[tuple[str, str], list[Document]] = defaultdict(list)
    for doc in docs:
        if doc.status not in READABLE:
            continue
        by_text[re.sub(r"\s+", " ", " ".join(p.text for p in doc.pages))].append(doc)
        number, vendor = doc.fields.get("invoice_number"), doc.fields.get("vendor")
        if number and vendor:
            by_number[(number.casefold(), name_key(vendor))].append(doc)

    reasons: dict[int, tuple[Document, list[str]]] = {}
    groups = [(g, "has the same content as") for g in by_text.values()]
    groups += [(g, "has the same number and issuer as") for g in by_number.values()]
    for group, reason in groups:
        if len(group) < 2:
            continue
        for doc in group:
            if id(doc) not in reasons:
                others = ", ".join(d.name for d in group if d is not doc)
                reasons[id(doc)] = (doc, [f"This document {reason} {others}."])

    for doc, messages in reasons.values():
        entity = next((e for e in doc.entities if e.type == "INVOICE_NO"), None)
        where: list[Evidence] = [evidence(entity)] if entity else []
        doc.flags.append(Flag("duplicate", "warning", messages[0], where))
