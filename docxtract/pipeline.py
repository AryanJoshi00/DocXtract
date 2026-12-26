"""Load, extract and check a batch of PDFs."""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable

from . import checks, fields, ner, rules
from .loading import load_pdf
from .models import READABLE, Document


def extract(doc: Document, nlp) -> None:
    """Fill doc.entities. Rules claim text first; spaCy adds names they missed."""
    entities = []
    for page in doc.pages:
        for finder in (rules.invoice_numbers, rules.dates, rules.money, rules.parties):
            for entity in finder(page):
                rules.add(entities, entity)
    # mark repeats of rule-found names first, so spaCy cannot relabel them
    rules.repeat_mentions(entities, doc.pages)
    for page in doc.pages:
        for entity in ner.names(page, nlp):
            rules.add(entities, entity)
    rules.repeat_mentions(entities, doc.pages)
    doc.entities = entities


def analyze_one(name: str, data: bytes, as_of: dt.date, nlp, password: str = "") -> Document:
    doc = load_pdf(name, data, password)
    if doc.status not in READABLE:
        return doc
    doc.doc_type = fields.document_type(doc.pages)
    extract(doc, nlp)
    facts = fields.collect(doc)
    if doc.doc_type == "other" and facts.rows:
        doc.doc_type = "invoice"  # an items table makes it a bill, whatever it is titled
    doc.fields, doc.line_items = fields.describe(facts, doc.pages)
    doc.flags = checks.check_document(doc, facts, as_of)
    return doc


def analyze(files: Iterable[tuple[str, bytes]], as_of: dt.date | None = None, nlp=None,
            passwords: dict[str, str] | None = None) -> list[Document]:
    """Process several (name, bytes) pairs, including the cross-document checks."""
    as_of = as_of or dt.date.today()
    nlp = nlp or ner.load_model()
    passwords = passwords or {}
    docs = [analyze_one(name, data, as_of, nlp, passwords.get(name, "")) for name, data in files]
    checks.check_duplicates(docs)
    return docs
