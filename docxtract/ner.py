"""spaCy named-entity recognition, with filters for invoice-style noise."""

from __future__ import annotations

import os
import re
from functools import lru_cache

import spacy

from .models import Entity, Page
from .normalize import find_dates, parse_amount

DEFAULT_MODEL = os.environ.get("DOCXTRACT_MODEL", "en_core_web_sm")

# Words that are never part of a person or organisation name on these documents
NOT_A_NAME = re.compile(
    r"\b(?:invoice|receipt|total|subtotal|amount|date|due|payment|gstin|gst|cgst|sgst|igst|hsn|qty|"
    r"quantity|rate|price|rupees|only|subject|attention|attn|bill|description|signatory|mode|towards|"
    r"inr|lakh|crore|thousand|hundred|consignee|proprietor|reference)\b",
    re.I,
)


@lru_cache(maxsize=2)
def load_model(name: str = DEFAULT_MODEL):
    return spacy.load(name, exclude=["parser", "tagger", "lemmatizer", "attribute_ruler"])


def _is_table_row(line: str) -> bool:
    return sum(bool(re.fullmatch(r"[₹]?[\d,.]+", cell)) for cell in line.split()) >= 2


def names(page: Page, nlp) -> list[Entity]:
    """PERSON and ORG entities that survive the noise filters."""
    found = []
    for ent in nlp(page.text.replace("\t", "\n")).ents:
        if ent.label_ not in ("PERSON", "ORG"):
            continue
        # an entity must not run across lines or columns
        piece = ent.text.split("\n")[0].strip(" .,;:()-")
        if len(piece) < 3 or not piece[0].isupper() or any(c.isdigit() for c in piece):
            continue
        if NOT_A_NAME.search(piece) or (ent.label_ == "PERSON" and len(piece.split()) < 2):
            continue
        start = page.text.find(piece, ent.start_char)
        line_start = max(page.text.rfind("\n", 0, start) + 1, start - 200)
        line_end = page.text.find("\n", start, start + 200)
        if _is_table_row(page.text[line_start:line_end if line_end >= 0 else start + 200]):
            continue
        found.append(Entity(ent.label_, piece, piece, page.number, start, start + len(piece), "spacy"))
    return found


def raw_entities(page: Page, nlp) -> list[Entity]:
    """spaCy on its own: the baseline that the hybrid pipeline is compared with.

    Only the clean-up needed for a fair comparison is applied: DATE and MONEY
    are converted to the same normal form as the labels, and ones that are not
    a calendar date or a figure are dropped.
    """
    found = []
    for ent in nlp(page.text.replace("\t", "\n")).ents:
        if ent.label_ in ("PERSON", "ORG"):
            found.append(Entity(ent.label_, ent.text, ent.text, page.number,
                                ent.start_char, ent.end_char, "spacy"))
        elif ent.label_ == "DATE":
            for _, _, value, valid in find_dates(ent.text):
                found.append(Entity("DATE", ent.text, value, page.number,
                                    ent.start_char, ent.end_char, "spacy", valid))
        elif ent.label_ == "MONEY":
            amount = parse_amount(ent.text)
            if amount is not None:
                found.append(Entity("MONEY", ent.text, str(amount), page.number,
                                    ent.start_char, ent.end_char, "spacy"))
    return found
