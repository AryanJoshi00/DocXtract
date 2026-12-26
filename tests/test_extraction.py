import time

import pytest

from docxtract import fields, pipeline, rules
from docxtract.models import Document, Page, Word


def page(text):
    words, offset = [], 0
    for token in text.replace("\n", " ").replace("\t", " ").split(" "):
        words.append(Word(offset, offset + len(token), (offset, 0, offset + len(token), 10)))
        offset += len(token) + 1
    return Page(1, text, words)


def found(finder, text):
    return [e.text for e in finder(page(text))]


def test_money_needs_a_currency_or_two_decimals():
    text = "Paid ₹ 1,500.00 and Rs. 200 plus 3,400.50; qty 12, PIN 400056, 18%, v2.5"
    assert found(rules.money, text) == ["₹ 1,500.00", "Rs. 200", "3,400.50"]


def test_invoice_number_needs_a_label_and_a_digit():
    assert found(rules.invoice_numbers, "Invoice No: NC/26-27/042") == ["NC/26-27/042"]
    assert found(rules.invoice_numbers, "Invoice Number: pending") == []
    assert found(rules.invoice_numbers, "GSTIN 27ZZZZA1234B1Z5") == []


@pytest.mark.parametrize("template", ["bill_of_sale", "service_memo"])
def test_captions_above_and_beside_values(make_pdf, analyze, template):
    doc = analyze(make_pdf(template=template, number="B-48213" if template == "bill_of_sale" else "SM/4821/B"))
    assert {"invoice_number", "invoice_date", "due_date", "vendor", "total"} <= set(doc.fields)
    assert doc.doc_type == "invoice"
    assert doc.flags == []


def test_names_from_suffixes_titles_and_labels():
    entities = rules.parties(page("Acme Widgets Pvt Ltd\nBill To:\nBlue Harbour\nAttention: Meera D'Souza"))
    assert ("ORG", "Acme Widgets Pvt Ltd") in [(e.type, e.text) for e in entities]
    assert ("ORG", "Blue Harbour") in [(e.type, e.text) for e in entities]
    assert ("PERSON", "Meera D'Souza") in [(e.type, e.text) for e in entities]


def test_entities_never_overlap():
    doc = Document("x", "ok", pages=[page("Invoice No: INV-2026-0042 dated 05/03/2026 for ₹ 10.00")])
    pipeline.extract(doc, lambda text: type("D", (), {"ents": []})())
    spans = [(e.start, e.end) for e in doc.entities]
    assert spans == sorted(spans)
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:], strict=False))


def test_hostile_text_does_not_hang(nlp):
    for text in ("Rupees " * 20_000, "Regards\nA" + "a" * 100_000 + "1", "1.00 " * 20_000):
        doc = Document("x", "ok", pages=[page(text)])
        started = time.perf_counter()
        pipeline.extract(doc, nlp)
        fields.collect(doc)
        assert time.perf_counter() - started < 30


def test_fields_and_line_items(make_pdf, analyze):
    doc = analyze(make_pdf())
    assert doc.doc_type == "invoice"
    assert doc.fields["invoice_number"] == "INV-2026-0001"
    assert {"invoice_date", "due_date", "vendor", "subtotal", "tax", "total"} <= set(doc.fields)
    assert doc.line_items
    assert {e.type for e in doc.entities} == {"ORG", "PERSON", "DATE", "MONEY", "INVOICE_NO"}
    assert all(doc.boxes(e.page, e.start, e.end) for e in doc.entities)
    assert fields.document_type(doc.pages) == "invoice"
