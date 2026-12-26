import json

import pytest
from conftest import AS_OF, ROOT

from docxtract import pipeline
from docxtract.loading import load_pdf


@pytest.mark.parametrize("template", ["classic", "compact"])
@pytest.mark.parametrize("defect, rule", [
    ("none", None),
    ("total_mismatch", "total_mismatch"),
    ("line_item_mismatch", "line_item_mismatch"),
    ("tax_mismatch", "tax_mismatch"),
    ("words_mismatch", "words_mismatch"),
    ("missing_number", "missing_field"),
    ("missing_date", "missing_field"),
    ("missing_total", "missing_field"),
    ("invalid_date", "invalid_date"),
    ("date_order", "date_order"),
    ("future_date", "future_date"),
    ("invalid_gstin", "invalid_gstin"),
])
def test_each_defect_raises_exactly_its_flag(make_pdf, analyze, template, defect, rule):
    doc = analyze(make_pdf(defect, template))
    assert [f.rule for f in doc.flags] == ([rule] if rule else [])
    for flag in doc.flags:
        assert flag.message
        if rule != "missing_field":
            assert flag.evidence, "a flag should point at what caused it"


def test_resubmitted_invoice_is_flagged_on_both_copies(make_pdf, nlp):
    first, again = make_pdf(name="a.pdf"), make_pdf(name="b.pdf")
    other = make_pdf(seed=9, number="INV-2026-0002", name="c.pdf")
    docs = pipeline.analyze([("a.pdf", first), ("b.pdf", again), ("c.pdf", other)], as_of=AS_OF, nlp=nlp)
    assert [[f.rule for f in d.flags] for d in docs] == [["duplicate"], ["duplicate"], []]
    assert "b.pdf" in docs[0].flags[0].message


def test_same_number_from_another_issuer_is_not_a_duplicate(make_pdf, nlp):
    files = [("a.pdf", make_pdf(name="a.pdf")), ("b.pdf", make_pdf(seed=99, name="b.pdf"))]
    assert all(not d.flags for d in pipeline.analyze(files, as_of=AS_OF, nlp=nlp))


def test_every_labelled_defect_is_visible_on_the_page():
    """A label nobody could detect from the page would make the scores wrong."""
    for split in sorted((ROOT / "data" / "synthetic").iterdir()):
        for doc in json.loads((split / "labels.json").read_text(encoding="utf-8"))["documents"]:
            if "words_mismatch" in doc["flags"]:
                text = "".join(load_pdf(doc["file"], (split / doc["file"]).read_bytes()).pages[0].text)
                assert "Only" in text, f"{split.name}/{doc['file']}"
