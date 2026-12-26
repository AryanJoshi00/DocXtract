import io

import pytest
from conftest import ROOT
from pypdf import PdfReader, PdfWriter
from reportlab.pdfgen import canvas

from docxtract import loading
from docxtract.loading import load_pdf
from docxtract.render import render_page

SAMPLES = ROOT / "samples"


def pdf_of(pages, text="Invoice"):
    buffer = io.BytesIO()
    sheet = canvas.Canvas(buffer)
    for _ in range(pages):
        if text:
            sheet.drawString(50, 700, text)
        sheet.showPage()
    sheet.save()
    return buffer.getvalue()


@pytest.mark.parametrize("sample, status", [
    ("01_clean_invoice.pdf", "ok"),
    ("09_scanned_image_only.pdf", "needs_ocr"),
    ("10_password_protected.pdf", "encrypted"),
    ("11_corrupt.pdf", "unreadable"),
    ("12_empty.pdf", "empty"),
])
def test_sample_statuses(sample, status):
    doc = load_pdf(sample, (SAMPLES / sample).read_bytes())
    assert doc.status == status
    assert status == "ok" or doc.message


def test_password():
    data = (SAMPLES / "10_password_protected.pdf").read_bytes()
    assert load_pdf("x", data, "wrong").status == "encrypted"
    assert load_pdf("x", data, "docxtract").status == "ok"


def test_not_a_pdf():
    assert load_pdf("x.pdf", b"just some text").status == "not_pdf"


def test_blank_pages_count_as_empty():
    assert load_pdf("x", pdf_of(2, text="")).status == "empty"


def test_file_size_limit():
    data = b"%PDF-1.7\n" + b"0" * loading.MAX_FILE_BYTES
    assert load_pdf("x", data).status == "too_large"


def test_long_documents_are_cut_off_with_a_notice():
    doc = load_pdf("x", pdf_of(loading.MAX_PAGES + 5))
    assert doc.status == "partial"
    assert len(doc.pages) == loading.MAX_PAGES
    assert str(loading.MAX_PAGES + 5) in doc.message


def test_image_page_inside_a_text_document_is_reported():
    writer = PdfWriter()
    for name in ("01_clean_invoice.pdf", "09_scanned_image_only.pdf"):
        writer.add_page(PdfReader(SAMPLES / name).pages[0])
    buffer = io.BytesIO()
    writer.write(buffer)
    doc = load_pdf("x", buffer.getvalue())
    assert doc.status == "partial"
    assert "images" in doc.message


@pytest.mark.parametrize("junk", [b"%PDF-1.7\n", b"%PDF-1.4\ngarbage" * 50, b"%PDF-1.7\n\x00\xff" * 100])
def test_garbage_never_raises(junk):
    assert load_pdf("x", junk).status in ("unreadable", "empty")


def test_truncation_at_any_point_never_raises():
    data = (SAMPLES / "01_clean_invoice.pdf").read_bytes()
    for length in range(5, len(data), len(data) // 40):
        load_pdf("x", data[:length])


def test_render_with_highlights():
    data = (SAMPLES / "01_clean_invoice.pdf").read_bytes()
    image = render_page(data, 1, [("MONEY", (50, 50, 90, 60)), ("FLAG", (50, 80, 90, 90))])
    assert image.width > 500


def test_huge_page_is_rendered_small_enough():
    buffer = io.BytesIO()
    sheet = canvas.Canvas(buffer, pagesize=(14400, 14400))
    sheet.drawString(50, 700, "big")
    sheet.save()
    image = render_page(buffer.getvalue(), 1, [])
    assert image.width * image.height <= 4_500_000
