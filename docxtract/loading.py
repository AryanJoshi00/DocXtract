"""Turn PDF bytes into text with word positions, without ever raising."""

from __future__ import annotations

import io
import logging
import threading

import pdfplumber
from pdfminer.pdfdocument import PDFEncryptionError, PDFPasswordIncorrect

from . import models
from .models import Document, Page, Word

log = logging.getLogger(__name__)

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_PAGES = 30
MAX_CHARS = 200_000

# pdfium and pdfminer keep shared state; Streamlit runs sessions in threads.
PDF_LOCK = threading.Lock()


def load_pdf(name: str, data: bytes, password: str = "") -> Document:
    """Read a PDF. Problems are reported through Document.status, not exceptions."""
    if not data:
        return Document(name, models.EMPTY, "The file is empty (0 bytes).")
    if len(data) > MAX_FILE_BYTES:
        return Document(
            name, models.TOO_LARGE,
            f"The file is {len(data) / 1_048_576:.1f} MB; the limit is {MAX_FILE_BYTES // 1_048_576} MB.",
        )
    if b"%PDF-" not in data[:1024]:
        return Document(name, models.NOT_PDF, "This is not a PDF file.")
    try:
        with PDF_LOCK:
            return _read(name, data, password)
    except Exception as error:  # a malformed file can raise almost anything
        if _is_password_error(error):
            hint = "The password is wrong." if password else "Enter its password to read it."
            return Document(name, models.ENCRYPTED, f"This PDF is password protected. {hint}")
        log.info("Could not read a PDF: %s", type(error).__name__)
        return Document(name, models.UNREADABLE, "The PDF could not be read; it may be corrupt or truncated.")


def _is_password_error(error: BaseException) -> bool:
    for item in (error, error.__cause__, error.__context__, *error.args):
        if isinstance(item, (PDFPasswordIncorrect, PDFEncryptionError)):
            return True
    return False


def _read(name: str, data: bytes, password: str) -> Document:
    pages: list[Page] = []
    image_pages: list[int] = []
    blank_pages: list[int] = []
    failed_pages: list[int] = []
    chars = 0
    truncated = False
    with pdfplumber.open(io.BytesIO(data), password=password) as pdf:
        total = len(pdf.pages)
        for number, raw in enumerate(pdf.pages[:MAX_PAGES], 1):
            try:
                page = _read_page(raw, number)
                if not page.text.strip():
                    (image_pages if raw.images else blank_pages).append(number)
                    continue
            except Exception as error:
                log.info("Could not read page %d: %s", number, type(error).__name__)
                failed_pages.append(number)
                continue
            finally:
                raw.close()
            if chars + len(page.text) > MAX_CHARS:
                truncated = True
                break
            chars += len(page.text)
            pages.append(page)

    if total == 0:
        return Document(name, models.UNREADABLE, "No pages could be read; the file may be corrupt.")

    notes = []
    if total > MAX_PAGES:
        notes.append(f"Only the first {MAX_PAGES} of {total} pages were processed.")
    if truncated:
        notes.append(f"Text was cut off after {MAX_CHARS:,} characters.")
    if image_pages:
        notes.append(f"Page(s) {_join(image_pages)} are images with no text layer (OCR is not supported).")
    if failed_pages:
        notes.append(f"Page(s) {_join(failed_pages)} could not be read.")

    if not pages:
        if image_pages:
            return Document(
                name, models.NEEDS_OCR,
                "This looks like a scanned or image-only PDF. It has no text layer and OCR is not supported.",
                page_count=total,
            )
        if failed_pages:
            return Document(name, models.UNREADABLE, "None of the pages could be read.", page_count=total)
        if truncated:
            return Document(name, models.TOO_LARGE, "The first page holds too much text to process.", page_count=total)
        return Document(name, models.EMPTY, "No text was found in this PDF.", page_count=total)

    if any("(cid:" in p.text for p in pages):
        notes.append("Some characters could not be decoded because a font has no text mapping.")
    status = models.PARTIAL if notes else models.OK
    return Document(name, status, " ".join(notes), page_count=total, pages=pages)


def _join(numbers: list[int]) -> str:
    shown = ", ".join(str(n) for n in numbers[:8])
    return shown + (", ..." if len(numbers) > 8 else "")


def _read_page(raw, number: int) -> Page:
    """Rebuild reading order as lines, keeping the position of every word.

    Words separated by a wide gap (a new column) get a tab between them, and a
    paragraph wrapped over several lines is joined back with spaces so names are
    not cut in half.
    """
    words = raw.extract_words(x_tolerance=1.5, y_tolerance=2)
    words.sort(key=lambda w: (w["top"], w["x0"]))
    lines: list[list[dict]] = []
    for word in words:
        if lines and abs(word["top"] - lines[-1][0]["top"]) <= 3:
            lines[-1].append(word)
        else:
            lines.append([word])

    text: list[str] = []
    located: list[Word] = []
    offset = 0
    previous: list[dict] | None = None
    previous_single = False
    for line in lines:
        line.sort(key=lambda w: w["x0"])
        if previous is not None:
            text.append(" " if previous_single and _wraps(previous, line, raw.width) else "\n")
            offset += 1
        single = True
        for i, word in enumerate(line):
            if i:
                gap = word["x0"] - line[i - 1]["x1"]
                height = word["bottom"] - word["top"]
                wide = gap > max(12.0, 1.5 * height)
                single = single and not wide
                text.append("\t" if wide else " ")
                offset += 1
            content = word["text"]
            located.append(Word(offset, offset + len(content),
                                (word["x0"], word["top"], word["x1"], word["bottom"])))
            text.append(content)
            offset += len(content)
        previous, previous_single = line, single
    return Page(number, "".join(text), located)


def _wraps(previous: list[dict], line: list[dict], page_width: float) -> bool:
    height = previous[0]["bottom"] - previous[0]["top"]
    return (
        previous[-1]["x1"] > 0.75 * page_width
        and abs(line[0]["x0"] - previous[0]["x0"]) < 2
        and line[0]["top"] - previous[0]["top"] < 1.9 * height
    )
