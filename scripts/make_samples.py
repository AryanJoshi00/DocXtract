"""Create the SYNTHETIC sample PDFs in samples/, including awkward ones.

Run:  python scripts/make_samples.py
"""

from __future__ import annotations

import io
import random
import sys
from pathlib import Path

import pypdfium2 as pdfium
from pypdf import PdfReader, PdfWriter
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

sys.path.insert(0, str(Path(__file__).parent))
import generate_dataset as g  # noqa: E402

OUT = g.ROOT / "samples"
PASSWORD = "docxtract"  # for the encrypted sample only; documented in the README


def bill(name: str, template, style: str, defect: str, seed: int, number: str) -> None:
    rng = random.Random(seed)
    data = g.make_bill(rng, g.POOLS["dev"], number, style, defect)
    sheet = g.Sheet(OUT / name)
    template(sheet, data)
    sheet.save()


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for old in OUT.glob("*.pdf"):
        old.unlink()

    bill("01_clean_invoice.pdf", g.t_classic, "slash", "none", 5, "INV-2026-0142")
    bill("02_wrong_total.pdf", g.t_classic, "dash", "total_mismatch", 8, "INV-2026-0177")
    bill("03_due_before_issue.pdf", g.t_compact, "long", "date_order", 12, "NC/26-27/031")
    bill("04_words_differ.pdf", g.t_compact, "mon", "words_mismatch", 21, "QX/26-27/204")
    bill("05_bad_date_receipt.pdf", g.t_receipt, "slash", "invalid_date", 33, "RCPT-00417")
    bill("06_missing_number.pdf", g.t_compact, "slash", "missing_number", 41, "unused")
    bill("07_resubmitted_copy_of_01.pdf", g.t_classic, "slash", "none", 5, "INV-2026-0142")

    sheet = g.Sheet(OUT / "08_engagement_letter.pdf")
    g.dev_letter(sheet, random.Random(52), g.POOLS["dev"], "long", "none", long=False)
    sheet.save()

    clean = (OUT / "01_clean_invoice.pdf").read_bytes()

    # image-only: the page is rendered to a picture, so there is no text layer
    picture = pdfium.PdfDocument(clean)[0].render(scale=1.2).to_pil().convert("L")
    scan = canvas.Canvas(str(OUT / "09_scanned_image_only.pdf"), pagesize=A4, invariant=1)
    scan.drawImage(ImageReader(picture), 0, 0, *A4)
    scan.save()

    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(clean)))
    writer.encrypt(PASSWORD, algorithm="AES-256")
    with open(OUT / "10_password_protected.pdf", "wb") as handle:
        writer.write(handle)

    (OUT / "11_corrupt.pdf").write_bytes(clean[:900])
    (OUT / "12_empty.pdf").write_bytes(b"")

    print(f"wrote {len(list(OUT.glob('*.pdf')))} files to {OUT}")


if __name__ == "__main__":
    main()
