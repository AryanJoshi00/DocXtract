import datetime as dt
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import generate_dataset as generator  # noqa: E402

from docxtract import ner, pipeline  # noqa: E402

AS_OF = dt.date(2026, 12, 31)


@pytest.fixture(scope="session")
def nlp():
    return ner.load_model()


@pytest.fixture
def make_pdf(tmp_path):
    """Build one synthetic bill with a chosen defect and return its bytes."""

    def build(defect="none", template="classic", seed=7, number="INV-2026-0001", name="doc.pdf"):
        render, styles = generator.BILL_TEMPLATES[template]
        rng = random.Random(seed)
        bill = generator.make_bill(rng, generator.POOLS["dev"], number, styles[0], defect)
        if template == "receipt":
            bill.due = None
        sheet = generator.Sheet(tmp_path / name)
        render(sheet, bill)
        sheet.save()
        return (tmp_path / name).read_bytes()

    return build


@pytest.fixture
def analyze(nlp):
    def run(data, name="doc.pdf", password=""):
        return pipeline.analyze_one(name, data, AS_OF, nlp, password)

    return run
