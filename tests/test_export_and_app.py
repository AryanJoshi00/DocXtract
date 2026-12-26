import csv
import io
import json

from conftest import ROOT
from streamlit.testing.v1 import AppTest

from docxtract import export
from docxtract.models import Document, Entity, Evidence, Flag


def sample_doc():
    return Document(
        "=cmd.pdf", "ok",
        entities=[Entity("ORG", '=HYPERLINK("x")', '=HYPERLINK("x")', 1, 0, 5, "rule")],
        flags=[Flag("invalid_date", "error", "@bad", [Evidence(1, 0, 5, "31/02/2026")])],
    )


def test_csv_cells_cannot_start_a_formula():
    for text in (export.entities_csv([sample_doc()]), export.flags_csv([sample_doc()])):
        rows = list(csv.reader(io.StringIO(text)))
        assert len(rows) == 2
        assert not any(cell.startswith(("=", "+", "-", "@")) for cell in rows[1])


def test_json_round_trip():
    payload = json.loads(export.to_json([sample_doc()]))
    assert payload[0]["document"] == "=cmd.pdf"
    assert payload[0]["flags"][0]["evidence"][0]["text"] == "31/02/2026"


def test_app_runs_with_sample_documents():
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=120)
    app.run()
    assert not app.exception
    assert "do not upload sensitive" in app.warning[0].value

    app.sidebar.toggle[0].set_value(True).run()
    assert not app.exception
    assert app.metric[0].value == "12"

    for index in range(12):  # open every sample, including the broken ones
        app.selectbox(key="document").set_value(index).run()
        assert not app.exception, index

    app.selectbox(key="document").set_value(9).run()
    app.text_input[0].set_value("docxtract").run()
    assert not app.exception
    assert app.selectbox(key="document").value == 9
    assert not app.text_input, "the unlocked file should stay unlocked"


def test_empty_screen_offers_the_samples():
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=120)
    app.run()
    app.button[0].click().run()
    assert not app.exception
    assert app.metric[0].value == "12"
    assert app.sidebar.toggle[0].value
