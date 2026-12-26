"""DocXtract review app.  Run:  streamlit run streamlit_app.py"""

from __future__ import annotations

import datetime as dt
import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from docxtract import export, ner, pipeline
from docxtract.checks import RULES, check_duplicates
from docxtract.loading import MAX_FILE_BYTES, MAX_PAGES
from docxtract.models import ENCRYPTED, ENTITY_TYPES, READABLE, Document
from docxtract.render import COLOURS, render_page

SAMPLES = Path(__file__).parent / "samples"
MAX_FILES = 20
STATUS_TEXT = {
    "ok": "Read", "partial": "Partial", "needs_ocr": "Scanned", "encrypted": "Locked",
    "unreadable": "Corrupt", "empty": "Empty", "not_pdf": "Not a PDF", "too_large": "Too large",
}

st.set_page_config(page_title="DocXtract", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Loading the spaCy model…")
def model():
    return ner.load_model()


@st.cache_data
def sample_files() -> list[tuple[str, bytes]]:
    return [(p.name, p.read_bytes()) for p in sorted(SAMPLES.glob("*.pdf"))]


def unique_names(files: list[tuple[str, bytes]]) -> list[tuple[str, bytes]]:
    """Two uploads may share a file name; keep both apart."""
    seen: dict[str, int] = {}
    out = []
    for name, data in files:
        seen[name] = seen.get(name, 0) + 1
        out.append((f"{name} ({seen[name]})" if seen[name] > 1 else name, data))
    return out


def process(files: list[tuple[str, bytes]], passwords: dict[str, str], as_of: dt.date) -> list[Document]:
    """Results are kept only in this browser session, never shared or written to disk."""
    cache = st.session_state.setdefault("results", {})
    docs = []
    bar = st.progress(0.0, text="Reading documents…") if len(files) > 1 else None
    for i, (name, data) in enumerate(files):
        key = (name, hashlib.sha256(data).hexdigest(), passwords.get(name, ""), as_of)
        if key not in cache:
            cache[key] = pipeline.analyze_one(name, data, as_of, model(), passwords.get(name, ""))
        docs.append(cache[key])
        if bar:
            bar.progress((i + 1) / len(files), text=f"Read {i + 1} of {len(files)}")
    if bar:
        bar.empty()
    # duplicate flags depend on the whole batch, so they are worked out afresh
    for doc in docs:
        doc.flags = [f for f in doc.flags if f.rule != "duplicate"]
    check_duplicates(docs)
    return docs


def remember_password(name: str) -> None:
    # Streamlit forgets a widget's value once the widget is no longer drawn,
    # so keep the password under a key of our own.
    st.session_state.setdefault("passwords", {})[name] = st.session_state[f"password-{name}"]


def overview(docs: list[Document]) -> None:
    table = pd.DataFrame([{
        "Document": d.name,
        "Status": STATUS_TEXT[d.status],
        "Flags": len(d.flags),
        "Type": d.doc_type if d.status in READABLE else "",
        "Vendor": d.fields.get("vendor", ""),
        "Number": d.fields.get("invoice_number", ""),
        "Total": d.fields.get("total", ""),
        "Entities": len(d.entities),
    } for d in docs])
    a, b, c = st.columns(3)
    a.metric("Documents", len(docs))
    b.metric("Need review", sum(bool(d.flags) or d.status != "ok" for d in docs))
    c.metric("Flags raised", sum(len(d.flags) for d in docs))
    st.dataframe(table, hide_index=True, width="stretch", height=38 + 35 * len(table))


def highlights(doc: Document, page: int, shown: list[str], flag_index: int | None) -> list:
    boxes = []
    for e in doc.entities:
        if e.page == page and e.type in shown:
            boxes += [(e.type, b) for b in doc.boxes(page, e.start, e.end)]
    flags = doc.flags if flag_index is None else [doc.flags[flag_index]]
    for flag in flags:
        for ev in flag.evidence:
            if ev.page == page:
                boxes += [("FLAG", b) for b in doc.boxes(page, ev.start, ev.end)]
    return boxes


def legend(shown: list[str]) -> str:
    chips = []
    for kind in [*shown, "FLAG"]:
        r, g, b = COLOURS[kind]
        chips.append(f"<span style='border:2px solid rgb({r},{g},{b});background:rgba({r},{g},{b},.2);"
                     f"border-radius:4px;padding:0 6px;margin-right:6px;font-size:0.8rem'>{kind}</span>")
    return "".join(chips)


def review(doc: Document, data: bytes, password: str) -> None:
    if doc.message:
        (st.warning if doc.status in READABLE else st.error)(doc.message)
    if doc.status not in READABLE:
        return

    left, right = st.columns([3, 2], gap="large")
    with right:
        st.subheader(f"Flags ({len(doc.flags)})")
        if not doc.flags:
            st.success("No problems found by the checks. This is not proof the document is genuine.")
        for flag in doc.flags:
            box = st.error if flag.severity == "error" else st.warning
            box(f"**{RULES[flag.rule]}**")
            st.text(flag.message)
        focus = None
        if len(doc.flags) > 1:
            focus = st.selectbox(
                "Highlight evidence for", [None, *range(len(doc.flags))], key=f"focus-{doc.name}",
                format_func=lambda i: "All flags" if i is None else f"{i + 1}. {RULES[doc.flags[i].rule]}")
        if doc.fields:
            st.subheader("Fields")
            st.dataframe(pd.DataFrame(doc.fields.items(), columns=["Field", "Value"]),
                         hide_index=True, width="stretch")

    with left:
        shown = st.multiselect("Highlight", ENTITY_TYPES, default=list(ENTITY_TYPES), key=f"types-{doc.name}")
        numbers = [p.number for p in doc.pages]
        start = numbers[0]
        if focus is not None and doc.flags[focus].evidence:
            start = doc.flags[focus].evidence[0].page
        page = start
        if len(numbers) > 1:
            page = st.selectbox("Page", numbers, index=numbers.index(start), key=f"page-{doc.name}-{focus}")
        st.html(legend(shown))
        try:
            st.image(render_page(data, page, highlights(doc, page, shown, focus), password), width="stretch")
        except Exception:
            st.info("This page could not be drawn, but its text was read; see the tables below.")

    entity_tab, item_tab, text_tab = st.tabs(["Entities", "Line items", "Extracted text"])
    with entity_tab:
        st.dataframe(pd.DataFrame(
            [{"Page": e.page, "Type": e.type, "Text": e.text, "Value": e.value, "Found by": e.source}
             for e in doc.entities], columns=["Page", "Type", "Text", "Value", "Found by"]),
            hide_index=True, width="stretch")
    with item_tab:
        if doc.line_items:
            st.dataframe(pd.DataFrame([vars(i) for i in doc.line_items]), hide_index=True, width="stretch")
        else:
            st.caption("No items table was recognised.")
    with text_tab:
        st.code("\n\n".join(p.text for p in doc.pages), language=None, wrap_lines=True)


def main() -> None:
    st.title("DocXtract")
    st.caption("Extract names, organisations, dates and amounts from PDFs, and flag entries that look "
               "incomplete or inconsistent.")
    st.warning("Demo tool: **do not upload sensitive or personal documents.** Files are processed in memory "
               "and are not saved by this app, but they are sent to the server that hosts it.")

    with st.sidebar:
        st.header("Documents")
        uploads = st.file_uploader(
            "Upload PDFs", type=["pdf"], accept_multiple_files=True,
            help=f"Up to {MAX_FILES} files, {MAX_FILE_BYTES // 1_048_576} MB each, first {MAX_PAGES} pages.")
        use_samples = st.toggle("Use synthetic sample documents", value=False,
                                help="Invented documents, including some broken and awkward PDFs. "
                                     "The locked one opens with the password docxtract.")
        as_of = st.date_input("Flag documents dated after", value=dt.date.today())
        st.caption("Scanned PDFs are detected but not read (no OCR).")

    files = [(u.name, u.getvalue()) for u in uploads or []]
    if use_samples:
        files += sample_files()
    if not files:
        st.info("Upload one or more PDFs in the sidebar, or switch on the sample documents.")
        return
    if len(files) > MAX_FILES:
        st.warning(f"Only the first {MAX_FILES} files are processed.")
        files = files[:MAX_FILES]
    files = unique_names(files)

    stored = st.session_state.get("passwords", {})
    passwords = {name: stored.get(name, "") for name, _ in files}
    docs = process(files, passwords, as_of)

    st.header("Overview")
    overview(docs)
    stem = f"docxtract-{dt.date.today():%Y%m%d}"
    a, b, c = st.columns(3)
    a.download_button("Entities (CSV)", export.entities_csv(docs).encode("utf-8-sig"), f"{stem}-entities.csv",
                      "text/csv", width="stretch")
    b.download_button("Flags (CSV)", export.flags_csv(docs).encode("utf-8-sig"), f"{stem}-flags.csv",
                      "text/csv", width="stretch")
    c.download_button("Everything (JSON)", export.to_json(docs), f"{stem}.json", "application/json",
                      width="stretch")

    st.header("Review")
    # The labels stay fixed: if they changed (say after unlocking a file), Streamlit
    # would treat this as a new widget and jump back to the first document.
    names = [name for name, _ in files]
    index = st.selectbox("Document", range(len(docs)), format_func=names.__getitem__, key="document")
    doc, (name, data) = docs[index], files[index]
    if doc.status == ENCRYPTED:
        st.text_input("PDF password", type="password", key=f"password-{name}",
                      on_change=remember_password, args=(name,))
    review(doc, data, passwords[name])


main()
