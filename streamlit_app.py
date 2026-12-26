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
# What people read on screen; exports keep the codes.
TYPE_NAMES = {"PERSON": "Person", "ORG": "Organisation", "DATE": "Date", "MONEY": "Amount",
              "INVOICE_NO": "Invoice number"}
FIELD_NAMES = {
    "invoice_number": "Invoice number", "invoice_date": "Invoice date", "due_date": "Due date",
    "vendor": "Vendor", "subtotal": "Subtotal", "tax": "Tax", "total": "Total",
    "amount_in_words": "Amount in words",
}

st.set_page_config(page_title="DocXtract", page_icon=":material/description:", layout="wide")


def style() -> None:
    """The few things the theme file cannot express: page width, line length and highlight keys."""
    keys = "".join(
        f'[data-testid="stButtonGroup"] button:nth-of-type({i})::before '
        f'{{background: rgb{COLOURS[kind]};}}' for i, kind in enumerate(ENTITY_TYPES, 1))
    st.html(f"""<style>
    [data-testid="stMainBlockContainer"] {{max-width: 78rem; margin-inline: auto; padding-top: 3.5rem;}}
    @media (min-width: 640px) {{  /* the wide layout's 5rem gutters clip the overview table at 1280 */
        [data-testid="stMainBlockContainer"] {{padding-inline: 2.5rem;}}}}
    [data-testid="stCaptionContainer"] {{opacity: 0.75;}}  /* the default 0.6 falls short of 4.5:1 */
    [data-testid="stMain"] [data-testid="stCaptionContainer"] p {{max-width: 75ch;}}
    [data-testid="stMain"] [data-testid="stAlertContainer"] {{max-width: 46rem;}}
    [data-testid="stMetricValue"], [data-testid="stDataFrame"] {{font-variant-numeric: tabular-nums;}}
    [data-testid="stButtonGroup"] button::before {{
        content: ""; width: 0.65rem; height: 0.65rem; margin-right: 0.4rem; border-radius: 2px; flex: none;}}
    [data-testid="stButtonGroup"] > div {{flex-wrap: wrap;}}
    {keys}
    </style>""")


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
        "Type": d.doc_type.capitalize() if d.status in READABLE else "",
        "Vendor": d.fields.get("vendor", ""),
        "Number": d.fields.get("invoice_number", ""),
        "Total": d.fields.get("total", ""),
        "Entities": len(d.entities),
    } for d in docs])
    with st.container(horizontal=True, gap="large"):
        st.metric("Documents", len(docs), width="content")
        st.metric("Need review", sum(bool(d.flags) or d.status != "ok" for d in docs), width="content")
        st.metric("Flags raised", sum(len(d.flags) for d in docs), width="content")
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
            colour = "red" if flag.severity == "error" else "orange"
            with st.container(border=True):
                st.markdown(f":{colour}[**{RULES[flag.rule]}**]")
                st.text(flag.message)  # plain text: the message quotes the document
        focus = None
        if len(doc.flags) > 1:
            focus = st.selectbox(
                "Highlight evidence for", [None, *range(len(doc.flags))], key=f"focus-{doc.name}",
                format_func=lambda i: "All flags" if i is None else f"{i + 1}. {RULES[doc.flags[i].rule]}")
        if doc.fields:
            st.subheader("Fields")
            rows = [(FIELD_NAMES.get(key, key), value) for key, value in doc.fields.items()]
            st.dataframe(pd.DataFrame(rows, columns=["Field", "Value"]),
                         hide_index=True, width="stretch")

    with left:
        picked = st.pills("Highlight", ENTITY_TYPES, selection_mode="multi", default=list(ENTITY_TYPES),
                          format_func=TYPE_NAMES.get, key=f"types-{doc.name}")
        shown = [kind for kind in ENTITY_TYPES if kind in picked]
        numbers = [p.number for p in doc.pages]
        start = numbers[0]
        if focus is not None and doc.flags[focus].evidence:
            start = doc.flags[focus].evidence[0].page
        page = start
        if len(numbers) > 1:
            page = st.selectbox("Page", numbers, index=numbers.index(start), key=f"page-{doc.name}-{focus}")
        st.caption("Evidence for a flag is outlined in red.")
        try:
            st.image(render_page(data, page, highlights(doc, page, shown, focus), password), width="stretch")
        except Exception:
            st.info("This page could not be drawn, but its text was read; see the tables below.")

    entity_tab, item_tab, text_tab = st.tabs(["Entities", "Line items", "Extracted text"])
    with entity_tab:
        st.dataframe(pd.DataFrame(
            [{"Page": e.page, "Type": TYPE_NAMES[e.type], "Text": e.text, "Value": e.value, "Found by": e.source}
             for e in doc.entities], columns=["Page", "Type", "Text", "Value", "Found by"]),
            hide_index=True, width="stretch")
    with item_tab:
        if doc.line_items:
            items = pd.DataFrame([vars(i) for i in doc.line_items])
            st.dataframe(items.rename(columns=str.capitalize), hide_index=True, width="stretch")
        else:
            st.caption("No items table was recognised.")
    with text_tab:
        st.code("\n\n".join(p.text for p in doc.pages), language=None, wrap_lines=True)


def show_samples() -> None:
    st.session_state["samples"] = True


def main() -> None:
    style()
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
        use_samples = st.toggle("Use synthetic sample documents", key="samples",
                                help="Invented documents, including some broken and awkward PDFs. "
                                     "The locked one opens with the password docxtract.")
        as_of = st.date_input("Flag documents dated after", value=dt.date.today())
        st.caption("Scanned PDFs are detected but not read (no OCR).")

    files = [(u.name, u.getvalue()) for u in uploads or []]
    if use_samples:
        files += sample_files()
    if not files:
        st.info("Upload one or more PDFs in the sidebar, or switch on the sample documents.")
        st.button("Open the sample documents", type="primary", on_click=show_samples)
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
    with st.container(horizontal=True):
        st.download_button("Entities (CSV)", export.entities_csv(docs).encode("utf-8-sig"),
                           f"{stem}-entities.csv", "text/csv")
        st.download_button("Flags (CSV)", export.flags_csv(docs).encode("utf-8-sig"), f"{stem}-flags.csv",
                           "text/csv")
        st.download_button("Everything (JSON)", export.to_json(docs), f"{stem}.json", "application/json")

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
