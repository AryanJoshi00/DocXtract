"""CSV and JSON export of results."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import asdict

from .models import Document


def _safe_cell(value) -> str:
    """Stop spreadsheet programs running document text as a formula."""
    text = str(value)
    if text.startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + text
    return text


def _csv(header: list[str], rows: list[list]) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(header)
    writer.writerows([_safe_cell(c) for c in row] for row in rows)
    return out.getvalue()


def entities_csv(docs: list[Document]) -> str:
    rows = [[d.name, e.page, e.type, e.text, e.value, "yes" if e.valid else "no", e.source]
            for d in docs for e in d.entities]
    return _csv(["document", "page", "type", "text", "value", "valid", "found_by"], rows)


def flags_csv(docs: list[Document]) -> str:
    rows = []
    for d in docs:
        if d.message:
            rows.append([d.name, d.status, "warning", d.message, ""])
        rows += [[d.name, f.rule, f.severity, f.message,
                  " | ".join(f"p{e.page}: {e.text}" for e in f.evidence)] for f in d.flags]
    return _csv(["document", "rule", "severity", "reason", "evidence"], rows)


def to_json(docs: list[Document]) -> str:
    payload = []
    for d in docs:
        payload.append({
            "document": d.name,
            "status": d.status,
            "message": d.message,
            "page_count": d.page_count,
            "document_type": d.doc_type,
            "fields": d.fields,
            "line_items": [asdict(i) for i in d.line_items],
            "entities": [{"type": e.type, "text": e.text, "value": e.value, "page": e.page,
                          "valid": e.valid, "found_by": e.source} for e in d.entities],
            "flags": [asdict(f) for f in d.flags],
        })
    return json.dumps(payload, indent=2, ensure_ascii=False)
