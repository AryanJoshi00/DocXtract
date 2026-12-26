"""Measure extraction and flagging against the synthetic labelled documents.

    python -m docxtract.evaluate                  # print tables
    python -m docxtract.evaluate --write          # also save docs/results.json and .md
    python -m docxtract.evaluate --check          # fail if results drift from the saved ones
    python -m docxtract.evaluate --errors dev     # list every mistake on one split
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from collections import Counter
from pathlib import Path

from . import ner, pipeline
from .checks import RULES
from .models import ENTITY_TYPES, Document
from .normalize import name_key

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "synthetic"
RESULTS = ROOT / "docs" / "results.json"
SPLITS = ("dev", "dev_b", "test_seen", "test_fresh")


def key(kind: str, value: str) -> str:
    if kind in ("ORG", "PERSON"):
        return name_key(value)
    return value.casefold()


def scores(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3),
            "support": tp + fn, "tp": tp, "fp": fp, "fn": fn}


def load_split(split: str) -> tuple[dict, list[tuple[str, bytes]]]:
    labels = json.loads((DATA / split / "labels.json").read_text(encoding="utf-8"))
    files = [(d["file"], (DATA / split / d["file"]).read_bytes()) for d in labels["documents"]]
    return labels, files


def entity_scores(labels: dict, predicted: dict[str, list], errors: list[str]) -> dict:
    counts = {kind: Counter() for kind in ENTITY_TYPES}
    for truth in labels["documents"]:
        name = truth["file"]
        for kind in ENTITY_TYPES:
            gold = Counter(key(kind, e["value"]) for e in truth["entities"] if e["type"] == kind)
            found = Counter(key(kind, e.value) for e in predicted[name] if e.type == kind)
            hit = gold & found
            counts[kind].update(tp=sum(hit.values()), fp=sum((found - gold).values()), fn=sum((gold - found).values()))
            errors += [f"{name} {kind} false positive: {v!r}" for v in (found - gold).elements()]
            errors += [f"{name} {kind} missed: {v!r}" for v in (gold - found).elements()]
    result = {kind: scores(c["tp"], c["fp"], c["fn"]) for kind, c in counts.items()}
    total = sum(counts.values(), Counter())
    result["micro"] = scores(total["tp"], total["fp"], total["fn"])
    return result


def flag_scores(labels: dict, docs: dict[str, Document], errors: list[str]) -> dict:
    """A rule is right or wrong once per document."""
    counts = {rule: Counter() for rule in RULES}
    any_flag = Counter()
    for truth in labels["documents"]:
        gold, found = set(truth["flags"]), {f.rule for f in docs[truth["file"]].flags}
        for rule in RULES:
            if rule in gold and rule in found:
                counts[rule]["tp"] += 1
            elif rule in found:
                counts[rule]["fp"] += 1
                errors.append(f"{truth['file']} flag false positive: {rule}")
            elif rule in gold:
                counts[rule]["fn"] += 1
                errors.append(f"{truth['file']} flag missed: {rule}")
        any_flag.update(tp=bool(gold and found), fp=bool(found and not gold), fn=bool(gold and not found))
    result = {rule: scores(c["tp"], c["fp"], c["fn"]) for rule, c in counts.items()}
    total = sum(counts.values(), Counter())
    result["micro"] = scores(total["tp"], total["fp"], total["fn"])
    result["document_needs_review"] = scores(any_flag["tp"], any_flag["fp"], any_flag["fn"])
    return result


def field_scores(labels: dict, docs: dict[str, Document]) -> dict:
    """Share of bills where each field was read exactly (including 'absent')."""
    right, total = Counter(), Counter()
    for truth in labels["documents"]:
        for name, expected in truth["fields"].items():
            found = docs[truth["file"]].fields.get(name)
            total[name] += 1
            if expected is None:
                right[name] += found is None
            else:
                right[name] += found is not None and key("ORG" if name == "vendor" else "", expected) == key(
                    "ORG" if name == "vendor" else "", found)
    return {n: {"accuracy": round(right[n] / total[n], 3), "correct": right[n], "total": total[n]} for n in total}


def evaluate_split(split: str, nlp, errors: list[str]) -> dict:
    labels, files = load_split(split)
    as_of = dt.date.fromisoformat(labels["as_of"])
    docs = {d.name: d for d in pipeline.analyze(files, as_of=as_of, nlp=nlp)}
    baseline = {name: [e for page in doc.pages for e in ner.raw_entities(page, nlp)] for name, doc in docs.items()}
    return {
        "documents": len(files),
        "entities": entity_scores(labels, {n: d.entities for n, d in docs.items()}, errors),
        "spacy_only": entity_scores(labels, baseline, []),
        "flags": flag_scores(labels, docs, errors),
        "fields": field_scores(labels, docs),
    }


def _prf(s: dict) -> str:
    return f"{s['precision']:.2f} / {s['recall']:.2f} / **{s['f1']:.2f}**"


def markdown(results: dict) -> str:
    splits = results["splits"]
    names = list(splits)
    out = [f"Model: `{results['model']}`. Synthetic documents only. "
           + ", ".join(f"{n}: {splits[n]['documents']} documents" for n in names) + ".", ""]

    out += ["### Entity extraction (precision / recall / F1)", "",
            "| Entity | " + " | ".join(f"{n} hybrid | {n} spaCy only" for n in names) + " |",
            "|---" * (1 + 2 * len(names)) + "|"]
    for kind in (*ENTITY_TYPES, "micro"):
        cells = []
        for n in names:
            for system in ("entities", "spacy_only"):
                s = splits[n][system][kind]
                missing = system == "spacy_only" and kind == "INVOICE_NO"
                cells.append("not supported" if missing else _prf(s))
        out.append(f"| {kind} | " + " | ".join(cells) + " |")

    out += ["", "### Flag rules (precision / recall / F1, number of positive documents)", "",
            "| Rule | " + " | ".join(names) + " |", "|---" * (1 + len(names)) + "|"]
    for rule in (*RULES, "micro", "document_needs_review"):
        cells = []
        for n in names:
            s = splits[n]["flags"][rule]
            cells.append(f"{_prf(s)} (n={s['support']})")
        out.append(f"| {rule} | " + " | ".join(cells) + " |")

    out += ["", "### Field accuracy on bills", "", "| Field | " + " | ".join(names) + " |",
            "|---" * (1 + len(names)) + "|"]
    for name in splits[names[0]]["fields"]:
        found = [splits[n]["fields"][name] for n in names]
        cells = [f"{s['accuracy']:.3f} ({s['correct']}/{s['total']})" for s in found]
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def drift(old: dict, new: dict, path: str = "") -> list[str]:
    """Scores that moved by more than a hair since they were saved."""
    moved = []
    for k, value in new.items():
        where = f"{path}/{k}"
        if isinstance(value, dict):
            moved += drift(old.get(k, {}), value, where)
        elif k in ("precision", "recall", "f1", "accuracy") and abs(value - old.get(k, -1)) > 0.005:
            moved.append(f"{where}: saved {old.get(k)} now {value}")
    return moved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", nargs="+", default=list(SPLITS))
    parser.add_argument("--model", default=ner.DEFAULT_MODEL)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--errors", metavar="SPLIT")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    nlp = ner.load_model(args.model)
    if args.errors:
        errors: list[str] = []
        evaluate_split(args.errors, nlp, errors)
        print("\n".join(errors) or "no errors")
        return 0

    results = {"model": args.model, "splits": {s: evaluate_split(s, nlp, []) for s in args.splits}}
    print(markdown(results))
    if args.write:
        RESULTS.parent.mkdir(exist_ok=True)
        RESULTS.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")
        RESULTS.with_suffix(".md").write_text(markdown(results), encoding="utf-8", newline="\n")
    if args.check:
        moved = drift(json.loads(RESULTS.read_text(encoding="utf-8")), results)
        if moved:
            print("Results differ from docs/results.json:\n" + "\n".join(moved))
            return 1
        print("Results match docs/results.json.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
