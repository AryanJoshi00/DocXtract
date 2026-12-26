"""Find the caption that belongs to a value, wherever the layout puts it."""

from __future__ import annotations

import re

from .models import Page

MAX_CAPTION = 40
PERCENTAGE = re.compile(r"\d+(?:\.\d+)?\s*%")


def is_caption(text: str) -> bool:
    """A short cell of words. "CGST @ 9%" counts; "INV-0042" does not."""
    return 0 < len(text) <= MAX_CAPTION and not any(c.isdigit() for c in PERCENTAGE.sub("", text))


def cells(page: Page, line_start: int, line_end: int) -> list[tuple[int, int]]:
    """(start, end) of each column of one line."""
    spans, offset = [], line_start
    for cell in page.text[line_start:line_end].split("\t"):
        spans.append((offset, offset + len(cell)))
        offset += len(cell) + 1
    return spans


def caption(page: Page, start: int) -> str:
    """The words that say what the value at `start` is.

    In order: text before it in the same cell ("Date: ..."), the cell to its
    left ("Total    500.00"), then the heading directly above it in a row of
    column headings.
    """
    line_start = max(page.text.rfind("\n", 0, start) + 1, start - 200)
    before = [c.strip(" :-") for c in page.text[line_start:start].split("\t")]
    if before[-1]:
        return before[-1]
    left = [c for c in before if c]
    if left and is_caption(left[-1]):
        return left[-1]
    return heading_above(page, start)


def heading_above(page: Page, start: int) -> str:
    end_of_previous = page.text.rfind("\n", max(0, start - 400), start)
    if end_of_previous <= 0:
        return ""
    previous_start = page.text.rfind("\n", max(0, end_of_previous - 300), end_of_previous) + 1
    own = page.boxes(start, start + 1)
    if not own:
        return ""
    x0, top, x1, bottom = own[0]
    for cell_start, cell_end in cells(page, previous_start, end_of_previous):
        text = page.text[cell_start:cell_end].strip(" :-")
        if not is_caption(text):
            continue
        for left, above_top, right, _ in page.boxes(cell_start, cell_end):
            overlaps = left < x0 + 40 and right > x0 - 5
            if overlaps and 0 < top - above_top < 3 * (bottom - top):
                return text
    return ""
