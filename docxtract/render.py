"""Draw page images with the evidence highlighted."""

from __future__ import annotations

import io

import pdfplumber
from PIL import Image

from .loading import PDF_LOCK

MAX_PIXELS = 4_000_000  # guards against huge page sizes exhausting memory

COLOURS = {
    "PERSON": (37, 99, 235),
    "ORG": (147, 51, 234),
    "DATE": (13, 148, 136),
    "MONEY": (22, 163, 74),
    "INVOICE_NO": (202, 138, 4),
    "FLAG": (220, 38, 38),
}


def render_page(data: bytes, number: int, highlights: list[tuple[str, tuple]], password: str = "",
                resolution: int = 110) -> Image.Image:
    """Page `number` (1-based) with (kind, bbox) highlights drawn on it."""
    with PDF_LOCK, pdfplumber.open(io.BytesIO(data), password=password) as pdf:
        page = pdf.pages[number - 1]
        pixels = page.width * page.height * (resolution / 72) ** 2
        if pixels > MAX_PIXELS:
            resolution = max(1, int(resolution * (MAX_PIXELS / pixels) ** 0.5))
        image = page.to_image(resolution=resolution)
        # flagged boxes last, so they stay visible over entity boxes
        for kind, (x0, top, x1, bottom) in sorted(highlights, key=lambda h: h[0] == "FLAG"):
            colour = COLOURS[kind]
            pad = 2 if kind == "FLAG" else 0
            image.draw_rect(
                (x0 - pad, top - pad, x1 + pad, bottom + pad),
                fill=(*colour, 0 if kind == "FLAG" else 55),
                stroke=colour,
                stroke_width=3 if kind == "FLAG" else 1,
            )
        return image.annotated.convert("RGB")
