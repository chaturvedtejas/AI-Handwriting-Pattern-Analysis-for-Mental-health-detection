"""The numbers behind a result, as a table and as a one-file HTML report."""

from __future__ import annotations

import base64
import html
import io

import numpy as np
import pandas as pd

from .explain import Card
from .image_features import FEATURES, Analysis, overlay

LIMITS = (
    "This report describes the writing on one page. It is not a medical or psychological "
    "assessment, and nothing in it says how the writer feels or what they are like."
)


def steadiness(reliability: dict[str, float]) -> str:
    """How far a measurement survives a different photo of the same page.

    Uses the worst rank correlation over the photo changes in ``data/validation.json``.
    """
    worst = min(reliability.values())
    return "High" if worst >= 0.8 else "Medium" if worst >= 0.5 else "Low"


def unreliable(reliability: dict) -> frozenset[str]:
    """Features too unsteady to show as a finding."""
    return frozenset(n for n, scores in reliability.items() if steadiness(scores) == "Low")


def table(shape: Analysis, reference: pd.DataFrame, reliability: dict) -> pd.DataFrame:
    """Each measurement beside the middle 80% of the reference pages."""
    rows = []
    for name, text in FEATURES.items():
        value = shape.features[name]
        low, high = reference[name].quantile([0.1, 0.9])
        rows.append(
            {
                "Measure": text,
                "This page": f"{value:.2f}" if np.isfinite(value) else "not available",
                "Most pages": f"{low:.2f} to {high:.2f}",
                "Reliability": steadiness(reliability[name]),
            }
        )
    return pd.DataFrame(rows)


def good_pages(features: pd.DataFrame) -> pd.DataFrame:
    """Reference pages that passed the quality check."""
    return features[features.readable & (features.problems.fillna("") == "")]


def build(shape: Analysis, cards: list[Card], numbers: pd.DataFrame) -> str:
    """A self-contained HTML page that can be saved or printed."""
    picture = io.BytesIO()
    image = overlay(shape)
    image.thumbnail((1000, 1000))
    image.save(picture, "PNG")
    source = base64.b64encode(picture.getvalue()).decode()
    items = "".join(
        f"<li><b>{html.escape(c.title)}:</b> {html.escape(c.answer)} {html.escape(c.note)}</li>"
        for c in cards
    )
    notes = "".join(f"<li>{html.escape(n)}</li>" for n in shape.problems + shape.warnings)
    notes = f"<h2>About this photo</h2><ul>{notes}</ul>" if notes else ""
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Handwriting report</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body {{ font: 16px/1.5 system-ui, sans-serif; max-width: 760px; margin: 2rem auto;
  padding: 0 1rem; color: #0b0b0b; }}
img {{ max-width: 100%; border: 1px solid #e1e0d9; }}
table {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
th, td {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid #e1e0d9; }}
.limits {{ background: #f1f0ec; padding: 12px 16px; border-radius: 8px; }}
</style></head><body>
<h1>Handwriting report</h1>
<p class="limits">{html.escape(LIMITS)}</p>
<img alt="The writing found, with text lines shaded and blue marks along the slant"
 src="data:image/png;base64,{source}">
<p>{len(shape.lines)} lines of writing found.</p>
<h2>What the writing looks like</h2><ul>{items}</ul>{notes}
<h2>Measurements</h2>{numbers.to_html(index=False, border=0)}
<p>“Most pages” is the middle 80% of the reference photos, which all contain the same
sentences, so spacing and size comparisons are rough for other texts. “Reliability” is how well
a measurement survives a different photo of the same page.</p>
</body></html>
"""
