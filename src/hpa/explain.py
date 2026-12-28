"""Turn measurements into short sentences that a child can read.

Everything said here describes the writing on the page. Nothing is said about the
writer's feelings, health or character, because the data does not support it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

LEAN_LIMIT, HILL_LIMIT = 5.0, 1.5  # degrees that count as "straight"


@dataclass(frozen=True)
class Card:
    title: str
    answer: str
    low: str  # label at the left end of the scale
    high: str
    position: float  # 0 to 100 along the scale
    note: str = ""


def _clip(value: float) -> float:
    return float(np.clip(value, 3, 97))


def _shape_cards(features: dict) -> list[Card]:
    cards = []
    lean = features["slant_deg"]
    if np.isfinite(lean):
        if abs(lean) < LEAN_LIMIT:
            answer = "Your letters stand up straight."
        else:
            much = "a lot" if abs(lean) > 15 else "a little"
            answer = f"Your letters lean {much} to the {'right' if lean > 0 else 'left'}."
        cards.append(Card("Lean", answer, "Left", "Right", _clip(50 + lean * 5 / 3)))
    hill = features["line_tilt_deg"]
    if abs(hill) < HILL_LIMIT:
        answer = "Your lines are nice and level."
    else:
        answer = f"Your lines go {'uphill' if hill > 0 else 'downhill'}."
    cards.append(Card("Lines", answer, "Downhill", "Uphill", _clip(50 + hill * 5)))
    return cards


def _compared(value: float, pool: pd.Series, low: str, middle: str, high: str):
    place = 100 * float((pool.dropna() < value).mean())
    return place, low if place < 100 / 3 else high if place > 200 / 3 else middle


def photo_cards(
    features: dict, reference: pd.DataFrame, unreliable: frozenset[str] = frozenset()
) -> list[Card]:
    """Cards for a photo, compared with the reference pages.

    Features named in ``unreliable`` change too much between photos of the same page to
    say anything about one person, so they get no card.
    """
    cards = _shape_cards(features)
    if len(cards) and abs(features["line_tilt_deg"]) >= HILL_LIMIT:
        last = cards.pop()
        note = "A crooked photo can cause this too."
        cards.append(Card(last.title, last.answer, last.low, last.high, last.position, note))
    if "size_cv" not in unreliable and np.isfinite(features["size_cv"]):
        place, answer = _compared(
            features["size_cv"],
            reference["size_cv"],
            "Your letters are more alike in size than most.",
            "Your letter sizes change about as much as most people's.",
            "Your letters come in lots of different sizes.",
        )
        cards.append(Card("Letter size", answer, "All alike", "Very mixed", _clip(place)))
    if "word_gap" not in unreliable and np.isfinite(features["word_gap"]):
        place, answer = _compared(
            features["word_gap"],
            reference["word_gap"],
            "Your words sit close together.",
            "The gaps between your words are about average.",
            "You leave big gaps between words.",
        )
        cards.append(Card("Space", answer, "Close", "Wide", _clip(place)))
    if "baseline_wobble" not in unreliable and np.isfinite(features["baseline_wobble"]):
        place, answer = _compared(
            features["baseline_wobble"],
            reference["baseline_wobble"],
            "Your letters sit neatly on the line.",
            "Your letters bounce a little, like most people's.",
            "Your letters bounce up and down.",
        )
        cards.append(Card("Bounce", answer, "Steady", "Bouncy", _clip(place)))
    return cards


def screen_cards(features: dict) -> list[Card]:
    """Cards for writing done on screen.

    Only angles are used: the reference pages are pen on paper, so comparing
    finger or mouse writing with them would be unfair.
    """
    return _shape_cards(features)


def pen_facts(pen: dict, strokes: int) -> list[tuple[str, str]]:
    """(label, value) facts about how the writing was done."""
    seconds = max(round(pen["duration_s"]), 1)
    return [
        ("Time", f"{seconds} sec"),
        ("Pen strokes", str(strokes)),
        ("Pen lifted", f"{pen['air_ratio']:.0%} of the time"),
    ]
