"""DASS-21 questionnaire: items, scoring and severity bands.

Lovibond, S.H. & Lovibond, P.F. (1995). Manual for the Depression Anxiety Stress
Scales (2nd ed.). Sydney: Psychology Foundation. The scale is in the public domain.
It measures severity of symptoms over the past week; it does not diagnose.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

ANSWERS = (
    "Did not apply to me at all",
    "Applied to me to some degree, or some of the time",
    "Applied to me a considerable degree, or a good part of the time",
    "Applied to me very much, or most of the time",
)

ITEMS = (
    "I found it hard to wind down",
    "I was aware of dryness of my mouth",
    "I couldn't seem to experience any positive feeling at all",
    "I experienced breathing difficulty "
    "(e.g. excessively rapid breathing, breathlessness in the absence of physical exertion)",
    "I found it difficult to work up the initiative to do things",
    "I tended to over-react to situations",
    "I experienced trembling (e.g. in the hands)",
    "I felt that I was using a lot of nervous energy",
    "I was worried about situations in which I might panic and make a fool of myself",
    "I felt that I had nothing to look forward to",
    "I found myself getting agitated",
    "I found it difficult to relax",
    "I felt down-hearted and blue",
    "I was intolerant of anything that kept me from getting on with what I was doing",
    "I felt I was close to panic",
    "I was unable to become enthusiastic about anything",
    "I felt I wasn't worth much as a person",
    "I felt that I was rather touchy",
    "I was aware of the action of my heart in the absence of physical exertion "
    "(e.g. sense of heart rate increase, heart missing a beat)",
    "I felt scared without any good reason",
    "I felt that life was meaningless",
)

SUBSCALES = {  # 1-based item numbers from the manual
    "depression": (3, 5, 10, 13, 16, 17, 21),
    "anxiety": (2, 4, 7, 9, 15, 19, 20),
    "stress": (1, 6, 8, 11, 12, 14, 18),
}

BANDS = ("Normal", "Mild", "Moderate", "Severe", "Extremely severe")
LOWER_LIMITS = {  # lowest doubled score in each band
    "depression": (0, 10, 14, 21, 28),
    "anxiety": (0, 8, 10, 15, 20),
    "stress": (0, 15, 19, 26, 34),
}
MAX_SCORE = 42


@dataclass(frozen=True)
class Score:
    score: int
    band: str


def score(answers: Sequence[int]) -> dict[str, Score]:
    """Score 21 answers (each 0 to 3). Sums are doubled to match the full DASS-42."""
    if len(answers) != 21:
        raise ValueError(f"Expected 21 answers, got {len(answers)}")
    if any(a not in (0, 1, 2, 3) for a in answers):
        raise ValueError("Every answer must be 0, 1, 2 or 3")
    result = {}
    for name, items in SUBSCALES.items():
        total = 2 * sum(answers[i - 1] for i in items)
        level = sum(total >= limit for limit in LOWER_LIMITS[name]) - 1
        result[name] = Score(total, BANDS[level])
    return result


def needs_support_message(result: dict[str, Score]) -> bool:
    """True when any subscale is severe or worse."""
    return any(BANDS.index(s.band) >= 3 for s in result.values())
