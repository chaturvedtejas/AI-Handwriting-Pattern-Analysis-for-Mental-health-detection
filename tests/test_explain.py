import numpy as np
import pandas as pd
import pytest

from hpa.explain import pen_facts, photo_cards, screen_cards
from hpa.image_features import FEATURES, UnreadableImage, analyse_strokes

REFERENCE = pd.DataFrame({name: np.linspace(0, 1, 101) for name in FEATURES})
FORBIDDEN = ("stress", "anxi", "depress", "mental", "sad", "mood", "personality", "health")


def features(**changes):
    return dict.fromkeys(FEATURES, 0.5) | changes


def writing(lean=0.0, hill=0.0, letters=12):
    """Zigzag 'letters' whose stems lean by a known angle, on a line with a known tilt."""
    rows, t = [], 0.0
    k, m = np.tan(np.radians(lean)), np.tan(np.radians(hill))
    for i in range(letters):
        x0 = 20 + 34 * i
        for stem in (0, 14):
            for up in np.linspace(0, 40, 15):
                x = x0 + stem + up * k
                rows.append([x, 150 - up - m * x, t, 1, 0, 0, 0.5])
                t += 10
            rows.append([x, 150 - 40, t, 0, 0, 0, 0])
            t += 100
    return np.array(rows)


@pytest.mark.parametrize("lean", [-20, -10, 0, 10, 20])
def test_screen_writing_recovers_a_known_lean(lean):
    found = analyse_strokes(writing(lean)).features["slant_deg"]
    assert found == pytest.approx(lean, abs=2.5)


@pytest.mark.parametrize("hill", [-6, 0, 6])
def test_screen_writing_recovers_a_known_hill(hill):
    found = analyse_strokes(writing(hill=hill)).features["line_tilt_deg"]
    assert found == pytest.approx(hill, abs=1.5)


@pytest.mark.parametrize("samples", [[], np.zeros((5, 7)), np.ones((60, 7))])
def test_a_dot_or_nothing_is_refused_kindly(samples):
    with pytest.raises(UnreadableImage, match="Write a few"):
        analyse_strokes(samples)


@pytest.mark.parametrize(
    ("lean", "words"), [(0, "straight"), (8, "a little to the right"), (-25, "a lot to the left")]
)
def test_lean_is_described_correctly(lean, words):
    assert words in screen_cards(features(slant_deg=lean))[0].answer


def test_direction_of_every_comparison():
    low = {
        c.title: c.answer for c in photo_cards(features(**dict.fromkeys(FEATURES, 0.1)), REFERENCE)
    }
    high = {
        c.title: c.answer for c in photo_cards(features(**dict.fromkeys(FEATURES, 0.9)), REFERENCE)
    }
    assert "alike" in low["Letter size"] and "different" in high["Letter size"]
    assert "close" in low["Space"] and "big gaps" in high["Space"]
    assert "neatly" in low["Bounce"] and "up and down" in high["Bounce"]


def test_missing_measurements_are_left_out():
    cards = photo_cards(features(word_gap=np.nan, slant_deg=np.nan), REFERENCE)
    assert {"Space", "Lean"}.isdisjoint(c.title for c in cards)


def test_no_card_ever_mentions_health_or_character():
    for value in (0.0, 0.5, 1.0, -30.0, 30.0):
        for card in photo_cards(features(**dict.fromkeys(FEATURES, value)), REFERENCE):
            text = f"{card.title} {card.answer} {card.note}".lower()
            assert not any(word in text for word in FORBIDDEN)
            assert 0 <= card.position <= 100


def test_pen_facts():
    facts = pen_facts({"duration_s": 1.2, "air_ratio": 0.4}, 1)
    assert [f[1] for f in facts] == ["1 sec", "1", "40% of the time"]
