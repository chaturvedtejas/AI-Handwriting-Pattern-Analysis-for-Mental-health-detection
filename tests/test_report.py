import json
from pathlib import Path

import pandas as pd
import pytest

from hpa.explain import photo_cards
from hpa.image_features import FEATURES, analyse
from hpa.report import LIMITS, build, good_pages, steadiness, table, unreliable

DATA = Path(__file__).parents[1] / "data"


@pytest.fixture(scope="module")
def parts():
    shape = analyse(DATA / "sample.png")
    reference = good_pages(pd.read_csv(DATA / "features.csv"))
    check = json.loads((DATA / "validation.json").read_text())["reliability_spearman"]
    return shape, photo_cards(shape.features, reference), table(shape, reference, check)


def test_report_holds_everything_and_states_its_limits(parts):
    page = build(*parts)
    assert LIMITS in page
    assert "data:image/png;base64," in page and "http" not in page
    assert all(text in page for text in FEATURES.values())


def test_report_makes_no_health_claim(parts):
    text = build(*parts).replace(LIMITS, "").lower()
    text = text.split("base64,")[0] + text.split("base64,")[1].split(">", 1)[1]
    for word in ("depress", "anxi", "stress", "mood", "personality", "diagnos"):
        assert word not in text


def test_steadiness_uses_the_worst_case():
    assert steadiness({"blur": 0.95, "noise": 0.85}) == "High"
    assert steadiness({"blur": 0.95, "noise": 0.6}) == "Medium"
    assert steadiness({"blur": 0.95, "noise": 0.1}) == "Low"


def test_unreliable_measurements_get_no_card(parts):
    shape, _, _ = parts
    reference = good_pages(pd.read_csv(DATA / "features.csv"))
    shaky = unreliable({"word_gap": {"blur": 0.2}, "size_cv": {"blur": 0.9}})
    assert shaky == {"word_gap"}
    titles = [c.title for c in photo_cards(shape.features, reference, shaky)]
    assert "Space" not in titles and "Letter size" in titles
