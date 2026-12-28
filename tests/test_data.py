"""The published tables must agree with each other and with the code."""

import json
from pathlib import Path

import pandas as pd
import pytest

from hpa.evaluation import agreement
from hpa.experiments import audit_labels
from hpa.image_features import FEATURES
from hpa.report import good_pages

DATA = Path(__file__).parents[1] / "data"


@pytest.fixture(scope="module")
def tables():
    return {n: pd.read_csv(DATA / f"{n}.csv") for n in ("features", "labels", "annotations")}


def test_every_table_lists_the_same_images_once(tables):
    names = [set(t.file_name) for t in tables.values()]
    assert names[0] == names[1] == names[2]
    assert all(t.file_name.is_unique for t in tables.values())


def test_features_are_complete_and_plausible(tables):
    good = good_pages(tables["features"])
    assert set(FEATURES) <= set(good.columns)
    assert len(good) > 200
    assert good.line_spacing.max() <= 7 and good.word_gap.max() <= 3


def test_published_audit_matches_the_tables(tables):
    audit = json.loads((DATA / "audit.json").read_text())
    assert audit["used"] == len(good_pages(tables["features"]))
    both = tables["labels"].dropna()
    assert audit["agreement"] == pytest.approx(agreement(both.label_set_a, both.label_set_b))


def test_unmatched_labels_stop_the_audit(tables):
    """A renamed file once dropped a label without anyone noticing."""
    labels = tables["labels"].replace({"handwriting221.jpeg": "handwriting221.jpg"})
    with pytest.raises(ValueError, match="handwriting221.jpg"):
        audit_labels(tables["features"], labels, permutations=1)
