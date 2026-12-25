from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from hpa.experiments import shear
from hpa.image_features import FEATURES, UnreadableImage, analyse, load_gray, overlay

SAMPLE = Path(__file__).parents[1] / "data" / "sample.png"


@pytest.fixture(scope="module")
def page():
    return load_gray(SAMPLE)


@pytest.fixture(scope="module")
def base(page):
    return analyse(page)


def test_finds_every_line_and_feature(base):
    assert len(base.lines) == 4
    assert set(base.features) == set(FEATURES)
    assert all(np.isfinite(v) for v in base.features.values())


@pytest.mark.parametrize("angle", [-12, -6, 6, 12])
def test_slant_follows_a_known_shear(page, base, angle):
    change = analyse(shear(page, angle)).features["slant_deg"] - base.features["slant_deg"]
    assert change == pytest.approx(angle, abs=2)


@pytest.mark.parametrize("angle", [-6, 6])
def test_tilt_follows_a_known_rotation(angle):
    turned = Image.open(SAMPLE).rotate(angle, expand=True, fillcolor=210)
    assert analyse(turned).features["line_tilt_deg"] == pytest.approx(angle, abs=1)


def test_ratios_do_not_depend_on_resolution(base):
    image = Image.open(SAMPLE)
    small = analyse(image.resize((image.width * 3 // 4, image.height * 3 // 4)))
    for name in ("line_spacing", "connectedness", "word_gap"):
        assert small.features[name] == pytest.approx(base.features[name], rel=0.12)


def test_shadow_does_not_change_the_result(page, base):
    shadow = np.linspace(1, 0.45, page.shape[0], dtype=np.float32)[:, None]
    shaded = analyse(page * shadow)
    assert len(shaded.lines) == 4
    assert shaded.features["slant_deg"] == pytest.approx(base.features["slant_deg"], abs=1)


def test_ruled_paper_is_ignored(page, base):
    ruled = page.copy()
    for _, b in base.lines:
        ruled[b + 4 : b + 6] = 0.45
    result = analyse(ruled)
    assert len(result.lines) == 4
    assert result.features["slant_deg"] == pytest.approx(base.features["slant_deg"], abs=2)


@pytest.mark.parametrize("value", [0.0, 0.5, 1.0])
def test_blank_pages_are_refused(value):
    with pytest.raises(UnreadableImage):
        analyse(np.full((400, 600), value, np.float32))


def test_noise_is_refused_or_survives():
    noise = np.random.default_rng(0).random((400, 600)).astype(np.float32)
    try:
        analyse(noise)
    except UnreadableImage:
        pass


def test_damaged_and_non_image_files_are_refused(tmp_path):
    cut = tmp_path / "cut.png"
    cut.write_bytes(SAMPLE.read_bytes()[:20_000])
    text = tmp_path / "text.png"
    text.write_text("not an image")
    for path in (cut, text):
        with pytest.raises(UnreadableImage):
            analyse(path)


def test_transparent_background_counts_as_paper():
    gray = Image.open(SAMPLE).convert("L")
    rgba = Image.new("RGBA", gray.size, (0, 0, 0, 0))
    rgba.putalpha(gray.point(lambda v: 255 if v < 120 else 0))
    assert len(analyse(rgba).lines) == 4


def test_overlay_is_an_image(base):
    assert overlay(base).size[0] > 100
