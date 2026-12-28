from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from hpa.experiments import shear
from hpa.image_features import (
    FEATURES,
    UnreadableImage,
    analyse,
    find_problems,
    load_gray,
    overlay,
)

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


def test_a_sideways_page_is_turned_and_measures_the_same(page, base):
    result = analyse(np.rot90(page, -1))
    assert result.turn == 90 and base.turn == 0
    assert any("sideways" in w for w in result.warnings)
    for name in ("slant_deg", "line_spacing", "size_cv"):
        assert result.features[name] == pytest.approx(base.features[name], rel=0.02, abs=0.3)


def test_a_half_turn_changes_almost_nothing(page, base):
    """This is why an upside-down page does not have to be detected."""
    turned = analyse(page, turn=180).features
    for name in ("slant_deg", "line_spacing", "size_cv", "word_gap", "stroke_width"):
        assert turned[name] == pytest.approx(base.features[name], rel=0.05, abs=0.3)


def test_dark_background_and_binding_are_not_writing(page, base):
    """A page on a dark patterned table, with a spiral binding down one side."""
    rng = np.random.default_rng(0)
    rows, cols = page.shape
    scene = np.clip(rng.normal(0.18, 0.05, (rows + 200, cols + 200)), 0, 1).astype(np.float32)
    scene[100 : 100 + rows, 100 : 100 + cols] = page
    for y in range(130, 80 + rows, 45):
        scene[y : y + 22, 108:130] = 0.05
    result = analyse(scene)
    assert not result.problems
    assert len(result.lines) == len(base.lines)
    assert result.features["slant_deg"] == pytest.approx(base.features["slant_deg"], abs=1.5)


@pytest.mark.parametrize("angle", [-15, 0, 15])
def test_slant_is_right_in_absolute_terms(angle):
    """Pillow's own font is upright, so the shear applied is the true slant."""
    image = Image.new("L", (1100, 420), 235)
    draw = ImageDraw.Draw(image)
    for i, text in enumerate(("the quick brown fox jumps", "over the lazy dog and hides")):
        draw.text((60, 60 + 130 * i), text, fill=30, font=ImageFont.load_default(64))
    leaned = shear(np.asarray(image, np.float32) / 255, angle)
    assert analyse(leaned, 0).features["slant_deg"] == pytest.approx(angle, abs=1.5)


def test_quality_check_flags_implausible_results(base):
    lines = [(0, 20), (40, 60), (80, 100)]
    assert find_problems(base.features, lines) == []
    assert find_problems(base.features, lines[:1])
    assert find_problems(base.features, [*lines, (400, 420)])
    for name, bad in {"line_spacing": 40, "baseline_wobble": 5, "word_gap": 45}.items():
        assert len(find_problems(base.features | {name: bad}, lines)) == 1


def test_measuring_twice_gives_the_same_answer(page, base):
    assert analyse(page).features == base.features


def test_tiny_images_are_refused():
    with pytest.raises(UnreadableImage, match="too small"):
        analyse(np.ones((40, 40), np.float32))
