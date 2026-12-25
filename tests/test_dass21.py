import pytest

from hpa.dass21 import BANDS, ITEMS, LOWER_LIMITS, SUBSCALES, needs_support_message, score


def answers_for(scale, raw):
    answers = [0] * 21
    for i in SUBSCALES[scale]:
        answers[i - 1] = min(raw, 3)
        raw -= answers[i - 1]
    return answers


def test_every_item_belongs_to_exactly_one_scale():
    assert len(ITEMS) == 21
    assert sorted(i for items in SUBSCALES.values() for i in items) == list(range(1, 22))


@pytest.mark.parametrize("scale", SUBSCALES)
def test_bands_change_at_the_published_limits(scale):
    for raw in range(22):
        result = score(answers_for(scale, raw))
        expected = max(i for i, low in enumerate(LOWER_LIMITS[scale]) if 2 * raw >= low)
        assert result[scale].score == 2 * raw
        assert result[scale].band == BANDS[expected]
        assert all(result[s].score == 0 for s in SUBSCALES if s != scale)


def test_known_boundaries():
    assert score(answers_for("depression", 5))["depression"].band == "Mild"
    assert score(answers_for("anxiety", 10))["anxiety"].band == "Extremely severe"
    assert score(answers_for("stress", 7))["stress"].band == "Normal"


@pytest.mark.parametrize("bad", [[0] * 20, [0] * 20 + [4], [0] * 20 + [None]])
def test_bad_answers_are_refused(bad):
    with pytest.raises(ValueError):
        score(bad)


def test_support_message_only_for_severe_scores():
    assert not needs_support_message(score([0] * 21))
    assert needs_support_message(score([3] * 21))
