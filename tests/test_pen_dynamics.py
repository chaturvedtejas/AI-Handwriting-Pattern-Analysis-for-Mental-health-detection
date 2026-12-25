import numpy as np
import pytest

from hpa.pen_dynamics import FEATURES, extract, read_svc


def recording(strokes=6, stroke_s=0.5, pause_s=0.3, hz=100, seed=0):
    rng = np.random.default_rng(seed)
    rows, t = [], 0.0
    for s in range(strokes):
        for down, length in ((1, stroke_s), (0, pause_s)):
            if down == 0 and s == strokes - 1:
                continue
            n = round(length * hz)
            for i in range(n):
                x = 100 * s + 40 * np.sin(6 * i / n)
                pressure = down * (500 + rng.normal(0, 30))
                rows.append([x, 50 * i / n, t * 1000, down, 0, 0, pressure])
                t += 1 / hz
    return np.array(rows)


def test_timing_matches_what_was_simulated():
    f = extract(recording())
    assert set(f) == set(FEATURES)
    assert f["duration_s"] == pytest.approx(6 * 0.5 + 5 * 0.3, abs=0.05)
    assert f["pause_time_s"] == pytest.approx(0.3, abs=0.02)
    assert f["air_ratio"] == pytest.approx(5 * 0.3 / 4.5, abs=0.03)
    assert f["long_pauses_per_min"] == 0


def test_one_lift_marker_is_enough():
    """The browser canvas sends one sample per lift, a tablet sends many."""
    full = recording()
    keep = np.ones(len(full), bool)
    up = np.flatnonzero(full[:, 3] == 0)
    first = up[np.concatenate(([True], np.diff(up) > 1))]
    keep[up] = False
    keep[first] = True
    a, b = extract(full), extract(full[keep])
    for name in FEATURES:
        assert a[name] == pytest.approx(b[name], rel=1e-6)


def test_long_pauses_are_counted():
    assert extract(recording(pause_s=1.5))["long_pauses_per_min"] > 10


def test_constant_pressure_is_reported_as_missing():
    data = recording()
    data[:, 6] = data[:, 3] * 0.5  # what a mouse reports
    assert np.isnan(extract(data)["pressure_mean"])


def test_svc_round_trip_and_errors(tmp_path):
    data = recording().round().astype(int)
    path = tmp_path / "a.svc"
    body = "\n".join(" ".join(map(str, r)) for r in data)
    path.write_text(f"{len(data)}\n{body}\n")
    assert np.array_equal(read_svc(path), data)
    path.write_text(f"{len(data) + 1}\n{body}\n")
    with pytest.raises(ValueError, match="header"):
        read_svc(path)
    path.write_text("hello")
    with pytest.raises(ValueError):
        read_svc(path)


@pytest.mark.parametrize("data", [np.empty((0, 7)), np.zeros((50, 7)), np.zeros((50, 3))])
def test_unusable_recordings_are_refused(data):
    with pytest.raises(ValueError):
        extract(data)
