import numpy as np
import pandas as pd
import pytest
from test_pen_dynamics import recording

from hpa.evaluation import _shuffle, agreement, detection_limit, evaluate, holm, models
from hpa.experiments import train_pen_dynamics

RNG = np.random.default_rng(0)


def test_noise_labels_show_no_signal_and_real_ones_do():
    x = RNG.normal(size=(120, 5))
    noise = evaluate(x, RNG.integers(0, 2, 120), permutations=30, repeats=1)
    real = evaluate(x, (x[:, 0] > 0).astype(int), permutations=30, repeats=1)
    assert abs(noise.balanced_accuracy - 0.5) < 0.17
    assert real.signal and real.balanced_accuracy > 0.85


def test_groups_stop_identity_leaking():
    """Ten near-copies per person with random labels must not look predictable."""
    people = np.repeat(np.arange(30), 10)
    x = RNG.normal(size=(30, 5))[people] + RNG.normal(0, 0.01, (300, 5))
    y = RNG.permutation(np.arange(30) % 2)[people]
    leaky = evaluate(x, y, model="forest", permutations=1, repeats=1)
    grouped = evaluate(x, y, people, model="forest", permutations=1, repeats=1)
    assert leaky.balanced_accuracy > 0.95
    assert grouped.balanced_accuracy < 0.8


def test_shuffle_keeps_groups_together():
    groups = np.repeat(np.arange(6), 3)
    y = (groups % 2).astype(int)
    out = _shuffle(y, groups, np.random.default_rng(1))
    assert all(len(set(out[groups == g])) == 1 for g in range(6))
    assert out.sum() == y.sum()


def test_agreement_is_zero_by_chance():
    a, b = RNG.integers(0, 4, 5000), RNG.integers(0, 4, 5000)
    assert abs(agreement(a, b)["kappa"]) < 0.05
    assert agreement(a, a)["kappa"] == pytest.approx(1)


def test_training_from_svc_files(tmp_path):
    people = []
    for i in range(24):
        slow = i % 2
        folder = tmp_path / f"user{i:05d}" / "session00001"
        folder.mkdir(parents=True)
        for task in range(2):
            data = recording(pause_s=0.9 if slow else 0.2, seed=10 * i + task).round(3)
            body = "\n".join(" ".join(map(str, r)) for r in data)
            (folder / f"task{task}.svc").write_text(f"{len(data)}\n{body}\n")
        people.append(
            {
                "subject": f"user{i:05d}",
                "depression": 20 * slow,
                "anxiety": 0,
                "stress": 30 * (i % 3 == 0),
            }
        )
    result = train_pen_dynamics(tmp_path, pd.DataFrame(people), permutations=30)
    assert result["people"] == 24
    assert result["targets"]["depression"]["signal"]
    assert "skipped" in result["targets"]["anxiety"]
    with pytest.raises(ValueError, match="missing columns"):
        train_pen_dynamics(tmp_path, pd.DataFrame({"subject": ["a"]}))


def test_holm_matches_a_worked_example():
    adjusted = holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    assert adjusted == pytest.approx({"d": 0.02, "a": 0.03, "c": 0.06, "b": 0.06})
    assert holm({"a": 0.9, "b": 0.8}) == {"a": 1.0, "b": 1.0}


def test_every_model_learns_a_clear_pattern_and_accepts_gaps():
    x = RNG.normal(size=(160, 4))
    y = (x[:, 0] > 0).astype(int)
    x[::17, 1] = np.nan
    for model in models():
        result = evaluate(x, y, model=model, permutations=1, repeats=1)
        assert result.balanced_accuracy > 0.8, model


def test_evaluation_is_reproducible():
    x, y = RNG.normal(size=(80, 3)), RNG.integers(0, 2, 80)
    assert evaluate(x, y, permutations=5) == evaluate(x, y, permutations=5)


def test_detection_limit_rises_with_the_effect():
    power = detection_limit(
        RNG.normal(size=(200, 4)), effects=(0.0, 3.0), trials=10, null_trials=30
    )
    assert power["0.0"] < 0.5 < power["3.0"]
